"""ΔW 稀疏通道上行：把"本地训出来的改动"压成 ConvNeXt 通道级稀疏载荷。

为什么按"通道"而不是按"参数张量"
--------------------------------
ConvNeXt Block 的一个通道 = 一组语义（dwconv 的第 k 个核、norm 的第 k 个 γ/β、
pwconv2 的第 k 行、pwconv1 的第 k 列）。只传"通道重要性 top-ρ"的通道，
在结构上是自洽的：服务端把这几个通道整组加回去，等于"借用某个业务线学到的
几个特征通道"，而不是把某个层的权重切开乱拼。

参数轴映射（`i_net.stages.{s}.{b}.<rel>`）
------------------------------------------
    dwconv.weight   (C,1,7,7)  axis 0    reduce (1,2,3)
    dwconv.bias     (C,)       axis 0    reduce ()
    norm.weight     (C,)       axis 0    reduce ()
    norm.bias       (C,)       axis 0    reduce ()
    pwconv1.weight  (H,C)      axis 1    reduce (0,)     ← 输入维 = 通道
    pwconv1.bias    (H,)       —— **跳过**：它属于隐藏单元，不是通道
    pwconv2.weight  (C,H)      axis 0    reduce (1,)
    pwconv2.bias    (C,)       axis 0    reduce ()
    gamma           (C,)       axis 0    reduce ()

⚠️ 一维参数（`norm.weight`/`gamma`/`dwconv.bias`）的 `reduce == ()`。
如果直接 `tensor.sum(dim=())`，PyTorch 会**求和成一个 0 维标量**，再广播回 (C,)，
于是每个通道被打上同一个分数 —— 选通道彻底失效，而且日志上看不出来。
所以下面统一写成 `v = d.sum(dim=reduce) if reduce else d`，并断言 `v.numel() == C`。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .utils import now

_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

# (相对参数名, 通道轴)
_BLOCK_RULES: Tuple[Tuple[str, int], ...] = (
    ("dwconv.weight", 0),
    ("dwconv.bias", 0),
    ("norm.weight", 0),
    ("norm.bias", 0),
    ("pwconv1.weight", 1),      # ↑ 输入维；pwconv1.bias 有意不列（隐藏单元）
    ("pwconv2.weight", 0),
    ("pwconv2.bias", 0),
    ("gamma", 0),
)
# downsample_layers.{s} = [norm(in), conv(out=C_s)]，只取 conv（输出维=该 stage 通道）
_DOWN_RULES: Tuple[Tuple[str, int], ...] = (("1.weight", 0), ("1.bias", 0))


@dataclass
class Entry:
    name: str                       # 完整参数名，如 i_net.stages.1.0.dwconv.weight
    stage: int                      # stage 编号（prompt 分支用 +1000 偏移）
    axis: int                       # 通道轴
    C: int                          # 该 stage 的通道数
    reduce_dims: Tuple[int, ...]    # 打分时要求和掉的维度


@dataclass
class ChannelMap:
    entries: List[Entry] = field(default_factory=list)
    stage_sizes: Dict[int, int] = field(default_factory=dict)
    surface_elems: int = 0          # 上行面涉及的参数元素总数（按通道算）
    label: str = "stages"

    @property
    def total_channels(self) -> int:
        return int(sum(self.stage_sizes.values()))

    def describe(self) -> str:
        parts = ["stage%d=%d" % (s, c) for s, c in sorted(self.stage_sizes.items())]
        return "%s: %d 通道(%s), %d 张量/%d 元素" % (
            self.label, self.total_channels, "/".join(parts),
            len(self.entries), self.surface_elems)


def _as_param_map(obj) -> Dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        return obj
    return dict(obj.named_parameters())


def _channel_axis(p: torch.Tensor, axis: int) -> Tuple[int, Tuple[int, ...]]:
    """返回 (通道数, 需要求和的维度)。reduce 为空表示本身就是一维通道向量。"""
    axis = int(axis) % p.dim()
    C = int(p.shape[axis])
    reduce_dims = tuple(d for d in range(p.dim()) if d != axis)
    return C, reduce_dims


def _block_entries(params: Dict[str, torch.Tensor], prefix: str, stage: int,
                   name_prefix: str = "") -> List[Entry]:
    """`params` 是子模块的**相对**参数表，`name_prefix` 用来拼对外暴露的全名。"""
    out = []
    base = prefix.rstrip(".")
    for rel, axis in _BLOCK_RULES:
        rel_name = base + "." + rel
        p = params.get(rel_name)
        if p is None:
            continue
        C, rd = _channel_axis(p, axis)
        name = (name_prefix + "." + rel_name) if name_prefix else rel_name
        out.append(Entry(name, int(stage), int(axis), C, rd))
    return out


def build_channel_map(model: nn.Module, stages: Sequence[int] = (1, 2),
                      include_downsample: bool = True, include_prompt: bool = False,
                      prefix: str = "i_net") -> ChannelMap:
    """按 ConvNeXt stage 建立通道映射。

    注意 `net` 是子模块时 `net.named_parameters()` **不带** prefix，所以要
    在相对名字里查；只有对外暴露的 `Entry.name` 才带 prefix。
    """
    params = _as_param_map(model)
    net = getattr(model, prefix, None)
    if net is None:                                    # 有些封装会套 module.
        if hasattr(model, "module") and hasattr(model.module, prefix):
            net = getattr(model.module, prefix)
        else:
            raise RuntimeError("模型里找不到子模块 %r" % prefix)
    local = dict(net.named_parameters())

    cmap = ChannelMap(label="stages%s" % (list(stages),))

    for s in stages:
        cnt = 0
        miss = 0
        for b in range(64):                             # stage 里 block 数量未知，探测
            blk = "stages.%d.%d." % (s, b)
            if not any(k.startswith(blk) for k in local):
                miss += 1
                if cnt == 0 or miss >= 2:               # 还没开始 or 已连续空两个 → 收工
                    break
                continue
            miss = 0
            cnt += 1
            cmap.entries += _block_entries(local, blk, s, name_prefix=prefix)
        if cnt == 0:
            raise RuntimeError("stage %d 里没找到任何 Block（检查网络结构）" % s)

        # 该 stage 的通道数：优先 norm.weight，退化到任意一个带 1 维通道轴的张量
        cand = ["stages.%d.0.norm.weight" % s]
        C = None
        for c in cand:
            if c in local and local[c].dim() == 1:
                C = int(local[c].shape[0])
                break
        if C is None:
            for e in cmap.entries:
                if e.stage == s:
                    C = e.C
                    break
        if C is None:
            raise RuntimeError("stage %d 的通道数推不出来" % s)
        cmap.stage_sizes[s] = int(C)

        if include_downsample and ("downsample_layers.%d.1.weight" % s) in local:
            for rel, axis in _DOWN_RULES:
                name = "downsample_layers.%d.%s" % (s, rel)
                p = local.get(name)
                if p is None:
                    continue
                _c, rd = _channel_axis(p, axis)
                if _c != C:
                    continue                            # 输出通道对不上就不收
                cmap.entries.append(Entry(prefix + "." + name, int(s), int(axis), int(C), rd))

    if include_prompt:
        pstage = {}
        for s in stages:
            base = "prompt_stages.%d." % s
            cnt = 0
            miss = 0
            for b in range(64):
                blk = "%s%d." % (base, b)
                if not any(k.startswith(blk) for k in local):
                    miss += 1
                    if cnt == 0 or miss >= 2:
                        break
                    continue
                miss = 0
                cnt += 1
                ents = _block_entries(local, blk, int(s) + 1000, name_prefix=prefix)
                if ents:
                    pstage[int(s) + 1000] = ents[0].C
                    cmap.entries += ents
            if cnt == 0:
                continue
        if pstage:
            cmap.stage_sizes.update(pstage)
            cmap.label += "+prompt"

    seen, uniq = set(), []
    for e in cmap.entries:                              # 去重（downsample 可能与 block 重名）
        if e.name in seen:
            continue
        seen.add(e.name)
        uniq.append(e)
    cmap.entries = uniq
    cmap.surface_elems = int(sum(int(params[e.name].numel()) for e in cmap.entries))
    return cmap


def merge_channel_maps(*maps: ChannelMap, label: str = "") -> ChannelMap:
    out = ChannelMap(label=label or "+".join(m.label for m in maps if m))
    seen = set()
    for m in maps:
        if m is None:
            continue
        for e in m.entries:
            if e.name in seen:
                continue
            seen.add(e.name)
            out.entries.append(e)
        out.stage_sizes.update(m.stage_sizes)
    return out


# --------------------------------------------------------------------- 打分
def channel_scores(model, baseline: Dict[str, torch.Tensor],
                   cmap: ChannelMap) -> Dict[int, torch.Tensor]:
    """每个通道的"改动量"：|W_local − W_base| 在该通道所有张量上求和。

    绝对值的 L1 而不是带符号求和：通道里不同张量可能一正一负地改，
    带符号求和会互相抵消，把"改了很多"误判成"没改"。
    """
    params = _as_param_map(model)
    acc: Dict[int, torch.Tensor] = {}
    cnt: Dict[int, int] = {}
    for e in cmap.entries:
        p = params.get(e.name)
        if p is None:
            continue
        b = baseline[e.name].to(device=p.device, dtype=p.dtype) if e.name in baseline \
            else torch.zeros_like(p)
        d = (p.detach() - b).abs().float()
        v = d.sum(dim=e.reduce_dims) if e.reduce_dims else d
        if v.numel() != e.C:
            raise RuntimeError("通道打分维度不对：%s 得到 %d，应为 %d（reduce=%s）"
                               % (e.name, v.numel(), e.C, e.reduce_dims))
        v = v.detach().cpu().reshape(-1)
        if e.stage not in acc:
            acc[e.stage] = torch.zeros_like(v)
            cnt[e.stage] = 0
        if acc[e.stage].numel() != v.numel():
            raise RuntimeError("stage %d 里的通道数不一致：%d vs %d"
                               % (e.stage, acc[e.stage].numel(), v.numel()))
        acc[e.stage] += v
        cnt[e.stage] += 1
    return {s: acc[s] / max(1, cnt[s]) for s in acc}


def select_channels(scores: Dict[int, torch.Tensor], cmap: ChannelMap,
                    rho: float, min_per_stage: int = 1) -> Dict[int, torch.Tensor]:
    """每个 stage 取 top-k（k = round(ρ·C)，至少 min_per_stage 个）。"""
    sel: Dict[int, torch.Tensor] = {}
    for s, sc in scores.items():
        C = int(cmap.stage_sizes.get(s, sc.numel()))
        k = int(round(float(rho) * C))
        k = max(int(min_per_stage), min(k, C))
        if k <= 0 or sc.numel() == 0:
            continue
        vals = sc.reshape(-1)
        top = torch.topk(vals, k, largest=True).indices
        sel[int(s)] = torch.tensor(sorted(int(x) for x in top.tolist()), dtype=torch.long)
    return sel


def random_channels(cmap: ChannelMap, rho: float, seed: int = 0) -> Dict[int, torch.Tensor]:
    g = torch.Generator().manual_seed(int(seed))
    sel = {}
    for s, C in cmap.stage_sizes.items():
        k = max(1, min(C, int(round(float(rho) * C))))
        idx = torch.randperm(C, generator=g)[:k].sort().values
        sel[int(s)] = idx.to(torch.long)
    return sel


# --------------------------------------------------------------------- 打包
def build_payload(model, baseline: Dict[str, torch.Tensor], cmap: ChannelMap,
                  rho: float = 0.2, dtype: str = "fp16", signal: str = "delta",
                  seed: int = 0) -> dict:
    """把 (本地模型 − 基线) 压成稀疏载荷；`signal=random/full` 用于对照实验。"""
    signal = str(signal or "delta").lower()
    if signal in ("full", "all"):
        sel = {s: torch.arange(C, dtype=torch.long) for s, C in cmap.stage_sizes.items()}
    elif signal == "random":
        sel = random_channels(cmap, rho, seed=seed)
    elif signal == "delta":
        sel = select_channels(channel_scores(model, baseline, cmap), cmap, rho)
    else:
        raise ValueError("signal 只能是 delta/random/full，收到 %r" % (signal,))

    params = _as_param_map(model)
    td = _DTYPES.get(str(dtype).lower())
    if td is None:
        raise ValueError("dtype 只能是 %s，收到 %r" % (list(_DTYPES), dtype))

    layers: Dict[str, dict] = {}
    for e in cmap.entries:
        idx = sel.get(e.stage)
        if idx is None or idx.numel() == 0:
            continue
        if int(idx.max()) >= e.C:
            raise RuntimeError("选中通道越界：%s idx.max=%d C=%d" % (e.name, int(idx.max()), e.C))
        p = params[e.name]
        b = baseline[e.name].to(device=p.device, dtype=p.dtype) if e.name in baseline \
            else torch.zeros_like(p)
        d = (p.detach() - b)
        sub = d.index_select(e.axis, idx.to(p.device))
        layers[e.name] = {"stage": int(e.stage), "axis": int(e.axis),
                          "idx": idx.to(torch.int32).cpu(), "val": sub.to(td).cpu()}

    n_sel = int(sum(int(v.numel()) for v in sel.values()))
    payload = {
        "meta": {"rho": float(rho), "signal": signal, "dtype": str(dtype),
                 "stages": sorted(cmap.stage_sizes), "surface": cmap.label,
                 "n_total_channels": cmap.total_channels, "n_sel_channels": n_sel,
                 "channels_by_stage": {int(k): int(v.numel()) for k, v in sel.items()},
                 "n_layers": len(layers), "created": now()},
        "layers": layers,
    }
    payload["meta"].update(payload_summary(payload))
    return payload


def payload_summary(payload: dict) -> dict:
    n_val = int(sum(int(v["val"].numel()) for v in payload["layers"].values()))
    n_idx = int(sum(int(v["idx"].numel()) for v in payload["layers"].values()))
    n_bytes = int(sum(int(v["val"].numel()) * v["val"].element_size()
                      + int(v["idx"].numel()) * v["idx"].element_size()
                      for v in payload["layers"].values()))
    return {"n_vals": n_val, "n_idx": n_idx, "n_bytes": n_bytes}


def payload_summary_text(payload: dict, full_model_bytes: int = 0) -> str:
    s = payload_summary(payload)
    txt = "%d 张量 / %.2f MB" % (len(payload["layers"]), s["n_bytes"] / 1048576.0)
    if full_model_bytes:
        txt += "（整模型 %.2f MB 的 %.2f%%）" % (
            full_model_bytes / 1048576.0, 100.0 * s["n_bytes"] / max(1, full_model_bytes))
    return txt


def model_bytes(model: nn.Module) -> int:
    return int(sum(p.numel() * p.element_size() for p in model.parameters()))


# --------------------------------------------------------------------- 校验
def check_payload(payload: dict, model: nn.Module,
                  cmap: Optional[ChannelMap] = None) -> List[str]:
    """服务端收到载荷后的体检。返回问题列表（空 = 合格）。"""
    problems: List[str] = []
    if not isinstance(payload, dict) or "layers" not in payload:
        return ["载荷结构不对（缺 layers）"]
    params = _as_param_map(model)
    allowed = None
    if cmap is not None:
        allowed = {e.name: e for e in cmap.entries}
    if not payload["layers"]:
        problems.append("载荷为空")
    for name, blk in payload["layers"].items():
        if name not in params:
            problems.append("参数不存在：%s" % name)
            continue
        p = params[name]
        if allowed is not None:
            e = allowed.get(name)
            if e is None:
                problems.append("越界：%s 不在上行面里" % name)
                continue
            if int(blk.get("axis", e.axis)) != e.axis:
                problems.append("轴不符：%s 声明 %s 实为 %d" % (name, blk.get("axis"), e.axis))
                continue
            C = e.C
        else:
            C = int(p.shape[int(blk.get("axis", 0))])
        idx = blk.get("idx")
        val = blk.get("val")
        if idx is None or val is None:
            problems.append("字段缺失：%s" % name)
            continue
        axis = int(blk.get("axis", 0)) % p.dim()
        if int(idx.min()) < 0 or int(idx.max()) >= C:
            problems.append("通道越界：%s idx∈[%d,%d] C=%d"
                            % (name, int(idx.min()), int(idx.max()), C))
        if int(val.shape[axis]) != int(idx.numel()):
            problems.append("形状不符：%s val.shape=%s idx=%d"
                            % (name, tuple(val.shape), int(idx.numel())))
        if val.is_floating_point() and not bool(torch.isfinite(val).all()):
            problems.append("含 NaN/Inf：%s" % name)
        if int(idx.numel()) != len(set(int(x) for x in idx.tolist())):
            problems.append("通道重复：%s" % name)
    return problems


# --------------------------------------------------------------------- 注入
def snapshot(model: nn.Module, payload: dict) -> Dict[str, torch.Tensor]:
    params = _as_param_map(model)
    return {n: params[n].detach().clone() for n in payload["layers"] if n in params}


def apply_payload(model: nn.Module, payload: dict, alpha: float = 1.0) -> int:
    """W ← W + α·ΔW，只改被选中的通道（`index_copy_` 精确落位）。"""
    params = _as_param_map(model)
    n = 0
    for name, blk in payload["layers"].items():
        p = params.get(name)
        if p is None:
            continue
        axis = int(blk["axis"]) % p.dim()
        # idx 存的是 int32 省字节，index_copy_ 要求 long
        idx = blk["idx"].to(device=p.device, dtype=torch.long)
        val = blk["val"].to(device=p.device, dtype=p.dtype)
        if val.shape[axis] != idx.numel():
            raise RuntimeError("注入形状不符：%s %s vs %d" % (name, tuple(val.shape), idx.numel()))
        with torch.no_grad():
            cur = p.index_select(axis, idx)
            p.index_copy_(axis, idx, cur + float(alpha) * val)
        n += int(idx.numel())
    return n


def apply_payloads(model: nn.Module, payloads: List[dict], alpha: float = 1.0,
                   mode: str = "sum", clip_rel: float = 0.0) -> dict:
    """把同一轮的**多份**载荷合并后注入，返回统计（`apply_payload` 的多份版）。

    mode="sum"（默认，旧行为，逐位不变）
        逐份 `W += α·ΔW`，等价于 `W += α·Σ_k ΔW_k`。
    mode="mean"（按通道计数平均）
        `W_c += α · (Σ_k Δ_{k,c}) / max(1, n_c)`，`n_c` = 碰过通道 c 的载荷份数。

    为什么需要 mean
    ---------------
    每份载荷是在**干净基线上单独**试注入（α=0.5）后判定收不收的，`commit` 却把
    k 份直接相加：k=4 时这次真实改动是"被验证过的那一下"的 **4 倍**，而倍数还随
    k 漂（k=2~4 → 1.0~2.0 倍单客户端平均 Δ）。mean 之后 `alpha` 恢复成"相对一个
    客户端平均 Δ 的倍率"，与 k 无关；单份被验证的效果 ≈ 提交后的效果。

    计数按**通道**而不是除以 k：各客户端各选 top-ρ 通道、支持集不同，某通道只被
    1 个客户端碰过时除以 k 会把它稀释 k 倍。

    clip_rel>0 时是 trust region：每个张量上要求 `‖Δ̄‖₂ ≤ clip_rel·‖W_base‖₂`，
    超了就整张量等比缩放（只缩不放，不改方向）。基线范数恰好为 0 的张量
    （LayerNorm/卷积的零初始化 bias）没有相对尺度，跳过裁剪并计入 `n_zero_skip`。
    """
    params = _as_param_map(model)
    if str(mode).lower() != "mean":
        n = 0
        for pl in payloads:
            n += apply_payload(model, pl, alpha=alpha)
        # 统计口径与 mean 分支对齐（值本身仍是逐份 apply，与旧行为逐位相同）
        seen: Dict[str, List[torch.Tensor]] = {}
        for pl in payloads:
            for name, blk in pl["layers"].items():
                if name not in params:
                    continue
                seen.setdefault(name, []).append(blk["idx"].to(torch.long).reshape(-1))
        n_union = n_ge2 = 0
        for idxs in seen.values():
            allidx = torch.cat(idxs)
            uniq, cts = torch.unique(allidx, return_counts=True)
            n_union += int(uniq.numel())
            n_ge2 += int((cts > 1).sum().item())
        return {"n_applied": len(payloads), "n_vals": int(n), "n_vals_union": int(n_union),
                "n_touched_ge2": int(n_ge2), "n_clipped": 0, "n_zero_skip": 0,
                "max_rel": float("nan")}

    per: Dict[str, dict] = {}
    for pl in payloads:
        for name, blk in pl["layers"].items():
            p = params.get(name)
            if p is None:
                continue
            axis = int(blk["axis"]) % p.dim()
            d = per.setdefault(name, {"axis": axis, "idx": [], "val": []})
            d["idx"].append(blk["idx"].to(device=p.device, dtype=torch.long))
            d["val"].append(blk["val"].to(device=p.device, dtype=torch.float32))

    n_vals = n_vals_union = n_ge2 = n_clipped = n_zero_skip = 0
    worst_rel = float("nan")
    with torch.no_grad():
        for name, d in per.items():
            p = params[name]
            axis = d["axis"]
            idx_all = torch.cat(d["idx"])
            val_all = torch.cat(d["val"], dim=axis)
            if val_all.shape[axis] != idx_all.numel():
                raise RuntimeError("载荷形状不符：%s %s vs %d"
                                   % (name, tuple(val_all.shape), idx_all.numel()))
            uniq, inv = torch.unique(idx_all, return_inverse=True)   # uniq 升序
            cnt = torch.zeros(uniq.numel(), dtype=torch.float32, device=p.device)
            cnt.index_add_(0, inv, torch.ones_like(inv, dtype=torch.float32))
            shape = list(val_all.shape)
            shape[axis] = int(uniq.numel())
            acc = torch.zeros(shape, dtype=torch.float32, device=p.device)
            acc.index_add_(axis, inv, val_all)
            dm = acc / cnt.view([-1 if i == axis else 1 for i in range(len(shape))]).clamp(min=1.0)

            cur = p.index_select(axis, uniq).to(torch.float32)
            if clip_rel and clip_rel > 0:
                # ‖W_base‖ 用**整张量**（不是选中切片）：Δ 在未碰通道上恒为 0，
                # 所以 ‖Δ‖₂ == ‖dm‖₂，分母必须是整张量范数才符合"per-tensor"定义
                # ‖Δ‖ 是**实际注入量** α·Δ̄ 的范数（不是 α 之前的 Δ̄）
                dn = abs(float(alpha)) * float(dm.norm())
                wn = float(p.detach().to(torch.float32).norm())
                if wn <= 0.0:
                    # 零基线张量（LayerNorm.bias / 卷积 bias 全 0）没有相对尺度：
                    # 按 clip·‖W‖=0 会把它整块冻死，这类张量跳过裁剪、只计数
                    n_zero_skip += 1
                else:
                    rel = dn / max(wn, 1e-30)
                    if rel > float(clip_rel):
                        dm = dm * (float(clip_rel) * wn / max(dn, 1e-30))
                        n_clipped += 1
                    if not (worst_rel == worst_rel) or rel > worst_rel:
                        worst_rel = rel
            p.index_copy_(axis, uniq, (cur + float(alpha) * dm).to(p.dtype))
            n_vals += int(idx_all.numel())
            n_vals_union += int(uniq.numel())
            n_ge2 += int((cnt > 1).sum().item())

    return {"n_applied": len(payloads), "n_vals": int(n_vals),
            "n_vals_union": int(n_vals_union), "n_touched_ge2": int(n_ge2),
            "n_clipped": int(n_clipped), "n_zero_skip": int(n_zero_skip),
            "max_rel": worst_rel}


def restore(model: nn.Module, snap: Dict[str, torch.Tensor]) -> float:
    """bitwise 回滚，返回最大残差（应当严格 0）。"""
    params = _as_param_map(model)
    worst = 0.0
    with torch.no_grad():
        for name, t in snap.items():
            p = params.get(name)
            if p is None:
                continue
            p.copy_(t)
            worst = max(worst, float((p - t).abs().max()) if p.numel() else 0.0)
    return worst


def alpha_zero_check(model: nn.Module, payload: dict) -> float:
    """α=0 时注入的残差：证明"注入只动选中通道、且只动这么多"。"""
    snap = snapshot(model, payload)
    try:
        apply_payload(model, payload, alpha=0.0)
        return restore(model, snap)
    finally:
        restore(model, snap)


# --------------------------------------------------------------------- 对照载荷
def permute_payload(payload: dict, seed: int = 0) -> dict:
    """零信息对照①：量级/分布不变，但通道归属被打乱（不再"对准"任何通道）。"""
    g = torch.Generator().manual_seed(int(seed))
    out = {"meta": dict(payload["meta"]), "layers": {}}
    out["meta"]["control"] = "perm"
    for name, blk in payload["layers"].items():
        val, axis = blk["val"], int(blk["axis"])
        k = int(val.shape[axis])
        if k <= 1:
            out["layers"][name] = dict(blk)
            continue
        roll = int(torch.randint(1, k, (1,), generator=g))
        out["layers"][name] = {"stage": blk["stage"], "axis": axis,
                               "idx": blk["idx"], "val": torch.roll(val, roll, dims=axis)}
    return out


def gaussian_payload(payload: dict, seed: int = 0, scale: float = 1.0) -> dict:
    """零信息对照②：同 std 的高斯噪声（同样稀疏、同样量级，但没有方向）。"""
    g = torch.Generator().manual_seed(int(seed))
    out = {"meta": dict(payload["meta"]), "layers": {}}
    out["meta"]["control"] = "gauss"
    for name, blk in payload["layers"].items():
        val = blk["val"].float()
        std = float(val.std()) if val.numel() > 1 else float(val.abs().mean())
        noise = torch.randn(val.shape, generator=g) * (std * float(scale))
        out["layers"][name] = {"stage": blk["stage"], "axis": int(blk["axis"]),
                               "idx": blk["idx"], "val": noise.to(blk["val"].dtype)}
    return out
