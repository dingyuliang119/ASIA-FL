"""注入前 / 注入后 热力图对比：从 test 分片里挑"对比效果最好"的 top-K 张出图。

要解决什么问题
--------------
`recal_thr.py` 给的是**数字**（mIoU、σ、Δ）。论文和汇报还需要**图**：
一张图上同时看到「原图 / 真值 / 注入前 / 注入后 / 差值」，并且要挑最能说明问题的那些样本，
而不是随手抽几张——随手抽的大概率是 Δ≈0 的平淡样本，反而让人怀疑方法没用。

因此本工具做两件事：
  1. 扫一遍 test 分片，对**每张图**算 `ΔIoU = IoU(after) − IoU(before)`；
  2. 按 `--rank`（默认 ΔIoU 降序）取 top-K，逐张出四联图 + top-K 总览长图。

两套图（同时产出，互不覆盖）
----------------------------
A. **注入前后 5 列图**（`top10_overview.png` / `case_XX_*.png`）：
   原图 / 真值 / 注入前概率 / 注入后概率 / Δprob。看"这一注入了什么"。

B. **多模型 热力图 + 预测掩膜 矩阵图**（`top10_models.png` / `case_XX_*_models.png`）：
   每列一个模型，**上行概率热力图、下行预测掩膜**（GT 绿色描边）。
   模型列 = 注入前（pretrain） + **各本地模型**（client_<域>_r<轮>.pth） + 服务端（global）。
   回答"本地专家 vs 服务端折中，各自把注意力放在哪、掩膜长什么样"。
   本地权重来自 `federated.save_clients: true` 的末轮落盘，见 fed_train.run_federated。

三个热力图通道
--------------
  - **预测概率热力图**（主）：`sigmoid(logits)`，与训练/评估同一口径，最可解释。
  - **Grad-CAM 特征热力图**（辅，`--no-feat` 可关）：在 `fusion_block` 输出（384×H×W，
    网格尺寸 = `model.grid_ratio × 输入`；2026-12-14 之前写死 48×48，旧 run 的图仍是 48）
    上做 CAM（`w = grad.mean(HW)`、`cam = relu(Σ w·A)`，对 `Σ sigmoid(logits)` 求导），
    回答"模型在关注哪里"。**不用 L2 能量**：`fusion_block` 以 LayerNorm 收尾，384 通道的
    L2 范数在空间上恒等于 √384（实测 CV=0.0000），画出来是一块纯色，没有任何信息。
  - **预测掩膜**：`prob >= thr` 的硬二值，红底叠加。和热力图用**同一个阈值**，
    所以"热"和"被判为篡改"对得上。

三个必须处理的坑（都不是本工具引入的）
--------------------------------------
1. **首个前向会改权重**：`BayarConv2d.forward` 里的 `bayarConstraint()` 直接改写
   `self.kernel.data`。加载权重后的第 1 个 pass 与稳态差 mIoU≈0.02，比要研究的效应还大。
   → 每份权重加载后固定丢弃 1 个预热 batch，**每份权重各丢一次**，否则差值里混着这 0.02。
2. **解码器随机性**：`hamburger.py` 的 NMF `rand_init=True`，每次前向重抽基向量。
   → 第 k 个 batch 前向**所有模型都 `manual_seed(seed+k)`**，让各模型吃同一组随机基向量，
     差异才只来自权重。
3. **真图（全背景）不能参与排序**：gt 全 0 时 IoU 恒为 0/1，ΔIoU 没有意义。
   → 默认 `--only-forged`，只保留有前景的样本。

口径
----
- 样本：`--split test`（默认，全程不参与训练与准入）；`admit` 可选但属弱泄漏。
- 阈值：`--thr 0.5` 固定，或 `--thr auto` 读 `thresholds.json` 的逐域 `t_star`。
  同一张图上的所有模型一律用**同一个阈值**，否则 Δ 里混着切点移动。
- 图里的标签全用英文：matplotlib 默认字体没有中文字形，中文会变成方块。

用法
----
    # 方案 B（8 轮）那组：注入前 = pretrain.pth，注入后 = global.pth
    python fed_tools/viz_heatmap.py --tag main --compare --topk 10

    # 方案 A（60 轮）跑完后：自动带上末轮落盘的 5 个本地模型
    python fed_tools/viz_heatmap.py --tag mainA --compare --topk 10

    # 只看"本域本地模型 vs 服务端"（默认），或把 5 个本地模型全画上
    python fed_tools/viz_heatmap.py --tag mainA --local-scope all

    # 显式给两份权重
    python fed_tools/viz_heatmap.py --before runs_fed/main/pretrain.pth \
        --after runs_fed/main/global.pth --out 实验结果分析/main/figs

产出（默认落在 `实验结果分析/<tag>/figs_heatmap/`）
    top10_overview.png       A 套：top-K 总览长图（K 行 × 5 列），直接进论文/汇报
    case_01_<域>_<stem>.png  A 套：单张高清图（5 列 + 各自色标）
    case_01_..._cam.png      A 套：Grad-CAM 对照（3 列：原图 / 注入前 / 注入后）
    top10_models.png         B 套：多模型矩阵长图（K 块 × 2 行：[热力图 / 掩膜]）
    case_01_..._models.png   B 套：单张多模型矩阵（2 行 × (2+模型数) 列）
    top10.csv               入选明细（ΔIoU、IoU、前景/背景概率、CAM 落点）
    models.csv              B 套逐 (样本 × 模型) 明细（IoU / pred_frac / 前景背景概率 / CAM）
    candidates.csv          全部候选的分数，便于换排序口径或人工挑图
    viz.json                机器可读的完整记录
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed import config as C
from fed import data as DATA
from fed import origapi
from fed.server import Server
from fed.utils import dump_json, hr, load_json, table

import matplotlib
matplotlib.use("Agg")                      # 无显示环境（服务器/ssh）必须用 Agg
import matplotlib.pyplot as plt            # noqa: E402

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 10,
})

CM_PROB = "turbo"          # 概率热力图：低=蓝、高=红，最符合"哪里热"的直觉
CM_DIFF = "RdBu_r"         # 有符号差：正（after 更高）= 红，负 = 蓝


# --------------------------------------------------------------------- 小工具
def _as_tensor(o):
    if isinstance(o, (list, tuple)):
        for x in o:
            if torch.is_tensor(x):
                return x
        return None
    return o if torch.is_tensor(o) else None


def _sanitize(s: str, maxlen: int = 48) -> str:
    s = re.sub(r"[^0-9A-Za-z._-]+", "_", str(s))
    return s[:maxlen].strip("_") or "x"


def _iou(prob: np.ndarray, gt: np.ndarray, thr: float) -> Tuple[float, float, float]:
    """返回 (iou, pred_frac, gt_frac)。gt 全 0 时 iou 记 nan（无前景，IoU 无定义）。"""
    p = prob >= thr
    g = gt > 0.5
    tp = float(np.logical_and(p, g).sum())
    fp = float(np.logical_and(p, ~g).sum())
    fn = float(np.logical_and(~p, g).sum())
    gt_frac = float(g.mean())
    if g.sum() == 0:
        return float("nan"), float(p.mean()), gt_frac
    return tp / max(1.0, tp + fp + fn), float(p.mean()), gt_frac


def _img_np(x: torch.Tensor) -> np.ndarray:
    """dataset 给的是 [3,H,W] 且已 /255；直接转 HWC float32。"""
    a = x.detach().cpu().float().numpy()
    if a.ndim == 3 and a.shape[0] in (1, 3):
        a = np.transpose(a, (1, 2, 0))
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    return np.clip(a, 0.0, 1.0)


# --------------------------------------------------------------------- 采集
def collect_weight(server: Server, ck: str, doms: Dict[str, dict], split: str,
                   thr_of: Dict[str, float], device, batch_size: int = 4,
                   num_workers: int = 0, logit_threshold: bool = False,
                   seed: int = 0, want_cam: bool = True,
                   max_per_domain: int = 0, quiet: bool = False,
                   keep_img: bool = True) -> List[dict]:
    """在一份权重上扫一遍样本，返回逐图记录（prob / cam / gt / 指标）。

    `cam` 是 `fusion_block` 输出上的 **Grad-CAM**（不是 L2 能量）：
    `weights = grad.mean(HW)`、`cam = relu(Σ_c w_c · A_c)`，对 `Σ sigmoid(logits)` 求导。
    为什么不用 L2 能量：`fusion_block` 结尾是 LayerNorm，384 通道的 L2 范数在空间上
    几乎恒等于 √384（实测 CV=0.0000），画出来是一块纯色，没有任何信息。
    CAM 的 CV≈1.1，能看出"模型在关注哪里"。

    `prob` 与 `cam` 都存 float16：256×256 的 float32 是 256 KB/张，几千张就上百 MB，
    而热力图只画到 8 bit，float16 精度远远够用（Δ 计算也在 float32 里做）。
    CAM 存之前先按**本图峰值**归一化到 0~1，避免 float16 溢出。

    `keep_img=False` 时**不存 img/gt**：多模型对比要扫 7~8 份权重，
    同一张图重复存 8 份 3×256×256 就是纯浪费（8 × 384 KB），
    像素只在锚点模型那一趟留一份，其余模型只留 prob/cam。
    """
    model = server.model
    origapi.load_checkpoint(model, ck, map_location=device)
    server.refresh_state()
    model.eval()
    model.to(device)

    acts: Dict[str, torch.Tensor] = {}

    def _hook(_m, _i, o):
        t = _as_tensor(o)
        if t is not None:
            acts["a"] = t          # 故意不 detach：Grad-CAM 需要靠它反传

    # Grad-CAM 的挂点随解码头而变：legacy 挂在 `fusion_block`（384ch @ 融合网格），
    # head=unet 时没有这个模块，改挂解码器最后一级 `head_unet.td[2]`（dec_dim @ /4）。
    if want_cam:
        if hasattr(model, "fusion_block"):
            _cam_mod = model.fusion_block
        elif hasattr(model, "head_unet"):
            _cam_mod = model.head_unet.td[2]
        else:
            _cam_mod = None
    else:
        _cam_mod = None
    h = _cam_mod.register_forward_hook(_hook) if _cam_mod is not None else None

    out: List[dict] = []
    try:
        # ① 预热：第 1 个前向会就地归一化 Bayar 核（改动 self.kernel.data），
        #    这一次的结果系统性偏低，直接丢掉。必须用**真实样本**喂，
        #    否则走到 Bayar 之前的形状就不对。
        warmed = False
        with torch.no_grad():
            for name, d in doms.items():
                ds = d.get(split)
                if not ds or len(ds) == 0:
                    continue
                x0, _m0, _c0 = ds[0]
                _ = model(x0.unsqueeze(0).to(device))
                warmed = True
                break
        if not warmed:
            return out

        for name, d in doms.items():
            ds = d.get(split)
            if not ds or len(ds) == 0:
                continue
            n_take = len(ds) if not max_per_domain else min(len(ds), int(max_per_domain))
            loader = torch.utils.data.DataLoader(
                torch.utils.data.Subset(ds, list(range(n_take))),
                batch_size=batch_size, shuffle=False, num_workers=num_workers,
                pin_memory=False, drop_last=False)
            thr = float(thr_of.get(name, 0.5))
            for bi, (x, masks, _cls) in enumerate(loader):
                # ② 随机基向量对齐：before/after 对同一个 batch 用同一个种子，
                #    差异才只来自权重，而不是"这次 NMF 抽到的基向量不一样"。
                torch.manual_seed(int(seed) + bi * 100003)
                x = x.to(device)
                gt = masks[0].to(device).float()

                cam = None
                if want_cam:
                    with torch.enable_grad():
                        model.zero_grad(set_to_none=True)
                        logits = _as_tensor(model(x))
                        A = acts.pop("a", None)
                        if logits is None:
                            raise RuntimeError("模型输出不是 tensor，无法出热力图")
                        if logits.dim() == 4:
                            logits = logits.squeeze(1)
                        if logits.shape[-2:] != gt.shape[-2:]:
                            logits = F.interpolate(logits.unsqueeze(1), size=gt.shape[-2:],
                                                   mode="bilinear", align_corners=True).squeeze(1)
                        prob = logits.float() if logit_threshold else torch.sigmoid(logits.float())
                        prob = prob.clamp(0.0, 1.0)
                        if A is not None and A.requires_grad and A.dim() == 4 and A.shape[1] > 1:
                            G = torch.autograd.grad(prob.sum(), A, retain_graph=False)[0]
                            w = G.float().mean(dim=(2, 3), keepdim=True)
                            cam = F.relu((w * A.float()).sum(dim=1, keepdim=True))
                            cam = F.interpolate(cam, size=gt.shape[-2:], mode="bilinear",
                                                align_corners=True).squeeze(1)
                            cam = cam.detach()
                    model.zero_grad(set_to_none=True)
                    logits = logits.detach()
                    prob = prob.detach()      # prob 是从带梯度的 logits 算出来的，取 numpy 前必须断开
                else:
                    with torch.no_grad():
                        logits = _as_tensor(model(x))
                        if logits is None:
                            raise RuntimeError("模型输出不是 tensor，无法出热力图")
                        if logits.dim() == 4:
                            logits = logits.squeeze(1)
                        if logits.shape[-2:] != gt.shape[-2:]:
                            logits = F.interpolate(logits.unsqueeze(1), size=gt.shape[-2:],
                                                   mode="bilinear", align_corners=True).squeeze(1)
                        prob = logits.float() if logit_threshold else torch.sigmoid(logits.float())
                        prob = prob.clamp(0.0, 1.0)

                for i in range(prob.shape[0]):
                    idx = bi * batch_size + i
                    if idx >= n_take:
                        break
                    pr = prob[i].cpu().numpy().astype(np.float32)
                    g = gt[i].cpu().numpy().astype(np.float32)
                    iou, pf, gf = _iou(pr, g, thr)
                    cm, peak = None, float("nan")
                    if cam is not None:
                        cv = cam[i].cpu().numpy().astype(np.float32)
                        peak = float(cv.max())
                        cm = (cv / peak) if peak > 1e-12 else np.zeros_like(cv)
                    rec = {
                        "domain": name, "index": int(idx),
                        "img": (_img_np(x[i]).astype(np.float16) if keep_img else None),
                        "gt": (g.astype(np.float16) if keep_img else None),
                        "prob": pr.astype(np.float16),
                        "cam": (cm.astype(np.float16) if cm is not None else None),
                        "cam_peak": peak,
                        "iou": iou, "pred_frac": pf, "gt_frac": gf, "thr": thr,
                    }
                    out.append(rec)
                acts.pop("a", None)
            if not quiet:
                print("  [%s] %-9s 扫完 %d 张（thr=%.2f）" % (os.path.basename(ck), name, n_take, thr),
                      flush=True)
    finally:
        if h is not None:
            h.remove()
    return out


def _key(rec: dict) -> Tuple[str, int]:
    return (rec["domain"], rec["index"])


# --------------------------------------------------------------------- 模型清单
_CLIENT_RE = re.compile(r"^client_(.+?)(?:_r(\d+))?\.pth$")


def discover_locals(run_dir: str, spec: str = "auto",
                    order: List[str] = ()) -> List[dict]:
    """找出末轮落盘的本地权重，返回 [{"client","label","kind","path","round"}]。

    `spec`：
      - `auto`（默认）：`<run_dir>/client_<域>_r<轮>.pth`，同域取**轮次最大**那份；
      - `none`：不找（只画服务端，A 套不受影响）；
      - 逗号分隔的路径/名字：显式指定（名字里没有 client_ 前缀也能用）。

    为什么还要 `order`：目录遍历顺序与 `data.domains` 不一致，图里的列序就会
    跟着文件系统的 inode 顺序变——同一份数据跑两次出两张列序不同的图，没法比。
    """
    if not spec or str(spec).lower() == "none":
        return []
    spec = str(spec)
    items: List[dict] = []
    if spec.lower() != "auto":
        for tok in [s.strip() for s in spec.split(",") if s.strip()]:
            p = tok if os.path.isabs(tok) or os.path.isfile(tok) else os.path.join(run_dir, tok)
            base = os.path.basename(p)
            m = _CLIENT_RE.match(base)
            dom = m.group(1) if m else os.path.splitext(base)[0].replace("client_", "")
            items.append({"client": dom, "label": "Local %s" % dom, "kind": "local:%s" % dom,
                          "path": p, "round": int(m.group(2)) if (m and m.group(2)) else 0})
        return items

    best: Dict[str, dict] = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "client_*.pth"))):
        m = _CLIENT_RE.match(os.path.basename(p))
        if not m:
            continue
        dom, rd = m.group(1), int(m.group(2) or 0)
        if dom not in best or rd > best[dom]["round"]:
            best[dom] = {"client": dom, "label": "Local %s" % dom, "kind": "local:%s" % dom,
                         "path": p, "round": rd}
    rank = {n: i for i, n in enumerate(order)}
    out = sorted(best.values(), key=lambda d: (rank.get(d["client"], 10 ** 6), d["client"]))
    if out:
        print("[本地] 找到 %d 份本地权重：%s"
              % (len(out), "、".join("%s(r%d)" % (d["client"], d["round"]) for d in out)))
    return out


def build_model_plan(models: List[dict], domain: str, scope: str = "own") -> List[dict]:
    """为某一条业务线的样本挑出该画哪几列模型。

    - `before`（预训练权重）永远排第一，`after`（服务端全局）永远排最后；
    - `scope=own`：只放**这条业务线自己的**本地模型。一张 columbia 的图配 columbia 的
      本地模型，列数与其余域一致（5 列），总览图能一排排对齐着看；
    - `scope=all`：5 个本地模型全上。回答"别的域的本地模型看到这张图会怎样"，
      是最直观的**专精 vs 通用**对照，但列数变成 2+5+1=8，总览图会宽一倍。

    顺序固定（before → locals → after），否则不同域的 case 之间列不对齐。
    """
    out: List[dict] = []
    for m in models:
        k = m["kind"]
        if k in ("before", "after"):
            out.append(m)
        elif k.startswith("local:") and (scope == "all" or k.split(":", 1)[1] == domain):
            out.append(m)
    out.sort(key=lambda m: {"before": 0, "after": 2}.get(m["kind"], 1))
    return out


def scan_domains_for(model: dict, doms: Dict[str, dict], scope: str) -> Dict[str, dict]:
    """某份权重需要扫哪些域。

    本地模型在 `own` 口径下只扫自己那一域（5 个模型 × 91 张 ≈ 455 张），
    在 `all` 口径下要扫全部域（5 × 455 ≈ 2275 张，多 5 倍算力）。
    前后两份权重本来就全扫。
    """
    k = model["kind"]
    if k.startswith("local:") and scope != "all":
        d = k.split(":", 1)[1]
        return {d: doms[d]} if d in doms else {}
    return dict(doms)


def rank_score(c: dict, rank: str = "delta") -> float:
    """挑图口径。nan（无前景）一律压到最低，不让它挤进榜。

    - `delta`：ΔIoU = IoU(after) − IoU(before)，**默认**。它回答"哪张图最能说明注入有用"，
      而不是"哪张图本来就没几个像素"。
    - `after`：只看注入后的绝对 IoU（"最好的结果长什么样"）。
    - `before`：注入前最差的（"注入前有多不会"）。
    """
    if rank == "after":
        v = c["iou_after"]
    elif rank == "before":
        v = c["iou_before"]
    else:
        v = c["iou_after"] - c["iou_before"]
    return v if v == v else -1e9


# --------------------------------------------------------------------- 绘图
def _draw_row(fig, axes, c: dict, k: int, dpi_scale: str = "single",
              show_label: bool = True) -> None:
    # 采集时为了省内存存的是 float16，matplotlib 的 imshow 只吃 float32/64，必须先转
    img = np.asarray(c["img"], dtype=np.float32)
    gt = np.asarray(c["gt"], dtype=np.float32)
    pb = np.asarray(c["prob"], dtype=np.float32)
    pa = np.asarray(c["prob_after"], dtype=np.float32)
    dp = pa - pb
    big = (dpi_scale == "single")

    axes[0].imshow(img)
    if show_label:
        axes[0].set_title("Image", fontsize=12 if big else 10)

    axes[1].imshow(img)
    if float(gt.max()) > 0.5:
        axes[1].contour((gt > 0.5).astype(np.float32), levels=[0.5],
                        colors=["#00e676"], linewidths=1.4 if big else 1.0)
    if show_label:
        axes[1].set_title("Ground truth (green)" if float(gt.max()) > 0.5 else "Ground truth (empty)",
                          fontsize=12 if big else 10)

    for ax, p, tag, val in ((axes[2], pb, "Before", c["iou_before"]),
                            (axes[3], pa, "After", c["iou_after"])):
        ax.imshow(img)
        im = ax.imshow(p, cmap=CM_PROB, vmin=-1e-6, vmax=1.0, alpha=0.55)
        delta = c["iou_after"] - c["iou_before"]
        sub = ("IoU %.3f" % val) if val == val else "IoU n/a"
        if tag == "After" and c["iou_before"] == c["iou_before"] and val == val:
            sub += "  (%+.3f)" % delta
        ax.set_title("%s\n%s" % (tag, sub), fontsize=12 if big else 9.5)
        if big:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            cb.ax.tick_params(labelsize=8)

    lim = float(np.percentile(np.abs(dp), 99.5)) if np.any(dp) else 0.2
    lim = max(0.15, min(0.8, lim))
    im2 = axes[4].imshow(dp, cmap=CM_DIFF, vmin=-lim, vmax=lim)
    axes[4].set_title("Delta prob (after - before)", fontsize=12 if big else 9.5)
    # 没有注入前权重时 Δprob 恒为 0，整格是白的——不加字会被当成"图画坏了"
    if not c.get("has_before", True):
        axes[4].text(0.5, 0.5, "n/a\n(no --compare)", transform=axes[4].transAxes,
                     ha="center", va="center", fontsize=11, color="#777777")
    if big:
        cb = fig.colorbar(im2, ax=axes[4], fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=8)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])


def draw_case(c: dict, path: str, dpi: int = 150) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.6))
    _draw_row(fig, axes, c, 0, "single")
    fig.suptitle("%s  |  %s  |  IoU %.3f -> %.3f  (delta %+.3f)"
                 % (c["domain"], c["stem"], c["iou_before"], c["iou_after"],
                    c["iou_after"] - c["iou_before"]),
                 fontsize=14, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def draw_overview(cases: List[dict], path: str, dpi: int = 130) -> None:
    k = len(cases)
    fig, axes = plt.subplots(k, 5, figsize=(21, 3.2 * k + 0.9), squeeze=False)
    for i, c in enumerate(cases):
        # 列名只在第 1 行写一次：每行重复 "Image / Ground truth" 只会把图挤花
        _draw_row(fig, axes[i], c, i, "overview", show_label=(i == 0))
        axes[i][0].set_ylabel("top%d  %s\n%s" % (i + 1, c["domain"], c["stem"]),
                              fontsize=10, rotation=0, ha="right", va="center", labelpad=46)
    fig.suptitle("Injection before vs after  (ranked by Delta IoU on test split)",
                 fontsize=16, y=0.996)
    fig.tight_layout(rect=(0.055, 0, 1, 0.982))
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def draw_cam(c: dict, path: str, dpi: int = 150) -> None:
    """特征热力图：`fusion_block` 上的 Grad-CAM，看"模型在关注哪里"。

    两栏都按**本图峰值**归一化到 0~1（同一色标），所以能比较**形状**；
    绝对强度写在标题里（peak），跨栏不要直接比颜色深浅。

    为什么不是 L2 能量：`fusion_block` 输出经过 LayerNorm，384 通道的 L2 范数
    在空间上恒等于 √384（实测 CV=0.0000），归一化后整张图同一个颜色，看不出任何结构。
    """
    cb, ca = c.get("cam_before"), c.get("cam_after")
    if cb is None or ca is None:
        return
    cb = np.asarray(cb, dtype=np.float32)
    ca = np.asarray(ca, dtype=np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    axes[0].imshow(np.asarray(c["img"], dtype=np.float32))
    axes[0].set_title("Image", fontsize=12)
    for ax, n, tag, peak in ((axes[1], cb, "Before", c.get("cam_peak_before")),
                             (axes[2], ca, "After", c.get("cam_peak_after"))):
        ax.imshow(np.asarray(c["img"], dtype=np.float32), alpha=0.35)
        im = ax.imshow(np.clip(n, 0.0, 1.0), cmap=CM_PROB, vmin=0.0, vmax=1.0, alpha=0.7)
        ax.set_title("%s  Grad-CAM (fusion layer)\nnormalized per image, peak %.2f"
                     % (tag, peak if peak == peak else 0.0), fontsize=10)
    cb2 = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.02)
    cb2.set_label("relative attention", fontsize=9)
    cb2.ax.tick_params(labelsize=8)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("%s  |  %s" % (c["domain"], c["stem"]), fontsize=13, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------- 多模型矩阵
# 这一套图回答的是另一个问题：**同一张图，不同模型各看到什么**。
# 上行是概率热力图（连续的、能看出"信心多高"），下行是硬掩膜（过了阈值的那张，
# 也就是指标真正算的那张）。两者必须同阈值，否则"热得发红但没被判"会让人以为画错了。

def _mask_rgba(mask, color=(1.0, 0.16, 0.12), alpha: float = 0.55) -> np.ndarray:
    """二值掩膜 → RGBA 叠加层。

    不用 `imshow(mask, cmap=...)`：那样整张图会被 plt 拉伸归一化，0/1 两值映射到
    色标两端，背景也跟着上色，看着像"到处都是篡改"。这里只给前景像素上色，
    背景 alpha=0 完全透明，原图透出来。
    """
    m = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
    rgba = np.zeros(m.shape + (4,), dtype=np.float32)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = color[0], color[1], color[2]
    rgba[..., 3] = m * float(alpha)
    return rgba


def _fmt_iou(v) -> str:
    return ("IoU %.3f" % v) if v == v else "IoU n/a"


def _draw_model_block(fig, ah, am, c: dict, show_names: bool = True,
                      big: bool = False):
    """画一个"样本 × 模型"的 2 行块：`ah` 热力图行、`am` 掩膜行。

    列 0 = Input，列 1 = Ground truth（上行绿描边 / 下行绿填色），
    列 2.. = 各模型（上行 `prob` 热力图、下行 `prob >= thr` 掩膜 + GT 绿描边）。

    返回最后一张热力图的 `AxesImage`，供外层加色标。
    """
    img = np.asarray(c["img"], dtype=np.float32)
    gt = np.asarray(c["gt"], dtype=np.float32)
    thr = float(c["thr"])
    fs = (11.0 if big else 8.0)
    has_gt = float(gt.max()) > 0.5

    ah[0].imshow(img)
    ah[0].set_title("Input", fontsize=fs)
    am[0].imshow(img)
    am[0].set_title("Input", fontsize=fs)

    ah[1].imshow(img)
    if has_gt:
        ah[1].contour((gt > 0.5).astype(np.float32), levels=[0.5],
                      colors=["#00e676"], linewidths=1.6 if big else 1.0)
    ah[1].set_title("Ground truth" if show_names else "", fontsize=fs)

    am[1].imshow(img, alpha=0.75)
    if has_gt:
        am[1].imshow(_mask_rgba(gt, color=(0.0, 0.9, 0.42), alpha=0.5))
    am[1].set_title("GT mask" if show_names else "", fontsize=fs)

    models = c.get("models") or []
    last = None
    for j, m in enumerate(models, start=2):
        if j >= len(ah):
            break
        prob = np.asarray(m["prob"], dtype=np.float32)
        head = m["label"] if show_names else ""
        sub = _fmt_iou(m["iou"])
        ah[j].imshow(img)
        last = ah[j].imshow(np.clip(prob, 0.0, 1.0), cmap=CM_PROB,
                            vmin=0.0, vmax=1.0, alpha=0.55)
        # 热力图上叠一圈很细的 GT 轮廓：不然"热点在哪"和"该在哪"要靠来回扫视比对，
        # 一排 5~8 个格子这样比对基本看不出差别。用**白色虚线**而不是绿色：
        # 热力图本身是 turbo，前景区大概率是青绿，绿线画上去等于隐形（实测看不出）。
        if has_gt:
            ah[j].contour((gt > 0.5).astype(np.float32), levels=[0.5],
                          colors=["#ffffff"], linewidths=1.1 if big else 0.8,
                          alpha=0.9, linestyles="--")
        ah[j].set_title(("%s\n%s" % (head, sub)) if head else sub, fontsize=fs)

        am[j].imshow(img, alpha=0.75)
        am[j].imshow(_mask_rgba(prob >= thr))
        if has_gt:
            am[j].contour((gt > 0.5).astype(np.float32), levels=[0.5],
                          colors=["#00e676"], linewidths=1.2 if big else 0.85)
        # 掩膜行只在单张图里写 pred 占比：总览图 × 10 张再写一遍就全是噪声。
        # 必须**折成两行**——横排一行写 "mask (>= 0.50) pred 12.3%"，列宽只有 2 英寸，
        # 相邻两列的标题会直接叠在一起。
        am[j].set_title("mask >= %.2f\npred %.1f%%" % (thr, 100.0 * float(m["pred_frac"]))
                        if big else "", fontsize=fs - 1.0)

    # 模型列少于分配列数时（某些域没有本地权重），把多余列关掉，不留白框
    for j in range(2 + len(models), len(ah)):
        ah[j].axis("off")
        am[j].axis("off")
    for ax in list(ah) + list(am):
        ax.set_xticks([])
        ax.set_yticks([])
    return last


def draw_models_case(c: dict, path: str, dpi: int = 150) -> bool:
    """单张多模型矩阵：2 行 × (2 + 模型数) 列。"""
    models = c.get("models") or []
    if not models:
        return False
    ncol = 2 + len(models)
    fig, axes = plt.subplots(2, ncol, figsize=(1.95 * ncol + 1.1, 6.3), squeeze=False)
    im = _draw_model_block(fig, axes[0], axes[1], c, show_names=True, big=True)
    axes[0][0].set_ylabel("P(forge)\nheatmap", fontsize=10, labelpad=8)
    axes[1][0].set_ylabel("predicted\nmask", fontsize=10, labelpad=8)
    if im is not None:
        cb = fig.colorbar(im, ax=axes[0][-1], fraction=0.026, pad=0.01)
        cb.set_label("P(forge)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    fig.suptitle("%s  |  %s  |  thr %.2f  |  upper: probability, lower: mask"
                 % (c["domain"], c["stem"], c["thr"]), fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return True


def draw_models_overview(cases: List[dict], path: str, dpi: int = 130) -> bool:
    """top-K 多模型总览：每个 case 占 2 行（热力图 / 掩膜），列在块之间对齐。"""
    cases = [c for c in cases if c.get("models")]
    if not cases:
        return False
    k = len(cases)
    ncol = 2 + max(len(c["models"]) for c in cases)
    fig, axes = plt.subplots(2 * k, ncol, figsize=(1.72 * ncol + 1.6, 1.85 * 2 * k + 1.0),
                             squeeze=False)
    for i, c in enumerate(cases):
        ah, am = list(axes[2 * i]), list(axes[2 * i + 1])
        _draw_model_block(fig, ah, am, c, show_names=(i == 0), big=False)
        # 每个块只在第 1 列挂一次标签：topN + 域 + 样本名。
        # 不写 "prob"/"mask" 小字——它必然和这个 ylabel 挤在一起（实测两行文字重叠），
        # 上下行的含义交给 suptitle 统一说明。
        ah[0].set_ylabel("top%-2d %s\n%s" % (i + 1, c["domain"], c["stem"][:20]),
                         fontsize=7.8, rotation=0, ha="right", va="center", labelpad=34)
    fig.suptitle("Per-sample models  |  upper: P(forge) heatmap, lower: predicted mask "
                 "(green = ground truth)\nranked by Delta IoU on test split",
                 fontsize=13, y=0.998)
    fig.tight_layout(rect=(0.05, 0, 1, 0.975))
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return True


# --------------------------------------------------------------------- 主流程
def parse_args(argv=None):
    p = argparse.ArgumentParser("viz_heatmap", description="注入前后热力图对比 + top-K 挑图")
    p.add_argument("--config", default="fed_config.yaml")
    p.add_argument("--tag", default="main", help="runs_fed/<tag>/ 下的 global.pth 与 pretrain.pth")
    p.add_argument("--after", default="", help="注入后权重（默认 runs_fed/<tag>/global.pth）")
    p.add_argument("--before", default="", help="注入前权重（默认 runs_fed/<tag>/pretrain.pth）")
    p.add_argument("--compare", action="store_true",
                   help="自动找 pretrain.pth 当 before；找不到就只画 after 单边")
    p.add_argument("--split", default="test", choices=["test", "admit", "train"])
    p.add_argument("--domains", default="", help="逗号分隔白名单，默认全部")
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--rank", default="delta", choices=["delta", "after", "before"],
                   help="挑选口径：delta=ΔIoU 降序（默认）；after=注入后 IoU 降序")
    p.add_argument("--per-domain", type=int, default=0,
                   help=">0 时每域各取前 N，再汇总排序（保证多域都有图）")
    p.add_argument("--thr", default="0.5",
                   help="像素阈值；给 auto 则读 thresholds.json 的逐域 t_star")
    p.add_argument("--thresholds", default="", help="thresholds.json 路径（--thr auto 时用）")
    p.add_argument("--only-forged", dest="only_forged", action="store_true", default=True)
    p.add_argument("--all-samples", dest="only_forged", action="store_false",
                   help="也保留全背景样本（IoU 无定义，排序不可用）")
    p.add_argument("--no-feat", dest="feat", action="store_false", default=True,
                   help="不抓 Grad-CAM、不出特征热力图（省一次反传，快一些）")
    p.add_argument("--locals", default="auto",
                   help="本地权重：auto=自动找 runs_fed/<tag>/client_*_r*.pth（默认）；"
                        "none=不画本地模型；或逗号分隔的路径/文件名")
    p.add_argument("--local-scope", default="own", choices=["own", "all"],
                   help="本地模型列：own=只放该样本所属域的本地模型（默认，列数固定好对齐）；"
                        "all=5 个本地模型全画（专精 vs 通用，算力与列数 ×5）")
    p.add_argument("--no-models", dest="models", action="store_false", default=True,
                   help="只出 A 套（注入前后 5 列），不画多模型矩阵")
    p.add_argument("--max-per-domain", type=int, default=0, help="每域最多扫多少张（0=全扫）")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="")
    p.add_argument("--out", default="")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = C.load_config(args.config)
    device = origapi.pick_device(args.device or None)
    img = int(C.get(cfg, "model.img_size", 256))
    nw = int(C.get(cfg, "recipe.num_workers", 0) or 0)

    run_dir = os.path.join(C.resolve(C.get(cfg, "project.run_root")), args.tag)
    after = args.after or os.path.join(run_dir, "global.pth")
    before = args.before
    if not before and args.compare:
        cand = [os.path.join(run_dir, "pretrain.pth"),
                os.path.join(C.resolve(C.get(cfg, "project.data_root")), "pretrain.pth")]
        before = next((p for p in cand if os.path.isfile(p)), "")

    if not os.path.isfile(after):
        print("[错误] 注入后权重不存在：%s" % after)
        print("       先跑训练，或用 --after 指定。")
        return 2
    if args.compare and not before:
        print("[警告] --compare 没找到 pretrain.pth；改为只出注入后单边（Δ 列恒为 0）")
    if before and not os.path.isfile(before):
        print("[警告] 注入前权重不存在：%s，忽略" % before)
        before = ""

    out_dir = args.out or os.path.join("实验结果分析", args.tag, "figs_heatmap")
    os.makedirs(out_dir, exist_ok=True)

    # 阈值表
    thr_of: Dict[str, float] = {}
    if str(args.thr).lower() == "auto":
        tp = args.thresholds or os.path.join(run_dir, "thresholds.json")
        tj = load_json(tp, {}) or {}
        for k, v in (tj.get("per_domain") or {}).items():
            try:
                thr_of[k] = float(v.get("t_star"))
            except (TypeError, ValueError):
                pass
        if not thr_of:
            print("[警告] --thr auto 但没读到 %s 的 t_star，全部回退 0.5" % tp)
    else:
        thr_of = {}

    def _thr(name: str) -> float:
        return float(thr_of.get(name, float(args.thr) if str(args.thr).lower() != "auto" else 0.5))

    print("[设定] 注入前 %s" % (before or "（无，单边）"))
    print("[设定] 注入后 %s" % after)
    print("[设定] 设备 %s｜split=%s｜rank=%s｜topk=%d｜thr=%s｜特征图 %s"
          % (device, args.split, args.rank, args.topk, args.thr,
             "开(Grad-CAM)" if args.feat else "关"))
    print("[设定] 多模型矩阵 %s（本地权重 %s，口径 %s）"
          % ("开" if args.models else "关", args.locals,
             "只用本域本地模型" if args.local_scope == "own" else "5 个本地模型全画"))
    print("[设定] 输出 %s" % out_dir)

    doms = DATA.build_domains(cfg, img, limit=int(C.get(cfg, "data.limit", 0) or 0),
                              verbose=not args.quiet)
    if args.domains:
        keep = [d.strip() for d in args.domains.split(",") if d.strip()]
        doms = {k: v for k, v in doms.items() if k in keep}
    if not doms:
        print("[错误] 没有可用的业务线")
        return 2

    args_obj = origapi.build_args(crop_size=[img, img],
                                  train_bs=int(C.get(cfg, "recipe.batch_size")),
                                  num_epochs=int(C.get(cfg, "recipe.num_epochs")))
    server = Server(cfg, device=str(device), args=args_obj)
    lt = bool(C.get(cfg, "eval.logit_threshold"))

    # 逐域阈值提前落定，两份权重必须用同一个值（否则 Δ 里混着切点移动）
    thr_map = {n: _thr(n) for n in doms}
    print("[设定] 逐域阈值 %s" % "、".join("%s %.3f" % (n, t) for n, t in thr_map.items()))

    kw = dict(split=args.split, thr_of=thr_map, device=device, batch_size=args.batch_size,
              num_workers=nw, logit_threshold=lt, seed=args.seed, want_cam=args.feat,
              max_per_domain=args.max_per_domain, quiet=args.quiet)

    # ---------------------------------------------------------------- 模型清单
    # 顺序固定：注入前 → 各本地模型（按 data.domains 顺序）→ 服务端。
    # 列序跟着配置走而不是跟着文件系统走，同一份数据重跑两次图才是同一张图。
    plans: List[dict] = []
    if before:
        plans.append({"label": "Before (pretrain)", "kind": "before", "path": before})
    if args.models:
        locals_ = discover_locals(run_dir, args.locals, order=list(doms.keys()))
        for d in locals_:
            if d["client"] not in doms:
                print("[警告] 本地权重 %s 不在 domains 里，跳过" % os.path.basename(d["path"]))
                continue
            if not os.path.isfile(d["path"]):
                print("[警告] 本地权重不存在：%s，跳过" % d["path"])
                continue
            d["label"] = "Local %s" % d["client"]
            plans.append(d)
        if not locals_ and args.locals != "none":
            print("[警告] 没找到 client_*.pth（%s）。本地模型只在末轮落盘：\n"
                  "        把 fed_config.yaml 的 federated.save_clients 设成 true 后重跑末轮；\n"
                  "        或用 --locals 显式指定权重路径。" % os.path.join(run_dir, "client_*.pth"))
    plans.append({"label": "Server (global)", "kind": "after", "path": after})

    scanned: Dict[str, Dict[Tuple[str, int], dict]] = {}
    for m in plans:
        dm = scan_domains_for(m, doms, args.local_scope)
        if not dm:
            continue
        # 像素只在服务端那一趟留：8 份模型各存一份 3×256×256 纯属浪费内存
        keep = (m["kind"] == "after")
        hr("扫描 %s" % m["label"])
        recs = collect_weight(server, m["path"], dm, keep_img=keep, **kw)
        scanned[m["label"]] = {_key(r): r for r in recs}
    ra = list(scanned.get("Server (global)", {}).values())
    if not ra:
        print("[错误] 没扫到任何样本")
        return 2
    rb = scanned.get("Before (pretrain)", {})

    # ---------------------------------------------------------------- 组装候选
    cand: List[dict] = []
    for r in ra:
        pr = r["prob"].astype(np.float32)
        g = r["gt"].astype(np.float32)
        o = rb.get(_key(r))
        pb = o["prob"].astype(np.float32) if o else pr
        iou_b = o["iou"] if o else r["iou"]
        gf = r["gt_frac"]
        if args.only_forged and not (gf > 0.0):
            continue
        # 概率统计：整体抬升 vs 只在前景抬升，是"工作点漂移"和"真变好"的分界
        fg = g > 0.5
        cb = (o or {}).get("cam")
        ca = r.get("cam")

        def _cm_mean(cm, mask):
            if cm is None or not mask.any():
                return float("nan")
            return float(np.asarray(cm, dtype=np.float32)[mask].mean())

        # 这张图该配哪几列：本域的本地模型 + 前后两份（scope=all 时 5 个本地全上）
        mcols: List[dict] = []
        if args.models:
            for m in build_model_plan(plans, r["domain"], args.local_scope):
                rec = scanned.get(m["label"], {}).get(_key(r))
                if rec is None:
                    continue
                mcols.append({"label": m["label"], "kind": m["kind"],
                              "prob": rec["prob"], "cam": rec["cam"],
                              "iou": float(rec["iou"]), "pred_frac": float(rec["pred_frac"]),
                              "cam_peak": float(rec.get("cam_peak", float("nan")))})
        else:
            mcols = [{"label": "Before (pretrain)", "kind": "before", "prob": pb.astype(np.float16),
                      "cam": cb, "iou": float(iou_b),
                      "pred_frac": float(o["pred_frac"]) if o else float(r["pred_frac"]),
                      "cam_peak": float((o or {}).get("cam_peak", float("nan")))},
                     {"label": "Server (global)", "kind": "after", "prob": pr.astype(np.float16),
                      "cam": ca, "iou": float(r["iou"]), "pred_frac": float(r["pred_frac"]),
                      "cam_peak": float(r.get("cam_peak", float("nan")))}]

        cand.append({
            "domain": r["domain"], "index": r["index"], "thr": r["thr"],
            "stem": _stem_of(doms[r["domain"]], args.split, r["index"]),
            "img": r["img"], "gt": r["gt"], "has_before": bool(before),
            "prob": pb, "prob_after": pr,
            "models": mcols,
            "cam_before": cb, "cam_after": ca,
            "cam_peak_before": float((o or {}).get("cam_peak", float("nan"))),
            "cam_peak_after": float(r.get("cam_peak", float("nan"))),
            "iou_before": float(iou_b), "iou_after": float(r["iou"]),
            "pred_frac_before": float(o["pred_frac"]) if o else float(r["pred_frac"]),
            "pred_frac_after": float(r["pred_frac"]),
            "gt_frac": float(gf),
            "prob_mean_before": float(pb.mean()),
            "prob_mean_after": float(pr.mean()),
            "prob_fg_before": float(pb[fg].mean()) if fg.any() else float("nan"),
            "prob_fg_after": float(pr[fg].mean()) if fg.any() else float("nan"),
            "prob_bg_before": float(pb[~fg].mean()) if (~fg).any() else float("nan"),
            "prob_bg_after": float(pr[~fg].mean()) if (~fg).any() else float("nan"),
            # CAM 落在前景/背景的比例：注意力有没有落在篡改区，用它可量化
            "cam_fg_before": _cm_mean(cb, fg), "cam_fg_after": _cm_mean(ca, fg),
            "cam_bg_before": _cm_mean(cb, ~fg), "cam_bg_after": _cm_mean(ca, ~fg),
        })

    if not cand:
        print("[错误] 没有可排序的候选（全是全背景样本？加 --all-samples 看看）")
        return 2

    # ---------------------------------------------------------------- 排序挑图
    cand.sort(key=lambda c: rank_score(c, args.rank), reverse=True)
    top: List[dict] = []
    if args.per_domain > 0:
        for name in doms:
            sub = [c for c in cand if c["domain"] == name][:args.per_domain]
            top.extend(sub)
        top.sort(key=lambda c: rank_score(c, args.rank), reverse=True)
        top = top[:args.topk]
    else:
        top = cand[:args.topk]

    # top-K 被 1~2 个域包场时，其余域的本地模型根本不会露面——图看着没问题，
    # 但"各本地模型"其实只画了其中一两个。这里当场说出来，别等看图的人发现。
    if args.models:
        local_kinds = {m["kind"] for m in plans if m["kind"].startswith("local:")}
        seen = {m["kind"] for c in top for m in c["models"]}
        miss = [k.split(":", 1)[1] for k in sorted(local_kinds - seen)]
        if miss:
            print("[提示] top-%d 里没有这些域的样本：%s —— 它们的本地模型不会出现在图里；"
                  "加 --per-domain 2 可保证每域都有。" % (len(top), "、".join(miss)))

    # ---------------------------------------------------------------- 出表
    rows = []
    for i, c in enumerate(top, 1):
        rows.append([str(i), c["domain"], c["stem"][:22],
                     "%.3f" % c["iou_before"], "%.3f" % c["iou_after"],
                     "%+.3f" % (c["iou_after"] - c["iou_before"]),
                     "%.3f" % c["gt_frac"],
                     "%.3f→%.3f" % (c["pred_frac_before"], c["pred_frac_after"]),
                     "%.1f→%.1f" % (100 * c["prob_fg_before"], 100 * c["prob_fg_after"]),
                     "%.1f→%.1f" % (100 * c["prob_bg_before"], 100 * c["prob_bg_after"])])
    hr("Top-%d（按 %s 排序；阈值 %.2f）" % (len(top), args.rank, float(top[0]["thr"]) if top else 0.5))
    print("\n".join(table(
        ["#", "业务线", "样本", "IoU前", "IoU后", "ΔIoU", "前景占比",
         "pred_frac", "前景区概率%", "背景区概率%"], rows,
        rights=[True, False, False, True, True, True, True, True, True, True])))

    d_all = np.array([c["iou_after"] - c["iou_before"] for c in cand], dtype=np.float64)
    d_all = d_all[np.isfinite(d_all)]
    print("\n[统计] 候选 %d 张：ΔIoU 均值 %+.4f｜中位 %+.4f｜>0 占 %.1f%%｜最大值 %+.3f"
          % (len(cand), d_all.mean(), float(np.median(d_all)),
             100.0 * float((d_all > 0).mean()), float(d_all.max())))
    print("[统计] 前景区概率均值 前→后：%.3f→%.3f｜背景区：%.3f→%.3f"
          "（两栏同涨 = 整体抬升/工作点漂移；只前景涨才是真判别力提升）"
          % (np.nanmean([c["prob_fg_before"] for c in cand]),
             np.nanmean([c["prob_fg_after"] for c in cand]),
             np.nanmean([c["prob_bg_before"] for c in cand]),
             np.nanmean([c["prob_bg_after"] for c in cand])))

    # ---------------------------------------------------------------- 逐模型统计
    # 这一张表是"联邦到底有没有用"的现场证据：
    # 本地模型也只在自己那域上采样（own 口径），所以 n 不同、不能横向比绝对值，
    # 但同一个域内 本地 vs 服务端 是**同一批图、同一阈值**，可以直接比。
    mstats: List[dict] = []
    if args.models:
        labels: List[str] = []
        for c in cand:
            for m in c["models"]:
                if m["label"] not in labels:
                    labels.append(m["label"])
        for lb in labels:
            ious, pfs, fgs, bgs = [], [], [], []
            for c in cand:
                for m in c["models"]:
                    if m["label"] != lb:
                        continue
                    ious.append(m["iou"])
                    pfs.append(m["pred_frac"])
                    g = np.asarray(c["gt"], dtype=np.float32) > 0.5
                    p = np.asarray(m["prob"], dtype=np.float32)
                    if g.any():
                        fgs.append(float(p[g].mean()))
                    if (~g).any():
                        bgs.append(float(p[~g].mean()))
            ious = np.array([v for v in ious if v == v], dtype=np.float64)
            mstats.append({"label": lb, "n": int(len(pfs)),
                           "iou": float(ious.mean()) if ious.size else float("nan"),
                           "pred_frac": float(np.mean(pfs)) if pfs else float("nan"),
                           "prob_fg": float(np.mean(fgs)) if fgs else float("nan"),
                           "prob_bg": float(np.mean(bgs)) if bgs else float("nan")})
        hr("逐模型均值（同一批候选，阈值统一）")
        print("\n".join(table(
            ["模型", "张数", "IoU", "pred_frac", "前景区概率", "背景区概率"],
            [[m["label"], str(m["n"]), "%.4f" % m["iou"], "%.4f" % m["pred_frac"],
              "%.4f" % m["prob_fg"], "%.4f" % m["prob_bg"]] for m in mstats],
            rights=[False, True, True, True, True, True])))
        print("[提示] 本地模型%s，n 与服务端不同；要比绝对值请按域分开看 models.csv，"
              "别拿本表的均值直接横比。"
              % ("只有本域的图（own 口径）" if args.local_scope == "own"
                 else "在全部候选上都扫了（all 口径），可直接横比"))

    # ---------------------------------------------------------------- 落盘
    for i, c in enumerate(top, 1):
        base = "case_%02d_%s_%s" % (i, _sanitize(c["domain"]), _sanitize(c["stem"]))
        draw_case(c, os.path.join(out_dir, base + ".png"), dpi=args.dpi)
        if args.feat and c.get("cam_before") is not None and c.get("cam_after") is not None:
            draw_cam(c, os.path.join(out_dir, base + "_cam.png"), dpi=args.dpi)
        if args.models:
            draw_models_case(c, os.path.join(out_dir, base + "_models.png"), dpi=args.dpi)
    ov = os.path.join(out_dir, "top%d_overview.png" % len(top))
    draw_overview(top, ov, dpi=max(80, int(args.dpi * 0.85)))
    ov_m = ""
    if args.models:
        ov_m = os.path.join(out_dir, "top%d_models.png" % len(top))
        if not draw_models_overview(top, ov_m, dpi=max(80, int(args.dpi * 0.85))):
            ov_m = ""

    def _write_csv(path: str, items: List[dict]) -> None:
        with open(path, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["rank", "domain", "stem", "index", "thr",
                        "iou_before", "iou_after", "delta_iou",
                        "gt_frac", "pred_frac_before", "pred_frac_after",
                        "prob_mean_before", "prob_mean_after",
                        "prob_fg_before", "prob_fg_after",
                        "prob_bg_before", "prob_bg_after",
                        "cam_fg_before", "cam_fg_after", "cam_bg_before", "cam_bg_after",
                        "cam_peak_before", "cam_peak_after", "image"])
            for i, c in enumerate(items, 1):
                w.writerow([i if items is top else "", c["domain"], c["stem"], c["index"],
                            "%.4f" % c["thr"],
                            "%.6f" % c["iou_before"], "%.6f" % c["iou_after"],
                            "%+.6f" % (c["iou_after"] - c["iou_before"]),
                            "%.6f" % c["gt_frac"],
                            "%.6f" % c["pred_frac_before"], "%.6f" % c["pred_frac_after"],
                            "%.6f" % c["prob_mean_before"], "%.6f" % c["prob_mean_after"],
                            "%.6f" % c["prob_fg_before"], "%.6f" % c["prob_fg_after"],
                            "%.6f" % c["prob_bg_before"], "%.6f" % c["prob_bg_after"],
                            "%.6f" % c["cam_fg_before"], "%.6f" % c["cam_fg_after"],
                            "%.6f" % c["cam_bg_before"], "%.6f" % c["cam_bg_after"],
                            "%.6f" % c["cam_peak_before"], "%.6f" % c["cam_peak_after"],
                            _img_path_of(doms[c["domain"]], args.split, c["index"])])

    p_top = os.path.join(out_dir, "top%d.csv" % len(top))
    p_cand = os.path.join(out_dir, "candidates.csv")
    _write_csv(p_top, top)
    _write_csv(p_cand, cand)

    # 多模型明细用**长表**（一行 = 一个 样本×模型），而不是给每个模型加两列：
    # 模型数随 scope 变（5 或 8），宽表的列名会跟着变，下游脚本没法稳定解析。
    p_models = ""
    if args.models:
        p_models = os.path.join(out_dir, "models.csv")
        with open(p_models, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["rank", "domain", "stem", "index", "thr", "model", "kind",
                        "iou", "pred_frac", "gt_frac", "prob_mean", "prob_fg", "prob_bg",
                        "cam_fg", "cam_bg", "cam_peak", "image"])
            for i, c in enumerate(top, 1):
                g = np.asarray(c["gt"], dtype=np.float32) > 0.5
                for m in c["models"]:
                    p = np.asarray(m["prob"], dtype=np.float32)
                    cm = m.get("cam")
                    cm = None if cm is None else np.asarray(cm, dtype=np.float32)
                    w.writerow([i, c["domain"], c["stem"], c["index"], "%.4f" % c["thr"],
                                m["label"], m["kind"], "%.6f" % m["iou"],
                                "%.6f" % m["pred_frac"], "%.6f" % c["gt_frac"],
                                "%.6f" % float(p.mean()),
                                "%.6f" % (float(p[g].mean()) if g.any() else float("nan")),
                                "%.6f" % (float(p[~g].mean()) if (~g).any() else float("nan")),
                                "%.6f" % (float(cm[g].mean()) if (cm is not None and g.any())
                                          else float("nan")),
                                "%.6f" % (float(cm[~g].mean()) if (cm is not None and (~g).any())
                                          else float("nan")),
                                "%.6f" % m.get("cam_peak", float("nan")),
                                _img_path_of(doms[c["domain"]], args.split, c["index"])])

    dump_json(os.path.join(out_dir, "viz.json"), {
        "after": after, "before": before or None, "split": args.split,
        "rank": args.rank, "topk": len(top), "thr": args.thr,
        "thresholds": thr_map, "logit_threshold": lt, "device": str(device),
        "n_candidates": len(cand),
        "models": [{"label": m["label"], "kind": m["kind"], "path": m["path"]}
                   for m in plans],
        "local_scope": args.local_scope,
        "model_stats": mstats,
        "stats": {"delta_mean": float(d_all.mean()) if d_all.size else None,
                  "delta_median": float(np.median(d_all)) if d_all.size else None,
                  "delta_max": float(d_all.max()) if d_all.size else None,
                  "frac_improved": float((d_all > 0).mean()) if d_all.size else None},
        "top": [{k: v for k, v in c.items()
                 if k not in ("img", "gt", "prob", "prob_after", "cam_before", "cam_after",
                              "models")}
                | {"models": [{kk: vv for kk, vv in m.items() if kk not in ("prob", "cam")}
                              for m in c.get("models", [])]}
                for c in top],
    })

    print("\n[产出] %s" % ov)
    if ov_m:
        print("[产出] %s（多模型：上行热力图 / 下行掩膜）" % ov_m)
    print("[产出] %s（%d 张单图%s）"
          % (out_dir, len(top), "，含 *_models.png" if args.models else ""))
    print("[产出] %s / %s" % (p_top, p_cand))
    if p_models:
        print("[产出] %s（逐 样本×模型 明细）" % p_models)
    if args.rank == "delta":
        print("[提示] ΔIoU 是逐图量，单图方差大：论文明细以 recal_thr.py 的稳态均值为准，"
              "本图只用来**展示机制**（哪里被点亮、哪里被压下去）。")
    return 0


# --------------------------------------------------------------------- 索引
def _pairs_of(d: dict, split: str):
    ds = d.get(split)
    return list(getattr(ds, "pairs", []) or [])


def _stem_of(d: dict, split: str, idx: int) -> str:
    ps = _pairs_of(d, split)
    if 0 <= idx < len(ps):
        return os.path.splitext(os.path.basename(ps[idx][0]))[0]
    return "idx%d" % idx


def _img_path_of(d: dict, split: str, idx: int) -> str:
    ps = _pairs_of(d, split)
    return ps[idx][0] if 0 <= idx < len(ps) else ""


if __name__ == "__main__":
    sys.exit(main())
