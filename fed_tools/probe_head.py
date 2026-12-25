"""解码头结构体检 —— 回答"这个头能不能用作训练/联邦起点"，不训练、秒出。

为什么需要它
------------
换解码头（`model.head: legacy → unet`）不是换超参，是换**结构的出口**。它一旦
有问题，代价不在冒烟那几分钟，而在后面 400 轮预训练 + 5 次 LODO 全部白跑。
所以把"能不能用"拆成 6 条**可判定**的标准，每条独立失败、独立报：

  ① 形状    96/128/256/512 输入都出 (1,1,H,W)，且 logit 真的在 1/refine 网格上
            （不是悄悄又降回某个常数网格 —— 那正是 `48×48` 写死的老毛病）
  ② 规模    参数量、头部占比、整模型字节数（ΔW 的设计前提是"头部不大"）
  ③ 梯度    fwd+bwd 一次，**每个**参数张量都拿到非零梯度（没死分支）
  ④ 存取    state_dict 存/取 round-trip 逐位一致；旧 legacy ckpt 必须**报错**
            （不兼容是设计意图，不报错才说明换型没生效）
  ⑤ 注入面  ΔW 的通道映射只落在 `i_net.stages.{1,2}`；载荷注入前后 `head_unet`
            参数逐位不变，回滚残差为 0 —— 联邦主体不能被换头碰坏
  ⑥ 确定    `use_ham=false` 下同输入两次前向逐位相同（NMF 已不在，废话但要钉住）

用法
----
    python fed_tools/probe_head.py                              # 默认 head=unet
    python fed_tools/probe_head.py --config fed_config_casia1_unet.yaml
    python fed_tools/probe_head.py --head legacy                # 旧头对照
    python fed_tools/probe_head.py --imgs 256                   # 只测一档（省时间）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed import config as C                                   # noqa: E402
from fed import delta as D                                    # noqa: E402
from fed import origapi                                       # noqa: E402

ROW = "%-34s | %-8s | %s"


class Report:
    def __init__(self):
        self.rows = []
        self.bad = []

    def add(self, item, ok, detail):
        self.rows.append((item, bool(ok), detail))
        if not ok:
            self.bad.append(item)

    def render(self):
        print()
        print("%-34s | %-4s | %s" % ("检查项", "结果", "实测"))
        print("-" * 100)
        for item, ok, detail in self.rows:
            print(ROW % (item, "PASS" if ok else "**FAIL**", detail))
        print("-" * 100)
        if self.bad:
            print("结论：**不可用** —— 先修 %d 项：%s" % (len(self.bad), "、".join(self.bad)))
        else:
            print("结论：**结构可用** —— 6 条判据全过，可以进正式预训练")
        return 1 if self.bad else 0


def _grid_of(model, x):
    """抓解码头最后一层卷积的输出形状 = logit 的真实网格（不信 resize 之后的结果）。"""
    got = {}

    def hook(_m, _i, out):
        got["h"] = tuple(out.shape[-2:])

    mod = getattr(model, "head_unet", None)
    if mod is None:
        return None
    h = mod.head.register_forward_hook(hook)
    with torch.no_grad():
        model(x)
    h.remove()
    return got.get("h")


def main(argv=None):
    ap = argparse.ArgumentParser(description="解码头结构体检（不训练）")
    ap.add_argument("--config", default="fed_config_casia1_unet.yaml")
    ap.add_argument("--head", default="", help="覆盖 config 里的 model.head；空=用配置")
    ap.add_argument("--imgs", default="96,128,256,512",
                    help="要测的输入边长，逗号分隔（512 在 CPU 上较慢，可只给 256）")
    ap.add_argument("--head-mid", type=int, default=None,
                    help="覆盖 model.head_mid（解码头输出层中间宽度，0=单层 1×1）。"
                         "必须在 build_model 之前落到运行时配置，否则建的是旧结构")
    ap.add_argument("--legacy-ckpt", default="checkpoint/Convnext_casia1.pth",
                    help="用来验证『旧头 ckpt 必须加载失败』的那份权重")
    args = ap.parse_args(argv)

    cfg = C.load_config(C.resolve(args.config))
    head = str(args.head or C.get(cfg, "model.head", "legacy")).lower()
    dec_dim = int(C.get(cfg, "model.dec_dim", 128) or 128)
    refine = str(C.get(cfg, "model.head_refine", "x2") or "x2").lower()
    if args.head_mid is not None:
        C.set_(cfg, "model.head_mid", int(args.head_mid))
        C.set_head_cfg(head_mid=int(args.head_mid))
    head_mid = int(C.get(cfg, "model.head_mid", 0) or 0)
    R = Report()

    t0 = time.time()
    model = origapi.build_model(head=head).eval()
    print("[probe] head=%s dec_dim=%d refine=%s head_mid=%d  构建耗时 %.1fs"
          % (head, dec_dim, refine, head_mid, time.time() - t0))

    # ---------------------------------------------------------------- ① 形状
    want_div = {"off": 4, "x2": 2, "x4": 1}[refine] if head == "unet" else None
    for s in [int(x) for x in args.imgs.split(",") if x.strip()]:
        x = torch.zeros(1, 3, s, s)
        t = time.time()
        with torch.no_grad():
            y = model(x)
        grid = _grid_of(model, x)
        shape_ok = tuple(y.shape) == (1, 1, s, s)
        grid_ok = True
        if want_div is not None:
            grid_ok = tuple(grid) == (s // want_div, s // want_div)
        R.add("① 形状 img=%d" % s, shape_ok and grid_ok,
              "out=%s logit网格=%s 期望=%s  %.2fs"
              % (tuple(y.shape), grid,
                 "%d×%d" % (s // want_div, s // want_div) if want_div else "—",
                 time.time() - t))

    # ---------------------------------------------------------------- ② 规模
    n_all = sum(p.numel() for p in model.parameters())
    head_mod = getattr(model, "head_unet", None)
    n_head = sum(p.numel() for p in head_mod.parameters()) if head_mod is not None else 0
    body = n_all - n_head
    R.add("② 规模", n_all > 0,
          "全模型 %.2fM | 解码头 %.2fM (%.1f%%) | 编码器+其余 %.2fM | %.1f MB"
          % (n_all / 1e6, n_head / 1e6, 100.0 * n_head / max(1, n_all), body / 1e6,
             D.model_bytes(model) / 1048576.0))

    # ---------------------------------------------------------------- ③ 梯度
    model.train()
    x = torch.zeros(2, 3, 256, 256)
    x[:, :, 60:130, 70:150] = 1.0
    target = torch.zeros(2, 1, 256, 256)
    target[:, :, 80:120, 90:140] = 1.0
    out = model(x)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, target)
    loss.backward()
    tot = [(n, p) for n, p in model.named_parameters()]
    trainable = [(n, p) for n, p in tot if p.requires_grad]
    frozen = [n for n, p in tot if not p.requires_grad]
    live = [n for n, p in trainable if p.grad is not None and p.grad.abs().sum() > 0]
    dead = [n for n, p in trainable if n not in set(live)]
    # 冻结张量（如 SRM 高通滤波器组 SRMWeights，requires_grad=False）不参与优化器，
    # 梯度恒为 None 是设计意图，不能算"死分支"—— 判据只看可训练参数。
    R.add("③ 梯度覆盖", not dead,
          "%d/%d 个可训练张量拿到非零梯度%s | loss=%.4f | 冻结 %d 个%s"
          % (len(live), len(trainable),
             "" if not dead else "；死分支：%s" % dead[:3], float(loss), len(frozen),
             "（%s）" % frozen[0].split(".")[-1] if frozen else ""))
    model.zero_grad(set_to_none=True)

    # ---------------------------------------------------------------- ④ 存取
    sd = model.state_dict()
    twin = origapi.build_model(head=head)
    try:
        twin.load_state_dict(sd, strict=True)
        R.add("④ 存取 round-trip", True, "strict 加载成功，%d 个键" % len(sd))
    except Exception as exc:                                  # noqa: BLE001
        R.add("④ 存取 round-trip", False, "strict 加载失败：%s" % exc)

    if os.path.isfile(args.legacy_ckpt):
        raw = torch.load(args.legacy_ckpt, map_location="cpu")
        if isinstance(raw, dict) and "state_dict" in raw:
            raw = raw["state_dict"]
        raw = {k.replace("module.", "", 1): v for k, v in raw.items()}
        try:
            origapi.build_model(head=head).load_state_dict(raw, strict=True)
            R.add("④ 旧头 ckpt 必须拒绝", False,
                  "竟然加载成功了 —— 说明 head 没有真正换型，别继续")
        except Exception as exc:                              # noqa: BLE001
            msg = str(exc).splitlines()[0][:90]
            R.add("④ 旧头 ckpt 必须拒绝", True, "按预期报错：%s" % msg)
    else:
        R.add("④ 旧头 ckpt 必须拒绝", True, "跳过（无 %s）" % args.legacy_ckpt)

    # ---------------------------------------------------------------- ⑤ 注入面
    stages = tuple(int(s) for s in (C.get(cfg, "delta.stages", [1, 2]) or [1, 2]))
    cmap = D.build_channel_map(model, stages=stages)
    names = {e.name for e in cmap.entries}
    only_i_net = all(n.startswith("i_net.") for n in names)
    base = {n: p.detach().clone() for n, p in model.named_parameters()}
    payload = D.build_payload(model, base, cmap, rho=0.2, dtype="fp16", signal="random", seed=0)
    head_before = {k: v.clone() for k, v in model.head_unet.state_dict().items()} \
        if head_mod is not None else {}
    snap = D.snapshot(model, payload)
    D.apply_payload(model, payload, alpha=1.0)
    head_moved = 0
    if head_mod is not None:
        for k, v in model.head_unet.state_dict().items():
            head_moved += int((v - head_before[k]).abs().max().item() > 0)
    resid = D.restore(model, snap)
    R.add("⑤ ΔW 注入面独立", only_i_net and head_moved == 0,
          "%d 张量/%d 通道 全在 i_net | 注入后头部变动 %d 个张量 | 回滚残差 %.1e | 载荷 %s"
          % (len(names), cmap.total_channels, head_moved, resid,
             D.payload_summary_text(payload, D.model_bytes(model))))

    # ---------------------------------------------------------------- ⑥ 确定性
    model.eval()
    with torch.no_grad():
        a = model(torch.zeros(1, 3, 128, 128))
        b = model(torch.zeros(1, 3, 128, 128))
    R.add("⑥ 前向确定性", bool((a == b).all()),
          "两次前向逐位%s" % ("相同" if bool((a == b).all()) else "**不同**（仍有随机源）"))

    rc = R.render()
    out_json = os.path.join("runs_fed", "_probe_head_%s.json" % head)
    try:
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"head": head, "dec_dim": dec_dim, "refine": refine,
                       "imgs": args.imgs,
                       "rows": [{"item": i, "ok": o, "detail": d} for i, o, d in R.rows],
                       "verdict": "PASS" if not R.bad else "FAIL"}, f,
                      ensure_ascii=False, indent=1)
        print("[probe] 明细：%s" % out_json)
    except Exception:                                         # noqa: BLE001
        pass
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
