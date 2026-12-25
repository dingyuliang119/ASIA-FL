"""CPU 端到端核对 `Server.pretrain` 的日志行（合成数据，只写系统临时目录）。

为什么要有它
------------
`fed/server.py` 的每轮日志是**唯一的现场读数**。它一旦串位（占位符与实参不匹配、
字段名指错数据集、缺值打成 nan），光看数字是发现不了的 —— 历史上就看错过两次：
把 `miou`（含背景）读成"定位有一半准"、把 `acc 0.77 < 空预测 0.90` 读成"还行"。

这个脚本在 CPU 上跑 3 个 epoch 的小模型（img 64，columbia 合成 20 张），把三种
分支都走一遍，然后**断言**日志里该出现/不该出现的东西：

  1. LEGEND 只在 ep1 打一次（不是每轮都打）；
  2. 每轮恰好一行 `[pretrain] ep<N>`，且 N 从 1 连续递增；
  3. 这一行里不含 `nan`（缺值必须是 `—`）；
  4. `选模键` 字段等于本次传进去的 select_by；
  5. 训练集段与留出集段是两段独立的数，且训练集 IoU 不该是 `—`（train_probe>0）。
  6. 用 `--select tr_iou_fg` 时，循环**之前**必须打一条"存的是背得最熟那轮"的告警。

用法
----
    python fed_tools/_verify_pretrain_log.py            # 默认 select_by=tr_iou_fg
    python fed_tools/_verify_pretrain_log.py --select iou_fg_t
"""
from __future__ import annotations

import argparse
import io
import os
import re
import sys
import contextlib

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

import torch

from fed import config as C
from fed import data as Da
from fed.server import Server


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", default="tr_iou_fg")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--img", type=int, default=64)
    ap.add_argument("--head-mid", type=int, default=0,
                    help="解码头输出层中间宽度（0=单层 1×1）。改用 32 可以在真训练循环里"
                         "确认加宽后的输出层确实拿到梯度、且不产生 NaN")
    ap.add_argument("--edge", default="off", choices=["on", "off"],
                    help="/4 轻量门控分支（head_edge）。用来在真训练循环里确认"
                         "门控确实拿到梯度、且不产生 NaN —— 构造期检查由 "
                         "fed_tools/probe_head.py 的 M6 覆盖")
    args = ap.parse_args()

    from fed_tools import _mk_central_smoke as MKS      # import 时即生成合成数据

    # 合成域默认只有 20 张，而 build_pretrain 切验证集的条件是 `len(pairs) > 20`
    # （严格大于）——20 张时 n_val=0，留出集整段是空的，扫阈值那几项永远不出现。
    # 补到 30 张，让"有验证集"的那条分支真被走到。
    MKS.make(os.path.join(MKS.root, "columbia"), 30)
    MKS.make(os.path.join(MKS.root, "DSO"), 30, n_empty=3)
    MKS.make(os.path.join(MKS.root, "NIST16"), 30, invert=True, n_empty=2)

    cfg = C.load_config(MKS.cfg)
    # 三个合成域都要接上，否则分支覆盖不全：
    #   columbia 常规极性 20 张；DSO 混 3 张纯真图；NIST16 极性翻转 + 2 张纯真图。
    # 每域 20 张才会触发 build_pretrain 的 `len(pairs) > 20` 判断——只给一个域时
    # n_val=0，留出集整段是空的，扫阈值那几项也永远不出现，等于白测。
    _srcs = [{"kind": k, "root": os.path.join(MKS.root, d)}
             for k, d in (("columbia", "columbia"),
                          ("dso", "DSO"),
                          ("nist16", "NIST16"))]
    C.set_(cfg, "project.run_root", os.path.join(MKS.root, "runs"))
    C.set_(cfg, "model.img_size", int(args.img))
    C.set_(cfg, "model.head", "unet")
    C.set_(cfg, "model.dec_dim", 128)
    C.set_(cfg, "model.head_refine", "x2")
    C.set_(cfg, "model.use_ham", False)
    C.set_(cfg, "model.grid_ratio", 0.25)
    C.set_(cfg, "server_pretrain.sources", _srcs)
    C.set_(cfg, "server_pretrain.epochs", int(args.epochs))
    C.set_(cfg, "server_pretrain.batch_size", 4)
    C.set_(cfg, "server_pretrain.val_frac", 0.25)
    C.set_(cfg, "server_pretrain.val_split", "group")
    C.set_(cfg, "server_pretrain.train_probe", 8)
    C.set_(cfg, "server_pretrain.sweep_thr", True)
    C.set_(cfg, "server_pretrain.save_every", 0)
    C.set_(cfg, "recipe.lr_strategy", [2e-4])
    # 运行时开关也必须同步：build_model() 读的是 C.*()，不是 cfg 里的字面值
    C.set_grid_ratio(0.25)
    C.set_use_ham(False)
    C.set_head_cfg(kind="unet", dec_dim=128, refine="x2", edge=(args.edge == "on"),
                   head_mid=int(args.head_mid))
    C.set_(cfg, "model.head_edge", args.edge == "on")

    ds, info = Da.build_pretrain(cfg, int(args.img), verbose=True)
    srv = Server(cfg, device="cpu")

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        hist = srv.pretrain(ds, val_ds=info.get("val"), val_tampered=info.get("val_tampered"),
                            epochs=int(args.epochs), batch_size=4,
                            sampler=info.get("sampler"), decay_step=1,
                            lr_strategy=[2e-4],
                            loss_scope="batch", num_workers=0,
                            select_by=args.select, verbose=True)
    out = buf.getvalue()

    # 训练过程中的 print 被重定向了，但 build_pretrain/Server 构造的也一起进来了，
    # 只挑 [pretrain] 与图例行看。
    print(out)

    rows = [ln for ln in out.splitlines() if ln.startswith("[pretrain] ep")]
    fails = []

    def chk(ok: bool, msg: str) -> None:
        print(("  [OK]   " if ok else "  [FAIL] ") + msg)
        if not ok:
            fails.append(msg)

    print("\n==== 断言 ====")
    chk(len(rows) == int(args.epochs),
        "日志行数 = epochs（%d == %d）" % (len(rows), args.epochs))
    eps = [int(re.match(r"\[pretrain\] ep(\d+)", r).group(1)) for r in rows]
    chk(eps == list(range(1, int(args.epochs) + 1)),
        "epoch 序号从 1 连续递增：%s" % eps)
    chk(out.count("[指标图例]") == 1,
        "图例只打 1 次（实际 %d 次）" % out.count("[指标图例]"))
    chk(all("nan" not in r for r in rows),
        "每行不含 nan（缺值须渲染为 —）")
    chk(all(("选模键 %s" % args.select) in r for r in rows),
        "选模键字段 = %s" % args.select)
    chk(all("训练集 IoU" in r and "留出集 IoU" in r for r in rows),
        "训练集/留出集两段都在")
    if int(C.get(cfg, "server_pretrain.train_probe", 0) or 0) > 0:
        chk(all("训练集 IoU    —" not in r and "训练集 IoU —" not in r for r in rows),
            "train_probe>0 时训练集 IoU 有数（不是 —）")
    if len(info.get("val") or []) > 0:
        chk(all("留出集 IoU    —" not in r for r in rows),
            "有留出集时 IoU 有数（%d 张）" % len(info["val"]))
        chk(any(re.search(r"cov \d+\.\d\dx", r) for r in rows),
            "cov 至少有一轮是数值（不是 —）")
        if bool(C.get(cfg, "server_pretrain.sweep_thr", False)):
            chk(any("[@" in r for r in rows), "开了 sweep_thr 时打出 [@阈值→IoU]")
    chk(all("mIoU2类" in r and "含背景" in r for r in rows),
        "mIoU2类 带（含背景）标注，不会被当定位精度读")
    chk(all("全背景" in r for r in rows),
        "像素acc 带（全背景）基线")
    if str(args.select).startswith("tr_"):
        chk("背得最熟" in out, "tr_* 选模键：循环前打出了'背得最熟'告警")
    else:
        chk("背得最熟" not in out, "非 tr_* 选模键：不应有'背得最熟'告警（避免噪声）")
    chk(("按 %s 选中第" % args.select) in out,
        "结束时报出了选模键与选中轮")
    chk(len(hist) == int(args.epochs), "history 长度 = epochs")
    gate = getattr(srv.model.head_unet, "edge_gate", None)
    if args.edge == "on":
        chk(gate is not None, "edge=on 时模型里确实有 edge_gate")
        if gate is not None:
            chk(gate.weight.grad is not None and float(gate.weight.grad.abs().sum()) > 0,
                "edge_gate 在真训练循环里拿到非零梯度（否则门控是死的，A/B 等于跑两遍 baseline）")
            with torch.no_grad():
                _g = torch.sigmoid(gate.bias).item()
            print("        └─ 末轮 gate bias 对应 g=%.4f（初始约 0.5）" % _g)
        chk(all("nan" not in r for r in rows), "edge=on 时日志无 nan")
    else:
        chk(gate is None, "edge=off 时模型里没有 edge_gate（键集与旧 ckpt 兼容）")

    print("\n结论：%s" % ("全部通过" if not fails else "有 %d 项不通过" % len(fails)))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
