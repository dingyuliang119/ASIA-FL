"""评估口径复现：fed.metrics 在某个域上跑一遍，并给出两种判决点。

为什么需要它
------------
原 `test_Convnext_HR.py` 写的是 `binary_mask1[pred_mask > 0.5] = 1`，而 `pred_mask`
是 **logits**（网络末尾没有 sigmoid）——所以它的"0.5"等价于概率 0.62。
`fed.metrics.evaluate` 默认是 `sigmoid(out) > 0.5`。同一权重同一 0.5，两种切法在
饱和输出上能差 0.008 IoU，在半饱和输出上能差好几倍面积。汇报时必须声明用哪个。

用法
----
    # 全量 564 张，两种判决点都给（CPU 约 13 分钟）
    python fed_tools/parity_eval.py --root G:/project/dataset/testdata/NIST16 \
        --kind nist16 --mode both

    # 只抽 64 张快速看
    python fed_tools/parity_eval.py --root ... --kind nist16 --limit 64
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fed import data as Da, metrics as M, origapi  # noqa: E402

COLS = ("iou_fg", "precision", "recall", "pred_frac", "gt_frac", "acc", "kappa")


def _row(tag, r):
    return "  %-18s " % tag + "  ".join(
        ("%.4f" % r[k]) if k != "pred_frac" and k != "gt_frac" else ("%.2f%%" % (100 * r[k]))
        for k in COLS)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="评估口径复现（logit vs sigmoid）")
    ap.add_argument("--root", required=True)
    ap.add_argument("--kind", default="nist16")
    ap.add_argument("--ckpt", default="checkpoint/Convnext_checkpoint/Convnext.pth")
    ap.add_argument("--mode", default="both", choices=["both", "logit", "prob"])
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 张（0=全量）")
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args(argv)

    pairs, st = Da.scan_domain(args.root, "", args.kind)
    print("[扫] %d 张，缺掩膜 %d" % (len(pairs), int(st.get("n_missing_mask", 0))))
    if args.limit:
        idx = np.linspace(0, len(pairs) - 1, min(args.limit, len(pairs))).round().astype(int)
        pairs = [pairs[i] for i in sorted(set(idx.tolist()))]

    ds = Da.DomainDataset(pairs, crop_size=(256, 256), aug=False,
                          flip=bool(Da.KINDS[args.kind]["flip"]))
    model = origapi.build_model()
    origapi.load_checkpoint(model, args.ckpt, map_location="cpu")

    print("\n  判决点              " + "  ".join("%-8s" % c for c in COLS))
    if args.mode in ("both", "logit"):
        r = M.evaluate(model, ds, device="cpu", batch_size=args.batch, logit_threshold=True)
        print(_row("logit>0.5(原脚本)", r))
    if args.mode in ("both", "prob"):
        r = M.evaluate(model, ds, device="cpu", batch_size=args.batch)
        print(_row("sigmoid>0.5(fed)", r))
    print("\n提示：原 test_Convnext_HR.py 用的是第一行；对比论文数字时先确认对方是哪一行。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
