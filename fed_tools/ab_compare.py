"""两份 `diag_ckpt.py --out` 的 json 并排比，给"新管线 vs 老权重"一个判决。

为什么要单独一个脚本
--------------------
老权重（原 train.py 产物）和新管线（fed pipeline）之间**有三处不可通约**，
不先摆到桌面上，比较出来的数就是假的：

  ① 结构：老 ckpt 带 Hamburger，新配置 `model.use_ham: false`。
     两者键完全相同、都能 strict 加载，但前向差一次全局低秩重构 →
     同一批图能差出 1e-2 量级的 IoU。所以**先看两边的 use_ham 是否一致**，
     不一致时本脚本直接标红，不许下结论。
  ② 同域留出：老 ckpt 的训练集范围未知（原 train.py 大概率训了全量 920），
     我们那份 93 张 group 留出可能本来就在它的训练集里 → 它的 val 是乐观值。
     判别信号：val 的逐图中位 ≈ train 的逐图中位，但左尾有一撮彻底失败的图。
  ③ 跨集 CASIA2：两边都没见过 CASIA2 → **唯一完全公平的一行**。

用法
----
    python fed_tools/diag_ckpt.py --config <cfg> --ckpt <old.pth> --out a.json
    python fed_tools/diag_ckpt.py --config <cfg> --ckpt <new.pth> --out b.json
    python fed_tools/ab_compare.py --a a.json --b b.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROWS = [
    ("train", "iou50",   "训练集 IoU@0.5",  "max"),
    ("train", "iou_best", "训练集 IoU@best", "max"),
    ("train", "auc",     "训练集 AUC_pix",  "max"),
    ("val",   "iou50",   "留出集 IoU@0.5",  "max"),
    ("val",   "iou_best", "留出集 IoU@best", "max"),
    ("val",   "auc",     "留出集 AUC_pix",  "max"),
    ("val",   "n",       "留出集张数",       None),
]


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _get(rec, split, key):
    d = rec.get(split) or {}
    v = d.get(key)
    return None if v is None else float(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description="两份 diag json 并排比（老权重 vs 新管线）")
    ap.add_argument("--a", required=True, help="老的（参照）")
    ap.add_argument("--b", required=True, help="新的（本管线）")
    ap.add_argument("--la", default="老权重")
    ap.add_argument("--lb", default="新管线")
    ap.add_argument("--json", default=None, help="把差值和判决写成 json")
    ap.add_argument("--ax", default=None, help="A 在第三方集（如 CASIA2 留出）上的 diag json")
    ap.add_argument("--bx", default=None, help="B 在同一第三方集上的 diag json")
    args = ap.parse_args(argv)

    A, B = _load(args.a), _load(args.b)

    print("\n%s" % ("=" * 68))
    print("A = %s\n    %s" % (args.la, A.get("ckpt")))
    print("B = %s\n    %s" % (args.lb, B.get("ckpt")))
    print("config A img=%s use_ham=%s" % (A.get("img_size"), A.get("use_ham")))
    print("config B img=%s use_ham=%s" % (B.get("img_size"), B.get("use_ham")))
    print("=" * 68)

    same_struct = bool(A.get("use_ham")) == bool(B.get("use_ham"))
    same_img = A.get("img_size") == B.get("img_size")
    if not same_struct:
        print("\n[!!] 结构不同（use_ham %s vs %s）：IoU 差异里混了「一次低秩重构」这一项，"
              % (A.get("use_ham"), B.get("use_ham")))
        print("     不能把差值全算在管线头上。要严格 A/B，得让新跑也用 use_ham=true 重训。")
    if not same_img:
        print("\n[!!] 输入尺度不同（img %s vs %s）：所有像素指标不可比。"
              % (A.get("img_size"), B.get("img_size")))

    print("\n%-18s %10s %10s %10s" % ("指标", "A", "B", "Δ(B-A)"))
    print("-" * 52)
    diffs = {}
    for split, key, name, _ in ROWS:
        va, vb = _get(A, split, key), _get(B, split, key)
        if va is None or vb is None:
            continue
        d = vb - va
        diffs["%s_%s" % (split, key)] = d
        flag = ""
        if key in ("iou50", "iou_best", "auc") and abs(d) >= 0.02:
            flag = "  ↑" if d > 0 else "  ↓"
        print("%-18s %10.4f %10.4f %+10.4f%s" % (name, va, vb, d, flag))

    # 逐图中位：判"老 ckpt 的留出集是不是泄漏了"
    ma = (A.get("val") or {}).get("median_iou")
    mb = (B.get("val") or {}).get("median_iou")
    ta = (A.get("train") or {}).get("median_iou")
    if ma is not None and ta is not None:
        print("\n[泄漏自查] A 的留出逐图中位 %.3f vs 训练逐图中位 %.3f（差 %+.3f）"
              % (ma, ta, ma - ta))
        if ma - ta > -0.05:
            print("   → 两者几乎持平，A 的留出集**大概率在它的训练集里**，那一行是乐观值，")
            print("     不能当 held-out 用；比较时以训练行和跨集行为准。")

    print("\n" + "-" * 52)
    print("读法（判决顺序，先看结构再看数）")
    print("  1) 结构/尺度不一致 → 只看「变化方向」，不引用具体差值。")
    print("  2) 训练集行：Δ ≥ -0.02 即「拟合能力没退」；这是唯一两边同口径的拟合指标。")
    print("  3) 留出行：A 若泄漏，只作参考，不能据此说 B 变差。")
    print("  4) 跨集行（CASIA2 留出）：唯一两边都未见过的数据，Δ > +0.03 才算「学到了可迁移特征」。")
    print("=" * 68)

    # 第三方集（两边都未见过）：跨集行的判决阈值是 +0.03，另一张表单独列
    if args.ax and args.bx:
        AX, BX = _load(args.ax), _load(args.bx)
        print("\n[第三方集] A=%s" % AX.get("ckpt"))
        print("           B=%s" % BX.get("ckpt"))
        print("\n%-18s %10s %10s %10s" % ("指标", "A", "B", "Δ(B-A)"))
        print("-" * 52)
        for _, key, name, _ in [r for r in ROWS if r[0] == "val" and r[1] != "n"]:
            va, vb = _get(AX, "val", key), _get(BX, "val", key)
            if va is None or vb is None:
                continue
            d = vb - va
            print("%-18s %10.4f %10.4f %+10.4f%s"
                  % ("跨集 " + name.replace("留出集 ", ""), va, vb, d,
                     ("  ↑" if d > 0 else "  ↓") if abs(d) >= 0.02 else ""))
            diffs["x_" + key] = d
        xd = [diffs["x_" + k] for k in ("iou50", "iou_best", "auc") if ("x_" + k) in diffs]
        if xd and max(abs(v) for v in xd) < 0.03:
            print("  → 唯一「两边都没训过」的数据，Δ 全在 ±0.03 内 = 管线没带来迁移收益。")
        elif xd:
            print("  → 唯一「两边都没训过」的数据，最大 |Δ| = %.4f，超过 ±0.03 的噪声带。"
                  % max(abs(v) for v in xd))
            print("     注意这是第三方集上的迁移收益，不要与同域数字混在一起讲。")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"a": A.get("ckpt"), "b": B.get("ckpt"),
                       "same_struct": same_struct, "same_img": same_img,
                       "diffs": diffs}, f, ensure_ascii=False, indent=2)
        print("[json] %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
