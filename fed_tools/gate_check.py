"""阶段 1 门禁：这一次 CASIA1 跑完，到底算不算"基本可训练"。

只看一个数：`tr_iou_fg` 的**峰值**（训练集探针，关增强，eval 模式，阈值 0.5）。
它就是"给定这批图，模型能不能拟合上去"的直接测量，不掺泛化、不掺跨域。

为什么读 history 而不是读 `pretrain.pth` 上的数
----------------------------------------------
`select_by: iou_fg_t` 存的是"留出集最好那一轮"，跟 `tr_iou_fg` 的峰值**不在同一轮**。
拿 `pretrain.pth` 去量拟合，会低估（实测可差 0.05~0.10）。所以峰值必须从
`pretrain.history[*].tr_iou_fg` 里取。

判定（分数三段，先看分再看斜率）
--------------------------------
    ≥ 0.85   PASS    管道/数据/标签/反传这条链是通的 → 阶段 2 才有意义
    0.75~0.85 边缘   能学但没吃满：看末段斜率，> +0.0005/ep 就加 epoch 再来
    < 0.75   FAIL    不是"训练不够"，是链路上有问题，加 epoch 只会更慢地失败

同口径参照
----------
原 `train.py` 在 v1 上的权重，同一批 150 张探针（gt_frac 10.04%）量到
`tr_iou_fg` = **0.9070**。这不是"必须超过 0.85 以上多少"的目标，而是说明
**这批数据本身能到 0.9**：跑不到 0.85 时，责任在管线，不在数据。

用法
----
    python fed_tools/gate_check.py runs_fed/casia1_v1_256/summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

PASS_TR = 0.85
EDGE_TR = 0.75
OLD_REF_TR = 0.9070      # 原 train.py 权重在同一批 150 张探针上的实测值
EXPECT_GT_FRAC = 0.1004  # 同一批探针的 gt 白区占比，用来核"是不是同一批图"


def _hist(doc):
    p = doc.get("pretrain") or doc
    h = p.get("history")
    if not h:
        raise SystemExit("summary.json 里没有 pretrain.history")
    return p, h


def _slope(h, key, span=40):
    """末 span 轮的线性斜率（每 epoch），用来判"还在不在涨"。"""
    seg = [e for e in h if e.get(key) is not None][-span:]
    if len(seg) < 5:
        return None
    xs = [float(e.get("epoch", i)) for i, e in enumerate(seg)]
    ys = [float(e[key]) for e in seg]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    return None if den == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def main(argv=None):
    ap = argparse.ArgumentParser(description="阶段 1 可训练性门禁（只看 tr_iou_fg 峰值）")
    ap.add_argument("summary", help="summary.json 路径")
    ap.add_argument("--pass-tr", type=float, default=PASS_TR)
    ap.add_argument("--edge-tr", type=float, default=EDGE_TR)
    ap.add_argument("--json", default=None, help="把判定写成 json")
    args = ap.parse_args(argv)

    with open(args.summary, encoding="utf-8") as f:
        doc = json.load(f)
    p, h = _hist(doc)
    rec = p.get("recipe") or {}
    src = p.get("sources") or []

    cur = [e for e in h if e.get("tr_iou_fg") is not None]
    if not cur:
        raise SystemExit("history 里没有 tr_iou_fg（train_probe 是 0？）")
    best = max(cur, key=lambda e: e["tr_iou_fg"])
    best_ep, best_tr = int(best.get("epoch", -1)), float(best["tr_iou_fg"])

    val = [e for e in h if e.get("iou_fg_t") is not None]
    bv = max(val, key=lambda e: e["iou_fg_t"]) if val else None
    sl = _slope(cur, "tr_iou_fg")
    gt_frac = cur[0].get("tr_gt_frac")

    print("\n===== 阶段 1 可训练性门禁 =====")
    print("run        : %s" % args.summary)
    print("数据源     : %s" % ([(s.get("root"), s.get("kind")) for s in src] or "?"))
    print("轮数       : 记录 %d 轮 / 配置 %s" % (len(h), p.get("epochs", "?")))
    print("结构       : use_ham=%s  n_params=%s"
          % (rec.get("use_ham", "未记录(旧版)"), p.get("n_params", "?")))
    print("探针       : %s 张，gt_frac %s" % (rec.get("train_probe", "?"),
                                              "%.4f" % gt_frac if gt_frac else "?"))
    print("-" * 46)
    print("tr_iou_fg 峰值   %.4f  @ep%d   ← 判定用这个" % (best_tr, best_ep))
    print("tr_iou_fg 末值   %.4f  @ep%d"
          % (float(cur[-1]["tr_iou_fg"]), int(cur[-1].get("epoch", -1))))
    if sl is not None:
        print("末 40 轮斜率    %+.5f / epoch（> +0.0005 说明还没收敛）" % sl)
    if bv is not None:
        print("iou_fg_t  峰值   %.4f  @ep%d   ← 只报告，不参与本门禁"
              % (float(bv["iou_fg_t"]), int(bv.get("epoch", -1))))
    if rec.get("select_by"):
        print("select_by       %s（存下来的 pretrain.pth 是这一轮，不是峰值那轮）"
              % rec.get("select_by"))

    # 关键：`select_by` 若是留出指标，存下来的权重可能来自"拟合还很差"的那一轮。
    # 本机 CASIA1 实测就是这样：iou_fg_t 峰在 ep59（0.159），那轮 tr_iou_fg 只有 0.222。
    sel_ep = sel_tr = None
    sb = rec.get("select_by")
    if sb and h and sb in h[0]:
        cand = [e for e in h if e.get(sb) is not None]
        if cand:
            sel = max(cand, key=lambda e: e[sb])
            sel_ep, sel_tr = int(sel.get("epoch", -1)), sel.get("tr_iou_fg")
            print("存下来的权重    ep%d（按 %s=%.4f 选），该轮 tr_iou_fg=%s"
                  % (sel_ep, sb, float(sel[sb]),
                     "%.4f" % sel_tr if sel_tr is not None else "?"))

    # 里程碑：跑道还在跑时用它决定"要不要早停"，不必等到 400 轮
    by_ep = {int(e.get("epoch", -1)): float(e["tr_iou_fg"]) for e in cur}
    ms, seen = [], set()
    for m in (50, 100, 150, 200, 250, 300, 350, 400):
        cand = [k for k in by_ep if k <= m]
        if cand:
            k = max(cand)
            if k in seen:
                continue
            seen.add(k)
            ms.append("ep%d:%.3f" % (k, by_ep[k]))
    if ms:
        print("里程碑          " + "  ".join(ms))

    notes = []
    # 早停线：定在 ep100 < 0.25。别用 0.50 —— 校准两例：
    #   v7(CASIA2) ep100=0.206 → 最终 0.706（该停）；本机 CASIA1 ep100=0.348 → 最终 0.861（不该停）。
    # 0.50 会把"前期慢、后期陡"的曲线误杀，本工具第一版就是这么误报的。
    if any(k <= 100 for k in by_ep):
        v100 = by_ep[max(k for k in by_ep if k <= 100)]
        if v100 < 0.25:
            notes.append("!! 前 100 轮只有 %.3f —— 这条曲线到 %.2f 的希望很小，可考虑早停换配方"
                         % (v100, args.pass_tr))
    if gt_frac is not None and abs(gt_frac - EXPECT_GT_FRAC) > 0.005:
        notes.append("!! 探针 gt_frac %.4f ≠ 参照 %.4f —— 不是同一批图，别和老数直接比"
                     % (gt_frac, EXPECT_GT_FRAC))
    if rec.get("lr_note") == "flat" or (
            h and h[0].get("lr") and h[-1].get("lr") and abs(h[-1]["lr"] - h[0]["lr"]) < 1e-12):
        notes.append("!! lr 全程没衰减 —— 已知的历史偏差，会让拟合停在半路")
    if sel_tr is not None and float(sel_tr) < args.edge_tr:
        notes.append("!! 存下来的 pretrain.pth 来自 ep%d，那一轮 tr_iou_fg 只有 %.4f "
                     "（峰值在 ep%d = %.4f）→ 这份权重不能用来做下游/FL 注入，"
                     "重跑时把 select_by 改成 tr_iou_fg" % (sel_ep, float(sel_tr), best_ep, best_tr))
    # lr 退火有没有走完：step 数用完 = 最后一档 lr 出现过
    if rec.get("lr_strategy") and rec.get("lr_decay_step") and h:
        n_lv = len(rec["lr_strategy"])
        need = int(rec["lr_decay_step"]) * (n_lv - 1)
        if len(h) < need:
            notes.append("!! lr 只走到第 %d/%d 档：lr_decay_step=%d，共 %d 档，"
                         "最后一档从 ep%d 才开始；本次只跑了 %d 轮"
                         "（退火被截断，末段缺低 lr 精修）"
                         % (min(n_lv, len(h) // int(rec["lr_decay_step"]) + 1), n_lv,
                            int(rec["lr_decay_step"]), n_lv, need, len(h)))

    print("-" * 46)
    if best_tr >= args.pass_tr:
        verdict = "PASS"
        print("判定：**PASS**（%.4f ≥ %.2f）→ 链路是通的，可以进阶段 2" % (best_tr, args.pass_tr))
        print("      参照：原 train.py 同探针 %.4f，差距 %+.4f。"
              % (OLD_REF_TR, best_tr - OLD_REF_TR))
    elif best_tr >= args.edge_tr:
        verdict = "EDGE"
        print("判定：**边缘**（%.4f 落在 %.2f~%.2f）→ 能学但没吃满"
              % (best_tr, args.edge_tr, args.pass_tr))
        if sl is not None and sl > 0.0005:
            print("      末段还在涨（%+.5f/ep），加 epoch 有用：先按 peak 到 0.85 估还需 ≈%d 轮"
                  % (sl, int((args.pass_tr - best_tr) / sl)))
        else:
            print("      末段已平（%s），加 epoch 无效，缺口在别处（面积偏置 / lr / 增强）"
                  % ("%+.5f/ep" % sl if sl is not None else "未知"))
    else:
        verdict = "FAIL"
        print("判定：**FAIL**（%.4f < %.2f）→ 这个水平上，单纯加 epoch 的性价比很低"
              % (best_tr, args.edge_tr))
        if sl is not None and sl > 0.0005:
            print("      末段仍在涨（%+.5f/ep），外推到 %.2f 约需 %d 轮；但外推通常偏乐观，"
                  % (sl, args.pass_tr, int((args.pass_tr - best_tr) / sl)))
            print("      且这条斜率本身就是在说明「缺的是步数还是别的东西」还没分清。")
        print("      依次查：① lr 是否真衰减 ② 掩膜与图是否对齐 ③ 每 epoch 步数是否被截断"
              " ④ 探针 gt_frac 是否正常 ⑤ 覆盖比 rec/prec 是否远大于 1（面积偏置，不是没学会）")
    if notes:
        print("\n注意：")
        for n in notes:
            print("  " + n)

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"summary": os.path.abspath(args.summary), "verdict": verdict,
                       "tr_iou_fg_peak": best_tr, "tr_peak_ep": best_ep,
                       "slope40": sl, "iou_fg_t_peak": float(bv["iou_fg_t"]) if bv else None,
                       "gt_frac_probe": gt_frac, "pass_tr": args.pass_tr,
                       "notes": notes}, f, ensure_ascii=False, indent=2)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
