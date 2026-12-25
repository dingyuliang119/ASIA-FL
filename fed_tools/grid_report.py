"""并排看"输出网格"实验的判据 —— 拟合、拟合超报、同域留出，一行一个 run。

为什么需要它
------------
`network/ours_ding.py` 在 2026-12-14 之前把输出头网格**写死 48×48**（img 512 也只出
48×48 再放大 10.7 倍），于是"提分辨率"的实验从来没测到分辨率。改成
`model.grid_ratio × 输入` 之后，判读要同时看三个量，缺一个就会误判：

  ① `tr_iou_fg`  —— 拟合。网格变细若真是瓶颈，这一列应该明显抬起来。
  ② `拟合cover`  —— `tr_pred_frac / tr_gt_frac`，预测面积 / 真值面积。
                    写死 48 时是 1.42(256) / 1.39(512)：分辨率改了、超报一点没变，
                    这正是"超报与分辨率无关"的指纹。网格变细后它该往 1 走。
  ③ `iou_fg_t`   —— group 留出集（同域泛化）。拟合涨而留出不动 = 只是记更细，
                    不是学更好。

三个量都从 `summary.json` 的 `pretrain.history` 里取（每个 epoch 都在），
不做任何新评估 —— 所以这个脚本**秒出**，可以在训练一半时就看趋势。

用法
----
    python fed_tools/grid_report.py runs_fed/casia1_v1_fit runs_fed/casia1_v1_grid64
    # 也接受直接给 summary.json 路径；给任意份数
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_table import load_summary                      # noqa: E402  同一份读取口径


def _grid_of(path: str):
    """从 summary 的 recipe 里读 grid_ratio；老 run 没这个字段 → 返回 None（= 写死 48）。"""
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    rec = (d.get("pretrain") or {}).get("recipe") or {}
    v = rec.get("grid_ratio")
    return (float(v) if isinstance(v, (int, float)) else None), d


def _cover_at_best(d: dict):
    """拟合超报：选模那一轮的 tr_pred_frac / tr_gt_frac。

    用"选模那一轮"而不是"最后一轮"：和表里 ep* / tr_iou_fg 同一行，才能横向比。
    """
    hist = (d.get("pretrain") or {}).get("history") or []
    best = None
    for e in hist:
        if e.get("key") is None:
            continue
        if best is None or tuple(e["key"]) > tuple(best["key"]):
            best = e
    if not best:
        return None, None
    gt, pr = best.get("tr_gt_frac"), best.get("tr_pred_frac")
    cover = (float(pr) / float(gt)) if (gt and pr is not None and float(gt) > 0) else None
    return cover, pr


def _curve(d: dict, key: str, pick=max):
    """峰值（或末值）及其 epoch，用来在没有 summary 台账时也能看一眼趋势。"""
    hist = (d.get("pretrain") or {}).get("history") or []
    vals = [(e.get("epoch"), e.get(key)) for e in hist if isinstance(e.get(key), (int, float))]
    if not vals:
        return None, None
    ep, v = pick(vals, key=lambda t: t[1])
    return ep, v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="输出网格实验的并排判据")
    ap.add_argument("runs", nargs="+", help="run 目录或 summary.json")
    ap.add_argument("--img-size", type=int, default=256, help="算网格用（默认 256）")
    args = ap.parse_args(argv)

    rows = []
    for p in args.runs:
        sp = os.path.join(p, "summary.json") if os.path.isdir(p) else p
        if not os.path.isfile(sp):
            print("[跳过] %s：没有 summary.json" % p, flush=True)
            continue
        gr, d = _grid_of(sp)
        s = load_summary(sp)
        cover, _ = _cover_at_best(d)
        grid = round(args.img_size * gr) if gr else 48
        rows.append({
            "tag": os.path.basename(os.path.dirname(os.path.abspath(sp))),
            "grid": grid,
            "gr": gr,
            "ep": s["epochs_best"],
            "tr": s["tr_iou_fg"],
            "cover": cover,
            "iou_t": s["iou_fg_t"],
            "f1_t": s["f1_fg_t"],
            "ep_best_t": _curve(d, "iou_fg_t")[0],
            "iou_t_peak": _curve(d, "iou_fg_t")[1],
        })

    if not rows:
        print("没有任何可读的 run。")
        return 1

    def f(v, nd=3):
        return "—" if v is None else ("%.*f" % (nd, v))

    head = ("run", "网格", "grid_ratio", "ep*", "tr_iou_fg", "拟合cover", "iou_fg_t", "F1_t", "留出峰值ep")
    w = (26, 6, 11, 6, 10, 9, 10, 7, 10)
    print(" | ".join(h.ljust(x) for h, x in zip(head, w)))
    print("-+-".join("-" * x for x in w))
    for r in rows:
        cells = (r["tag"], str(r["grid"]), ("%.4f" % r["gr"]) if r["gr"] else "—(旧48)",
                 str(r["ep"] or "—"), f(r["tr"]), f(r["cover"], 2), f(r["iou_t"]),
                 f(r["f1_t"]), str(r["ep_best_t"] or "—"))
        print(" | ".join(str(c).ljust(x) for c, x in zip(cells, w)))

    if len(rows) >= 2:
        a, b = rows[0], rows[-1]
        print("\n差值（%s → %s）" % (a["tag"], b["tag"]))
        for k, name, nd in (("tr", "tr_iou_fg", 3), ("cover", "拟合cover", 2),
                            ("iou_t", "iou_fg_t", 3), ("f1_t", "F1_t", 3)):
            x, y = a.get(k), b.get(k)
            if x is None or y is None:
                print("  %-10s  —" % name)
            else:
                print("  %-10s  %+.*f   (%.*f → %.*f)" % (name, nd, y - x, nd, x, nd, y))
        print("\n判读（三条要一起看）：")
        print("  · tr_iou_fg 涨 ≥0.05 而 cover 往 1 掉 → 48 网格确实压住了拟合，方向对；")
        print("  · tr_iou_fg 涨、iou_fg_t 不涨        → 只是记更细，泛化没动，别急着上 512；")
        print("  · tr_iou_fg 不动、cover 也不动        → 网格不是瓶颈，回去动 loss（区域项）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
