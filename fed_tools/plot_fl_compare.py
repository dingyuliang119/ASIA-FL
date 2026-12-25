# -*- coding: utf-8 -*-
"""4.2 节：六方法对比的两张图（全部读 runs_fed/_diag/fl_compare_table.json，不写死数值）。

  fig_fl_convergence.png  逐轮收敛：五种对比方法 10 轮 IoU@0.5 曲线 + ASIA-FL 第10轮终值单点
                          （ASIA-FL 臂训练早于 curve 功能，仅有终值，图注中注明）
  fig_fl_comm_tradeoff.png 通信-性能工作点：上行总量（log 轴） vs 五域 IoU@0.5，六方法

样式沿用 fig_comm_tradeoff.py：无图内标题（图注由正文提供）、无顶/右脊线、浅色虚线网格。
用法：python fed_tools/plot_fl_compare.py [--out-dir paper/figures]
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

METRICS = os.path.join("runs_fed", "_diag", "fl_compare_table.json")

# 方法 -> (颜色, marker, 线型)
STYLE = {
    "FedAvg":   ("#666666", "s", "-"),
    "FedProx":  ("#C44E52", "^", "-"),
    "SCAFFOLD": ("#D0813C", "v", "-"),
    "FedDyn":   ("#4E9A51", "P", "-"),
    "FedMask":  ("#8E6CB0", "X", "-"),
    "ASIA-FL":  ("#5B7DB1", "*", "-"),
}
ORDER = ["FedAvg", "FedProx", "FedMask", "SCAFFOLD", "FedDyn"]


def load():
    with open(METRICS, encoding="utf-8") as f:
        return json.load(f)


def fig_convergence(data, out_dir):
    curves = data["curves"]
    aria = next(a for a in data["arms"] if a["name"] == "ASIA-FL")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for nm in ORDER:
        pts = curves[nm]
        xs = [p["round"] for p in pts]
        ys = [p["iou_mean"] for p in pts]
        color, mk, ls = STYLE[nm]
        ax.plot(xs, ys, ls, color=color, lw=1.5, marker=mk, markersize=5.2,
                markeredgecolor="white", markeredgewidth=0.6,
                label="%s  %.4f" % (nm, ys[-1]), zorder=4)

    # ASIA-FL：仅第 10 轮终值
    a_iou = aria["iou05_eval"]
    color, mk, _ = STYLE["ASIA-FL"]
    ax.axhline(a_iou, color=color, lw=1.0, ls="--", alpha=0.55, zorder=2)
    ax.scatter([10], [a_iou], marker=mk, s=150, color=color, zorder=6,
               edgecolors="white", linewidths=0.8)
    ax.annotate("ASIA-FL (round 10)  %.4f" % a_iou, xy=(10, a_iou),
                xytext=(-150, 16), textcoords="offset points", fontsize=8.5,
                color=color, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=color, lw=0.7))

    ax.set_xlim(0.7, 10.9)
    ax.set_ylim(0.242, 0.345)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Round")
    ax.set_ylabel("IoU@0.5 over five domains (eval)")
    ax.grid(alpha=0.25, ls="--", lw=0.6)
    ax.legend(loc="lower left", fontsize=7.8, ncol=1, frameon=True,
              facecolor="white", edgecolor="none", framealpha=0.9, handlelength=1.8)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig_fl_convergence.png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[out]", p)


def fig_tradeoff(data, out_dir):
    arms = data["arms"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))

    # 同行上行的三点（FedAvg/FedProx/FedDyn）轻微横向错开，避免标注重叠（仅视觉）
    xoff = {"FedAvg": 1.00, "FedProx": 1.00, "FedDyn": 1.00}
    yoff = {"FedAvg": {"FedAvg": (10, 10), "FedProx": (-10, 12),
                       "FedDyn": (-52, -6)},
            "FedProx": {}, "FedDyn": {}} if False else None

    ann = {
        "ASIA-FL":  ((232.2, 0.3253), (255, 0.3330), True),
        "FedMask":  ((1272.4, 0.2858), (1360, 0.2768), False),
        "FedAvg":   ((5502.4, 0.3148), (4300, 0.3320), True),
        "FedProx":  ((5502.4, 0.3119), (6600, 0.3010), True),
        "FedDyn":   ((5502.4, 0.2631), (4900, 0.2505), True),
        "SCAFFOLD": ((11004.9, 0.2825), (12200, 0.2905), False),
    }
    for a in arms:
        nm = a["name"]
        mb = a["uplink_bytes_total"] / 1e6
        iou = a["iou05_eval"]
        color, mk, _ = STYLE[nm]
        size = 150 if nm == "ASIA-FL" else 62
        ax.scatter([mb], [iou], marker=mk, s=size, color=color, zorder=6,
                   edgecolors="white", linewidths=0.8)
        (_, xytext, arrow) = ann[nm]
        kw = dict(arrowprops=dict(arrowstyle="-", color=color, lw=0.7)) if arrow else {}
        weight = "bold" if nm == "ASIA-FL" else "normal"
        ax.annotate("%s %.4f" % (nm, iou), xy=(mb, iou), xytext=xytext,
                    fontsize=8.5, color=color, fontweight=weight, **kw)

    ax.set_xscale("log")
    ax.set_xlim(150, 42000)
    ax.set_ylim(0.245, 0.345)
    ax.set_xticks([232.2, 1272.4, 5502.4, 11004.9],
                  ["232", "1272", "5502", "11005"])
    ax.minorticks_off()
    ax.set_xlabel("Total uplink (MB, 10 rounds $\\times$ 5 clients, log scale)")
    ax.set_ylabel("IoU@0.5 over five domains (eval)")
    ax.grid(alpha=0.25, which="major", ls="--", lw=0.6)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig_fl_comm_tradeoff.png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[out]", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join("paper", "figures"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    data = load()
    fig_convergence(data, args.out_dir)
    fig_tradeoff(data, args.out_dir)


if __name__ == "__main__":
    main()
