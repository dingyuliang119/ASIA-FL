# -*- coding: utf-8 -*-
"""通信量-性能权衡曲线（论文图 4，现代期刊风格）：总上行通信量（log 轴）× eval 五域 IoU@0.5。

数据点全部从 runs_fed/<tag>/summary.json 实测读取（标注统一英文）：
  ZERO (0 uplink) / OPEN / base / A±sd / A+D (243.5 MB) / A20 (487 MB) /
  FedAvg (5.77 GB)；Central 画成水平虚线（集中式无上行概念，仅作参照上界）。
样式约定：无图内标题（图注由正文提供），柔和配色（蓝=Ours、红=OPEN、橙=A+D、
灰=FedAvg/base、绿=集中式参照线），去顶/右脊线，浅色虚线网格。
用法：python fed_tools/plot_comm_tradeoff.py [--out-dir paper/figures]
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

C_OURS = "#5B7DB1"
C_OPEN = "#C44E52"
C_ADD = "#D0813C"
C_FED = "#666666"
C_BASE = "#9A9A9A"
C_CEN = "#4E9A51"
C_ZERO = "#8C8C8C"

ARMS = [
    # (tag, label, color, marker)
    ("u_c1q_open", "OPEN", C_OPEN, "v"),
    ("u_c1q_in1k", "base", C_BASE, "^"),
    ("u_c1q_fedavg", "FedAvg", C_FED, "s"),
    ("u_c1q_sdD", "A+D", C_ADD, "P"),
]
A_TAGS = ["u_c1q_sd", "u_c1q_sd_s41", "u_c1q_sd_s43"]


def load(runs_dir, tag):
    # central 臂产物为 central.json（集中式训练不走 fed summary）
    name = "central.json" if "central" in tag else "summary.json"
    with open(os.path.join(runs_dir, tag, name), encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs_fed")
    ap.add_argument("--out-dir", default="paper/figures")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))

    # Central 参照线
    cen = load(args.runs_dir, "u_c1q_central")
    cen_iou = cen["eval_avg"]["iou_fg"]
    ax.axhline(cen_iou, color=C_CEN, lw=1.2, ls="--", zorder=2)
    ax.text(120, cen_iou + 0.004, "Centralized upper bound %.4f" % cen_iou,
            color=C_CEN, fontsize=8.5)

    # ZERO：0 上行，放在轴左端示意
    z = load(args.runs_dir, "u_c1q_zero")
    z_iou = z["eval_avg"]["iou_fg"]
    ax.scatter([70], [z_iou], marker="o", s=64, facecolors="none",
               edgecolors=C_ZERO, linewidths=1.6, zorder=5)
    ax.annotate("ZERO (no uplink) %.4f" % z_iou, xy=(70, z_iou),
                xytext=(85, 0.2395), fontsize=8, color=C_ZERO,
                arrowprops=dict(arrowstyle="-", color=C_ZERO, lw=0.7))

    # 同通信量臂族
    for tag, label, color, mk in ARMS:
        d = load(args.runs_dir, tag)
        mb = d["federated"]["comm"]["upload_bytes_total"] / 1e6
        iou = d["eval_avg"]["iou_fg"]
        ax.scatter([mb], [iou], marker=mk, s=62, color=color, zorder=5,
                   edgecolors="white", linewidths=0.8)
        xytext = {"u_c1q_open": (600, 0.2465), "u_c1q_in1k": (280, 0.2924),
                  "u_c1q_fedavg": (4600, 0.3300), "u_c1q_sdD": (275, 0.3260)}[tag]
        arrow = {"u_c1q_open": True, "u_c1q_fedavg": True}.get(tag, False)
        kw = dict(arrowprops=dict(arrowstyle="-", color=color, lw=0.7)) if arrow else {}
        ax.annotate("%s %.4f" % (label, iou), xy=(mb, iou), xytext=xytext,
                    fontsize=8.5, color=color, **kw)

    # A：三种子均值 ± sd，与 A20 连成"更多轮次"趋势线
    pts = [load(args.runs_dir, t) for t in A_TAGS]
    ious = [p["eval_avg"]["iou_fg"] for p in pts]
    mb_a = pts[0]["federated"]["comm"]["upload_bytes_total"] / 1e6
    mean, sd = sum(ious) / 3, (sum((v - sum(ious) / 3) ** 2 for v in ious) / 2) ** 0.5
    d20 = load(args.runs_dir, "u_c1q_sd20")
    mb_20 = d20["federated"]["comm"]["upload_bytes_total"] / 1e6
    iou_20 = d20["eval_avg"]["iou_fg"]
    ax.plot([mb_a, mb_20], [mean, iou_20], "-", color=C_OURS, lw=1.0, alpha=0.55,
            zorder=3)
    ax.errorbar([mb_a], [mean], yerr=[sd], marker="o", markersize=9, color=C_OURS,
                markeredgecolor="white", markeredgewidth=0.8, capsize=3.5,
                elinewidth=1.0, zorder=6)
    ax.scatter([mb_20], [iou_20], marker="D", s=62, color=C_OURS, zorder=6,
               edgecolors="white", linewidths=0.8)
    ax.annotate("ASIA-FL (ours) %.4f$\\pm$%.4f" % (mean, sd), xy=(mb_a, mean),
                xytext=(72, 0.3455), fontsize=9, color=C_OURS,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=C_OURS, lw=0.7))
    ax.annotate("A20 (2$\\times$ rounds) %.4f" % iou_20, xy=(mb_20, iou_20),
                xytext=(mb_20 * 1.15, iou_20 + 0.006), fontsize=8.5, color=C_OURS)

    ax.set_xscale("log")
    ax.set_xlim(55, 16000)
    ax.set_ylim(0.23, 0.43)
    ax.set_xlabel("Total uplink (MB, 10 rounds $\\times$ 5 clients, log scale)")
    ax.set_ylabel("IoU@0.5 over five domains (eval)")
    ax.set_title("Communication-performance tradeoff", fontsize=11, pad=8)
    ax.grid(alpha=0.25, which="major", ls="--", lw=0.6)
    ax.set_xticks([100, 243.5, 487, 1000, 5769.7],
                  ["100", "243.5", "487", "1000", "5770"])
    ax.minorticks_off()

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = os.path.join(args.out_dir, "fig_comm_tradeoff." + ext)
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print("[out]", p)


if __name__ == "__main__":
    main()
