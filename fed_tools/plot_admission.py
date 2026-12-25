# -*- coding: utf-8 -*-
"""准入动态图（论文图 7，现代期刊风格）：A（准入）vs OPEN（全收）的逐轮机制行为。

三个面板（标注统一英文）：
  (a) per-round accepted clients: A (admission) vs OPEN (accept-all);
  (b) admit-set score trajectories: A solid (climb/flat) vs OPEN dashed (drift collapse);
  (c) per-round payload gain of A vs fixed threshold tau.

数据源：runs_fed/<tag>/summary.json 的 federated.rounds（逐轮 records）。
样式约定：柔和配色（蓝=A、红=OPEN/阈值，五域柔和色环），去顶/右脊线，
浅色虚线网格，图例无框。面板短标题仅保留 (a)(b)(c) 定位信息。
用法：python fed_tools/plot_admission.py [--out-dir paper/figures]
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

C_A = "#5B7DB1"     # A（蓝，与架构图编码器一致）
C_OPEN = "#C44E52"  # OPEN / 阈值（红）
C_TXT = "#555555"

DOM_ORDER = ["columbia", "Coverage", "DSO", "NIST16", "IMD2020"]
DOM_LABEL = {"columbia": "Columbia", "Coverage": "Coverage", "DSO": "DSO",
             "NIST16": "NIST16", "IMD2020": "IMD2020"}
DOM_COLOR = {"columbia": "#5B7DB1", "Coverage": "#D0813C", "DSO": "#4E9A51",
             "NIST16": "#C44E52", "IMD2020": "#7B6BA8"}


def load_rounds(runs_dir, tag):
    with open(os.path.join(runs_dir, tag, "summary.json"), encoding="utf-8") as f:
        d = json.load(f)
    return d["federated"]["rounds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs_fed")
    ap.add_argument("--tag-a", default="u_c1q_sd")
    ap.add_argument("--tag-open", default="u_c1q_open")
    ap.add_argument("--out-dir", default="paper/figures")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    R_A = load_rounds(args.runs_dir, args.tag_a)
    R_O = load_rounds(args.runs_dir, args.tag_open)
    rounds = [r["round"] for r in R_A]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.4))
    ax = axes[0]
    acc_a = [r["n_accepted"] for r in R_A]
    acc_o = [r["n_accepted"] for r in R_O]
    ax.bar(rounds, acc_a, width=0.62, color=C_A,
           label="A (%d/50 total)" % sum(acc_a), zorder=3)
    ax.plot(rounds, acc_o, "o--", color=C_OPEN, lw=1.4, ms=4.5,
            label="OPEN (%d/50 total)" % sum(acc_o), zorder=4)
    ax.set_xlabel("Federation round")
    ax.set_ylabel("Accepted clients")
    ax.set_ylim(0, 6.8)
    ax.set_yticks(range(0, 6))
    ax.set_xticks(rounds)
    ax.set_title("(a) Accepted clients per round", fontsize=10)
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    ax.grid(axis="y", alpha=0.25, ls="--", lw=0.6, zorder=0)

    ax = axes[1]
    for dom in DOM_ORDER:
        c = DOM_COLOR[dom]
        ax.plot(rounds, [r["score_base"][dom] for r in R_A], "-o", color=c, lw=1.6,
                ms=3.2, label=DOM_LABEL[dom], zorder=4)
        ax.plot(rounds, [r["score_base"][dom] for r in R_O], "--", color=c, lw=1.0,
                alpha=0.7, zorder=3)
    ax.annotate("strong domains climb", xy=(6.4, 0.845), fontsize=8, color=C_A)
    ax.annotate("weak domains flat", xy=(9.35, 0.415), fontsize=8, color=C_TXT,
                ha="right")
    ax.annotate("drift collapse", xy=(5.0, 0.245), fontsize=8, color=C_OPEN)
    ax.set_xlabel("Federation round")
    ax.set_ylabel("Admit-set score (soft-dice)")
    ax.set_xticks(rounds)
    ax.set_title("(b) Admit-set score (solid: A, dashed: OPEN)", fontsize=10)
    ax.legend(fontsize=7, ncol=3, loc="upper left", frameon=False,
              handletextpad=0.3, columnspacing=0.7)
    ax.grid(alpha=0.25, ls="--", lw=0.6)

    ax = axes[2]
    tau = R_A[0]["tau_round"]
    rng = range(len(DOM_ORDER))
    for i, dom in enumerate(DOM_ORDER):
        for r in R_A:
            rec = [x for x in r["records"] if x["client"] == dom][0]
            g, ok = rec["gain"], rec["accepted"]
            ax.scatter(i, g, marker="o" if ok else "x",
                       s=32 if ok else 28,
                       color=DOM_COLOR[dom],
                       alpha=1.0 if ok else 0.85, zorder=4)
    ax.axhline(tau, color=C_OPEN, lw=1.2, ls="--", zorder=2)
    ax.text(1.5, tau + 0.0012, "$\\tau$ = %.4f" % tau, color=C_OPEN,
            fontsize=8, ha="center")
    ax.set_xticks(list(rng))
    ax.set_xticklabels([DOM_LABEL[d] for d in DOM_ORDER], fontsize=8, rotation=20)
    ax.set_ylabel("Payload gain (after $-$ before)")
    ax.set_title("(c) Per-round gain ($\\circ$ accepted, $\\times$ rejected)",
                 fontsize=10)
    ax.grid(axis="y", alpha=0.25, ls="--", lw=0.6)

    fig.suptitle("Admission dynamics", fontsize=11, y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = os.path.join(args.out_dir, "fig_admission." + ext)
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print("[out]", p)


if __name__ == "__main__":
    main()
