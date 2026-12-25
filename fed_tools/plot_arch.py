# -*- coding: utf-8 -*-
"""论文架构图三张（全英文标注，matplotlib 矢量绘制，现代期刊扁平风格）：

  fig_model_arch   整体模型（半幅/单栏）：ConvNeXt-T 编码器 + UNetDecoderHead
  fig_module_arch  新增模块（半幅/单栏）：UNetDecoderHead 细节（含 edge gate）
  fig_sync_arch    核心架构（通栏大图，重点）：联邦准入式稀疏增量聚合

绘图约定：图内仅保留简洁英文短标题；信息最小集——结构必需的名称、通道数
与关键超参；扁平淡填充 + 细边框，蓝=编码器、橙=新增解码头、灰=输入/输出/
中性、红虚线=ΔW 上行面、绿=服务端融合回路。结构事实取自 network/ours_ding.py
（ConvNeXt-T dims 96/192/384/768、stride 4/8/16/32、dec_dim=128、refine=x2、
head=unet 时总参数 28.85M 其中解码头 0.701M）与 fed_train.py/fed/admit.py
（ΔW 仅 stage1/2、ρ=0.2 通道、fp16 4.64MB/轮、τ=1.25×噪声底、α=0.5 sum 融合、
逐位回滚残差 0）。按论文口径不画也不提旧解码头。

用法：python fed_tools/plot_arch.py [--out-dir paper/figures] [--figs model,module,sync]
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 方格统一收缩系数：fig_model_module 置为 0.90（方格绕中心缩小 10%），其余图保持 1.0
BOX_SHRINK = 1.0

# 现代扁平配色：淡填充 + 中饱和描边
C_ENC_F, C_ENC_E = "#E9EFF8", "#5B7DB1"    # encoder（蓝）
C_NEW_F, C_NEW_E = "#FDF0E4", "#D0813C"    # 新增解码头（橙）
C_IO_F,  C_IO_E  = "#F2F2F2", "#8C8C8C"    # 输入/输出（灰）
C_OK_F,  C_OK_E  = "#EAF4EA", "#4E9A51"    # 融合/广播（绿）
C_RED = "#C44E52"                           # ΔW 上行面（红虚线）
C_ARR = "#666666"                           # 默认箭头
C_TXT = "#444444"                           # 次要文字


def box(ax, x, y, w, h, text, fc=C_ENC_F, ec=C_ENC_E, fs=8.5, lw=1.1, ls="-",
        tc="black", weight="normal"):
    if BOX_SHRINK != 1.0:
        cx, cy = x + w / 2, y + h / 2
        w, h = w * BOX_SHRINK, h * BOX_SHRINK
        x, y = cx - w / 2, cy - h / 2
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, weight=weight, zorder=4, linespacing=1.3)


def arrow(ax, x1, y1, x2, y2, text="", color=C_ARR, fs=7.5, ls="-",
          rad=0.0, tc=None, dx=0.0, dy=0.10, lw=1.1):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=10, color=color, lw=lw, ls=ls,
                                 shrinkA=1.5, shrinkB=1.5,
                                 connectionstyle="arc3,rad=%.2f" % rad, zorder=2))
    if text:
        tc = tc or color
        ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, text, ha="center",
                va="center", fontsize=fs, color=tc, zorder=4)


def tag(ax, x, y, text, color=C_TXT, fs=7.5, weight="normal", ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color,
            weight=weight, zorder=4)


def _save(fig, out_dir, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = os.path.join(out_dir, name + "." + ext)
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print("[out]", p)
    plt.close(fig)


# ----------------------------------------------------- fig 1: model (half-width)
def draw_model(ax):
    ax.set_xlim(0, 7.1)
    ax.set_ylim(3.1, 8.0)
    ax.axis("off")

    bh = 0.55
    ys = {"s1": 6.55, "s2": 5.60, "s3": 4.65, "s4": 3.70}

    # input
    box(ax, 0.15, 7.50, 1.9, 0.48, "Input · 3×256×256", fc=C_IO_F, ec=C_IO_E,
        fs=7)
    arrow(ax, 0.70, 7.48, 0.70, 6.85)

    # encoder stages
    sx, sw = 0.15, 1.9
    stage_txt = {"s1": "Stage 1 · 96 ch · ×3", "s2": "Stage 2 · 192 ch · ×3",
                 "s3": "Stage 3 · 384 ch · ×9", "s4": "Stage 4 · 768 ch · ×3"}
    for k in ys:
        box(ax, sx, ys[k] - bh / 2, sw, bh, stage_txt[k], fs=6.8)
    for a, b in (("s1", "s2"), ("s2", "s3"), ("s3", "s4")):
        arrow(ax, sx + sw / 2, ys[a] - bh / 2 - 0.02, sx + sw / 2, ys[b] + bh / 2 + 0.02)

    # ΔW 上行面（stage 1–2）
    ax.add_patch(FancyBboxPatch((0.05, ys["s2"] - bh / 2 - 0.14), 2.10,
                                ys["s1"] - ys["s2"] + bh + 0.26,
                                boxstyle="round,pad=0.04", fc="none", ec=C_RED,
                                lw=1.1, ls=(0, (4, 3)), zorder=1))
    tag(ax, 1.25, 7.15, "ΔW (stages 1–2)", C_RED, 7)

    # lateral 1×1
    for k, nm in (("s1", "f1"), ("s2", "f2"), ("s3", "f3"), ("s4", "f4")):
        box(ax, 2.45, ys[k] - 0.25, 1.00, 0.50, "1×1\n→ 128",
            fc=C_NEW_F, ec=C_NEW_E, fs=6.3)
        arrow(ax, sx + sw, ys[k], 2.45, ys[k])
        tag(ax, 2.25, ys[k] + 0.14, nm, C_TXT, 5.8)

    # top-down decoder
    for k, p in (("s3", "p3"), ("s2", "p2"), ("s1", "p1")):
        box(ax, 3.75, ys[k] - bh / 2, 1.55, bh,
            "%s · Top-down fusion\nConv3×3 + BN + GELU" % p,
            fc=C_NEW_F, ec=C_NEW_E, fs=6.0)
        arrow(ax, 3.45, ys[k], 3.75, ys[k])
    arrow(ax, 3.45, ys["s4"], 3.90, ys["s3"] - bh / 2 - 0.02, rad=-0.25)
    tag(ax, 3.25, 4.10, "up ⊕", C_TXT, 5.8)
    for a, b in (("s3", "s2"), ("s2", "s1")):
        arrow(ax, 4.35, ys[a] - bh / 2 - 0.02, 4.35, ys[b] + bh / 2 + 0.02)
    tag(ax, 5.05, (ys["s3"] + ys["s2"]) / 2, "up ⊕", C_TXT, 5.8)
    tag(ax, 5.05, (ys["s2"] + ys["s1"]) / 2, "up ⊕", C_TXT, 5.8)

    # refine / head / logit（右侧竖链）
    rx, rw = 5.55, 1.45
    box(ax, rx, ys["s1"] - 0.30, rw, 0.60, "Refine ×2\n128 → 64",
        fc=C_NEW_F, ec=C_NEW_E, fs=6.5)
    arrow(ax, 5.30, ys["s1"], rx, ys["s1"])
    box(ax, rx, ys["s2"] - 0.30, rw, 0.60, "Head\n1×1 conv",
        fc=C_NEW_F, ec=C_NEW_E, fs=6.5)
    arrow(ax, rx + rw / 2, ys["s1"] - 0.32, rx + rw / 2, ys["s2"] + 0.32)
    box(ax, rx - 0.05, ys["s3"] - 0.30, rw + 0.10, 0.60, "Logit\n1×128×128",
        fc=C_IO_F, ec=C_IO_E, fs=6.5)
    arrow(ax, rx + rw / 2, ys["s2"] - 0.32, rx + rw / 2, ys["s3"] + 0.32)


def fig_model(out_dir):
    fig, ax = plt.subplots(figsize=(5.2, 4.1))
    draw_model(ax)
    ax.set_title("ConvNeXt-T architecture", fontsize=10.5, pad=8)
    _save(fig, out_dir, "fig_model_arch")


# --------------------------------------------------- fig 2: module (half-width)
def draw_module(ax):
    ax.set_xlim(0, 7.1)
    ax.set_ylim(2.4, 7.6)
    ax.axis("off")

    bh = 0.55
    ys = {"f1": 6.35, "f2": 5.40, "f3": 4.45, "f4": 3.50}
    feats = {"f1": "f1 · 96 · /4", "f2": "f2 · 192 · /8",
             "f3": "f3 · 384 · /16", "f4": "f4 · 768 · /32"}

    for k in ys:
        box(ax, 0.15, ys[k] - bh / 2, 1.55, bh, feats[k], fs=6.8)
        arrow(ax, 1.70, ys[k], 2.00, ys[k])
        box(ax, 2.00, ys[k] - 0.25, 0.95, 0.50, "1×1\n→ 128",
            fc=C_NEW_F, ec=C_NEW_E, fs=6.2)

    # top-down chain
    for k, p in (("f3", "p3"), ("f2", "p2"), ("f1", "p1")):
        box(ax, 3.25, ys[k] - bh / 2, 1.60, bh,
            "%s · Top-down fusion\nConv3×3 + BN + GELU" % p,
            fc=C_NEW_F, ec=C_NEW_E, fs=5.8)
        arrow(ax, 2.95, ys[k], 3.25, ys[k])
    arrow(ax, 2.95, ys["f4"], 3.40, ys["f3"] - bh / 2 - 0.02, rad=-0.25)
    tag(ax, 2.90, 3.95, "up ⊕", C_TXT, 5.8)
    for a, b in (("f3", "f2"), ("f2", "f1")):
        arrow(ax, 3.80, ys[a] - bh / 2 - 0.02, 3.80, ys[b] + bh / 2 + 0.02)
    tag(ax, 4.55, (ys["f3"] + ys["f2"]) / 2, "up ⊕", C_TXT, 5.8)
    tag(ax, 4.55, (ys["f2"] + ys["f1"]) / 2, "up ⊕", C_TXT, 5.8)

    # edge gate（右上）
    gx, gw = 5.15, 1.85
    box(ax, gx, 5.85, gw, 1.30,
        "Edge gate\ng = σ(conv 1×1)\np1' = g·p1 + (1−g)·f1",
        fc="#FBECEC", ec=C_RED, fs=5.8, ls=(0, (4, 3)))
    arrow(ax, 4.85, ys["f1"], gx, 6.30, color=C_RED, rad=-0.12)
    arrow(ax, 2.47, ys["f1"] + 0.27, gx, 6.85, color=C_TXT,
          ls=(0, (3, 3)), rad=-0.15)
    tag(ax, 3.90, 7.05, "f1", C_TXT, 6.2)

    # refine / head / logit（右侧竖链）
    rx, rw = 5.15, 1.85
    box(ax, rx, ys["f2"] - 0.30, rw, 0.60, "Refine ×2\n128 → 64",
        fc=C_NEW_F, ec=C_NEW_E, fs=6.5)
    arrow(ax, gx + gw / 2, 5.83, rx + rw / 2, ys["f2"] + 0.32, color=C_RED)
    box(ax, rx, ys["f3"] - 0.30, rw, 0.60, "Output head\n1×1 conv",
        fc=C_NEW_F, ec=C_NEW_E, fs=6.5)
    arrow(ax, rx + rw / 2, ys["f2"] - 0.32, rx + rw / 2, ys["f3"] + 0.32)
    box(ax, rx, ys["f4"] - 0.30, rw, 0.60, "Logit · 1 ch @ /2",
        fc=C_IO_F, ec=C_IO_E, fs=6.5)
    arrow(ax, rx + rw / 2, ys["f3"] - 0.32, rx + rw / 2, ys["f4"] + 0.32)

    tag(ax, 6.95, 2.65, "0.70 M params (2.4% of 28.85 M)", C_TXT, 6.5,
        ha="right")


def fig_module(out_dir):
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    draw_module(ax)
    ax.set_title("UNet decoder head", fontsize=10.5, pad=8)
    _save(fig, out_dir, "fig_module_arch")


# --------------------------------- fig 2 combined: model + module side by side
def _structure_frame(ax, x0, y0, x1, y1):
    """用灰色虚线框把整个结构围起来。"""
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                           ec="#9A9A9A", lw=1.0, ls=(0, (6, 3)), zorder=0))


def fig_model_module(out_dir):
    global BOX_SHRINK
    BOX_SHRINK = 0.90
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))

    # (a) ConvNeXt-T：整体结构 + 外围虚线框
    draw_model(axes[0])
    axes[0].set_xlim(-0.15, 7.25)
    axes[0].set_ylim(3.05, 8.18)
    _structure_frame(axes[0], -0.05, 3.30, 7.15, 8.10)
    axes[0].set_title("(a) ConvNeXt-T architecture", fontsize=10.5, pad=8)

    # (b) UNet decoder head：整体结构 + 外围虚线框
    draw_module(axes[1])
    axes[1].set_xlim(-0.10, 7.25)
    axes[1].set_ylim(2.32, 7.48)
    _structure_frame(axes[1], 0.02, 2.52, 7.12, 7.28)
    axes[1].set_title("(b) UNet decoder head", fontsize=10.5, pad=8)

    _save(fig, out_dir, "fig_model_module")
    BOX_SHRINK = 1.0


# --------------------------------------- fig 3: sync module (full-width, focus)
def fig_sync(out_dir):
    fig, ax = plt.subplots(figsize=(12.8, 7.0))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0.30, 7.50)
    ax.axis("off")
    ax.set_title("Admission-gated sparse incremental aggregation",
                 fontsize=12, pad=10)

    # ---------------- 客户端泳道
    ax.add_patch(FancyBboxPatch((0.20, 4.55), 13.0, 2.55, boxstyle="round,pad=0.05",
                                fc="#F8FAFD", ec=C_ENC_E, lw=1.1, zorder=1))
    tag(ax, 0.45, 6.82, "Clients (×5 — one per domain)", C_ENC_E, 9.5,
        weight="bold", ha="left")
    doms = ["columbia", "Coverage", "DSO", "NIST16", "IMD2020"]
    for i, d in enumerate(doms):
        box(ax, 0.60 + i * 1.32, 6.25, 1.18, 0.40, d, fc="#EEF3FA", fs=7, lw=0.9)

    box(ax, 0.60, 4.95, 2.70, 1.00,
        "Local training\n1 epoch from global W\n(Adam, faithful schedule)", fs=7.3)
    box(ax, 3.75, 4.95, 3.10, 1.00,
        "Extract ΔW\n$W_{local} - W_{base}$\nstages 1–2 channels",
        fc=C_NEW_F, ec=C_NEW_E, fs=7.3)
    box(ax, 7.30, 4.95, 3.40, 1.00,
        "Sparsify & pack\ntop-$\\rho$ = 0.2 channels by |ΔW|\nfp16 → 4.64 MB / round",
        fc=C_NEW_F, ec=C_NEW_E, fs=7.3)
    box(ax, 11.15, 4.95, 1.95, 1.00,
        "Uplink 23.7× less\nthan FedAvg\n(4.64 vs 110 MB)",
        fc=C_IO_F, ec=C_IO_E, fs=6.8)
    arrow(ax, 3.30, 5.45, 3.75, 5.45)
    arrow(ax, 6.85, 5.45, 7.30, 5.45)

    # ---------------- 服务端泳道
    ax.add_patch(FancyBboxPatch((0.20, 0.35), 13.0, 3.95, boxstyle="round,pad=0.05",
                                fc="#FDFBF7", ec=C_NEW_E, lw=1.1, zorder=1))
    tag(ax, 0.45, 4.02, "Server", C_NEW_E, 9.5, weight="bold", ha="left")

    box(ax, 0.60, 2.70, 2.70, 1.10,
        "Trial injection\n$W' = W \\oplus \\Delta W_c$\nrollback after scoring", fs=7.3)
    box(ax, 3.75, 2.70, 3.10, 1.10,
        "Score on admit shard (15%)\n$g = \\mathrm{score}(W \\oplus \\Delta W) - \\mathrm{score}(W)$\ncontinuous soft-dice",
        fs=7.0)
    box(ax, 7.30, 2.70, 3.00, 1.10,
        "Gate: accept iff $g \\geq \\tau$\n$\\tau$ = 1.25 × max|gain| of\nzero-info payloads (calibrated)",
        fc=C_NEW_F, ec=C_NEW_E, fs=7.0)
    box(ax, 10.75, 2.70, 2.35, 1.10,
        "Fuse accepted\n$W \\leftarrow W + \\alpha\\,\\Sigma\\,\\Delta W$\n$\\alpha$ = 0.5 · sum",
        fc=C_OK_F, ec=C_OK_E, fs=7.3)
    arrow(ax, 3.30, 3.25, 3.75, 3.25)
    arrow(ax, 6.85, 3.25, 7.30, 3.25)
    arrow(ax, 10.30, 3.25, 10.75, 3.25, color=C_OK_E)

    # 机制性质（第二行）
    box(ax, 0.60, 1.25, 2.70, 0.95,
        "Order-invariant\npayloads judged independently\non the clean baseline",
        fc=C_IO_F, ec=C_IO_E, fs=6.9)
    box(ax, 3.75, 1.25, 3.10, 0.95,
        "Bitwise rollback\nafter scoring, W restored\nresidual strictly 0",
        fc=C_IO_F, ec=C_IO_E, fs=6.9)
    box(ax, 7.30, 1.25, 3.00, 0.95,
        "Rejected → discard\ngate adds zero\ncommunication cost",
        fc=C_IO_F, ec=C_IO_E, fs=7.0)
    box(ax, 10.75, 1.25, 2.35, 0.95,
        "Broadcast new W\nround 0: full $W_0$\nlater rounds: ΔW only",
        fc=C_OK_F, ec=C_OK_E, fs=6.9)
    arrow(ax, 8.80, 2.68, 8.80, 2.22, color=C_TXT, ls=(0, (3, 3)))
    arrow(ax, 11.92, 2.68, 11.92, 2.22, color=C_OK_E)
    arrow(ax, 1.95, 2.22, 1.95, 2.68, color=C_TXT, ls=(0, (3, 3)))
    arrow(ax, 5.30, 2.22, 5.30, 2.68, color=C_TXT, ls=(0, (3, 3)))

    # ΔW uplink（跨泳道）
    arrow(ax, 8.90, 4.93, 2.00, 3.82, color=C_RED, rad=0.10, lw=1.3)
    tag(ax, 5.50, 4.42, "ΔW uplink · 4.64 MB / round", C_RED, 8)

    # next-round 回路：沿泳道左边距走
    arrow(ax, 11.92, 1.23, 11.92, 0.62, color=C_OK_E, ls=(0, (4, 3)))
    arrow(ax, 11.87, 0.62, 0.45, 0.62, "next round", color=C_OK_E,
          ls=(0, (4, 3)), fs=7.5, dy=0.16)
    arrow(ax, 0.45, 0.62, 0.45, 4.53, color=C_OK_E, ls=(0, (4, 3)))

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = os.path.join(out_dir, "fig_sync_arch." + ext)
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print("[out]", p)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="paper/figures")
    ap.add_argument("--figs", default="model,module,sync,combined")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    fns = {"model": fig_model, "module": fig_module, "sync": fig_sync,
           "combined": fig_model_module}
    for k in args.figs.split(","):
        k = k.strip()
        if k in fns:
            fns[k](args.out_dir)


if __name__ == "__main__":
    main()
