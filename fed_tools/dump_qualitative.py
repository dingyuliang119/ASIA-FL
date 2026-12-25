# -*- coding: utf-8 -*-
"""五域预测掩膜对比图（论文定性图）：同一张图上并排 zero-shot / FedAvg / A / Central / R2 本地专家。

在 GPU 机上运行（无 CUDA 本机跑不动推理）。样例挑选与模型推理全部复用 eval 链路：
  origapi.build_model + load_checkpoint（与 xdom_table.py 同一套），
  official loader（原仓库 Val*，只含篡改图），图像仅 /255 归一化可直接显示。

产物（--out 目录）：
  <域>_panel.png        每域一张面板（行=样例，列=输入|GT|各模型预测红色叠加）
  all_domains.png       五域面板纵向拼接（论文直接引用这张）
  <域>_<i>_<模型>.png   单张二值掩膜（0/255），便于后期重排版
  qualitative_manifest.json  记录每张样例的来源路径与挑选种子（可复现）

用法：
  python fed_tools/dump_qualitative.py \
      --config fed_config_casia1_unet_quick_sd.yaml \
      --per-domain 2 --seed 42
模型 ckpt 默认取 runs_fed 下各臂产物；R2 本地专家按域取
  runs_fed/u_c1q_sd_r2/local_<域>.pth（存在才加入该列）。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import zlib

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from fed import config as C          # noqa: E402
from fed import origapi              # noqa: E402

DOMAINS = ["columbia", "Coverage", "DSO", "NIST16", "IMD2020"]
DOM_TITLE = {"columbia": "Columbia", "Coverage": "Coverage", "DSO": "DSO",
             "NIST16": "NIST16", "IMD2020": "IMD2020"}

# 与 xdom_table.py 一致：official tag 映射需补 _TAG_EXTRA（imd2020=6 等）
_TAG_EXTRA = {"imd2020": 6, "imd2020our": 6}


def tag_of(name):
    key = str(name).strip().lower().replace("-", "").replace("_", "")
    tag = origapi.DOMAIN_TAG.get(key)
    return _TAG_EXTRA.get(key) if tag is None else tag

# 列顺序：输入 / GT / 各模型。R2 列在 run 时按 ckpt 是否存在动态追加。
BASE_COLS = [("ZERO", "runs_fed/u_c1q_in1k/pretrain.pth"),
             ("FedAvg", "runs_fed/u_c1q_fedavg/global.pth"),
             ("ASIA-FL", "runs_fed/u_c1q_sd/global.pth"),
             ("Central", "runs_fed/u_c1q_central/central.pth")]


def _gt_single(gt):
    """run_loader 同款：多尺度取 mask1，四维取第一通道。"""
    if isinstance(gt, (list, tuple)):
        gt = gt[0]
    gt = gt.float()
    if gt.dim() == 4:
        gt = gt[:, 0]
    return gt


@torch.no_grad()
def collect_tampered(loader, cap=96):
    """过一遍 loader（不推理），收集有篡改面积的样例（x, gt, 文件名）。"""
    got = []
    for data in loader:
        x, gt = data[0], data[1]
        gt = _gt_single(gt)[0]                       # batch=1 → [H,W]
        if float((gt > 0.5).sum()) < 50:             # 排除碎屑掩膜
            continue
        name = ""
        if len(data) > 3 and isinstance(data[3], (list, tuple)):
            name = str(data[3][0])
        got.append((x[0].cpu(), gt.cpu(), name))
        if len(got) >= cap:
            break
    return got


@torch.no_grad()
def predict(model, x, gt, device):
    """单图推理，返回与 GT 同尺寸的 prob 图（cpu numpy）。"""
    out = model(x.unsqueeze(0).to(device))
    if isinstance(out, (list, tuple)):
        out = out[0]
    if out.dim() == 4:
        out = out.squeeze(1)
    if out.shape[-2:] != gt.shape[-2:]:
        out = torch.nn.functional.interpolate(
            out.unsqueeze(1), size=gt.shape[-2:], mode="bilinear",
            align_corners=True).squeeze(1)
    return torch.sigmoid(out.float())[0].cpu().numpy()


def overlay(img_hw3, mask, color, alpha=0.45):
    """img: H,W,3 (0-1)；mask: H,W bool → 返回叠加后的图。"""
    o = img_hw3.copy()
    o[mask] = o[mask] * (1 - alpha) + np.array(color) / 255.0 * alpha
    return np.clip(o, 0, 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="五域掩膜定性对比图")
    ap.add_argument("--config", default="fed_config_casia1_unet_quick_sd.yaml")
    ap.add_argument("--out", default="paper/figures/qualitative")
    ap.add_argument("--per-domain", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--domains", default=",".join(DOMAINS))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--r2-dir", default="runs_fed/u_c1q_sd_r2",
                    help="R2 本地专家 ckpt 目录（local_<域>.pth）；不存在则跳过该列")
    ap.add_argument("--models", default="",
                    help="覆盖默认模型列，格式 name=path[,name=path...]")
    ap.add_argument("--cap", type=int, default=96,
                    help="每域收集的候选篡改图上限")
    ap.add_argument("--select", choices=["best", "random"], default="best",
                    help="best=按 A(ours) 逐图 IoU 取前 per_domain 张（论文用）；"
                         "random=固定种子随机抽")
    ap.add_argument("--heat", action="store_true", default=True,
                    help="同时输出概率热力图面板（<域>_heat.png）")
    ap.add_argument("--no-heat", dest="heat", action="store_false",
                    help="关闭热力图面板")
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed) % (2 ** 31 - 1))
    random.seed(int(args.seed))

    cfg = C.load_config(C.resolve(args.config))
    img = int(C.get(cfg, "model.img_size", 256))
    device = origapi.pick_device(args.device)
    origapi.use_device(device)

    # 模型列：默认 BASE_COLS + R2 本地（按域）；--models 覆盖 BASE_COLS
    base_models = list(BASE_COLS)
    if args.models:
        base_models = []
        for kv in args.models.split(","):
            k, v = kv.split("=", 1)
            base_models.append((k.strip(), v.strip()))
    missing = [p for _, p in base_models if not os.path.exists(p)]
    if missing:
        print("[错误] 以下 ckpt 不存在：%s" % "、".join(missing), flush=True)
        return 1

    os.makedirs(args.out, exist_ok=True)
    model = origapi.build_model()
    args_obj = origapi.build_args(crop_size=[img, img], train_bs=1)
    root = C.resolve(C.get(cfg, "project.data_root"))
    manifest = {"seed": args.seed, "per_domain": args.per_domain, "domains": {}}

    for name in [s.strip() for s in args.domains.split(",") if s.strip()]:
        tag = tag_of(name)
        if tag is None:
            print("[错误] 未知域 %s" % name, flush=True)
            return 1
        loader, label = origapi.official_loader(args_obj, tag, root=root, batch_size=1)
        cands = collect_tampered(loader, cap=args.cap)
        if not cands:
            print("[警告] %s 没收集到篡改样例，跳过" % name, flush=True)
            continue
        # R2 本地专家：local_<域名>.pth（域名与 run_local_upper_bound 保存名一致）
        cols = list(base_models)
        r2 = os.path.join(args.r2_dir, "local_%s.pth" % name)
        if os.path.exists(r2):
            cols.append(("R2", r2))
        else:
            print("[提示] %s：未找到 %s，R2 列跳过" % (name, r2), flush=True)

        # 样例挑选：best = 用 A(ours) 给每个候选打分（逐图 IoU），取前 per_domain 张，
        # 并把"建议展示"的条件一并记入 manifest（确定性、可复现）；random = 固定种子抽样。
        sel_rule = "random(seed=%d)" % args.seed
        if args.select == "best":
            a_ckpt = next((p for n, p in base_models if n.startswith("A")), None)
            if a_ckpt:
                origapi.load_checkpoint(model, a_ckpt, map_location=device)
                model.to(device).eval()
                scored = []
                for x, gt, fname in cands:
                    prob = predict(model, x, gt, device)
                    pm, g = prob > 0.5, gt.numpy() > 0.5
                    inter = float((pm & g).sum())
                    iou = inter / max(1e-9, float((pm | g).sum()))
                    scored.append((iou, fname, x, gt))
                scored.sort(key=lambda t: (-t[0], t[1]))      # IoU 降序，文件名稳定次序
                top = scored[:min(args.per_domain, len(scored))]
                pick = [(x, gt, f) for _, f, x, gt in top]
                sel_rule = ("top-%d by IoU of A (ours); iou=%s"
                            % (len(top), ",".join("%.3f" % s[0] for s in top)))
                model.to("cpu")
            else:
                print("[提示] 找不到 A(ours) ckpt，%s 回退随机抽样" % name, flush=True)
        if sel_rule.startswith("random"):
            pick = random.Random(args.seed + zlib.crc32(name.encode())) \
                .sample(cands, min(args.per_domain, len(cands)))
        print("[挑选] %s: %s" % (name, sel_rule), flush=True)

        n_row, n_col = len(pick), 2 + len(cols)
        fig, axes = plt.subplots(n_row, n_col, figsize=(1.7 * n_col, 1.85 * n_row))
        if n_row == 1:
            axes = axes[None, :]
        manifest["domains"][name] = {"loader": label, "select": sel_rule,
                                     "samples": [], "models": []}

        # 每个模型只载一次权重，循环样例推理
        probs_rows = [[None] * len(cols) for _ in pick]
        for m_i, (_, ckpt) in enumerate(cols):
            origapi.load_checkpoint(model, ckpt, map_location=device)
            model.to(device).eval()
            for r, (x, gt, _) in enumerate(pick):
                probs_rows[r][m_i] = predict(model, x, gt, device)
        model.to("cpu")

        for r, (x, gt, fname) in enumerate(pick):
            img_np = x.permute(1, 2, 0).numpy()
            g = (gt.numpy() > 0.5)
            axes[r][0].imshow(img_np)
            axes[r][0].set_ylabel(os.path.basename(fname)[:18], fontsize=6)
            axes[r][1].imshow(overlay(img_np, g, (60, 200, 60), 0.55))
            for c, (pname, _) in enumerate(cols):
                prob = probs_rows[r][c]
                pm = prob > 0.5
                axes[r][2 + c].imshow(overlay(img_np, pm, (220, 40, 40), 0.35))
                iou = ((pm & g).sum() / max(1e-9, (pm | g).sum()))
                axes[r][2 + c].text(0.02, 0.02, "IoU %.2f" % iou, fontsize=6,
                                    color="white", transform=axes[r][2 + c].transAxes,
                                    bbox=dict(fc="black", alpha=0.45, pad=1))
                # 单张二值掩膜落盘
                mp = os.path.join(args.out, "%s_%d_%s.png" % (name, r, pname.replace(" ", "")))
                plt.imsave(mp, (pm * 255).astype(np.uint8),
                           cmap="gray", vmin=0, vmax=255)
            manifest["domains"][name]["samples"].append(fname)
        manifest["domains"][name]["models"] = [p for _, p in cols]

        for c, (pname, _) in enumerate(cols):
            axes[0][2 + c].set_title(pname, fontsize=9)
        axes[0][0].set_title("Input", fontsize=9)
        axes[0][1].set_title("GT", fontsize=9)
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(DOM_TITLE[name], fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        p = os.path.join(args.out, "%s_panel.png" % name)
        fig.savefig(p, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print("[out]", p, flush=True)

        # ---- 概率热力图面板（rows=samples, cols=models, viridis + GT 红色等高线）
        if args.heat:
            fig2, axes2 = plt.subplots(n_row, len(cols),
                                       figsize=(1.75 * len(cols), 1.9 * n_row))
            if n_row == 1:
                axes2 = axes2[None, :]
            im = None
            for r, (x, gt, fname) in enumerate(pick):
                g = gt.numpy() > 0.5
                for c, (pname, _) in enumerate(cols):
                    ax2 = axes2[r][c]
                    im = ax2.imshow(probs_rows[r][c], cmap="viridis",
                                    vmin=0.0, vmax=1.0, interpolation="nearest")
                    if g.any():
                        ax2.contour(g.astype(float), levels=[0.5], colors="red",
                                    linewidths=1.0)
                    ax2.set_xticks([])
                    ax2.set_yticks([])
                axes2[r][0].set_ylabel(os.path.basename(fname)[:18], fontsize=6)
            for c, (pname, _) in enumerate(cols):
                axes2[0][c].set_title(pname, fontsize=9)
            cb = fig2.colorbar(im, ax=axes2.ravel().tolist(), shrink=0.85, pad=0.01)
            cb.set_label("tampering probability", fontsize=8)
            fig2.suptitle("%s - probability heatmap (red contour: GT)" % DOM_TITLE[name],
                          fontsize=11)
            p2 = os.path.join(args.out, "%s_heat.png" % name)
            fig2.savefig(p2, dpi=220, bbox_inches="tight")
            plt.close(fig2)
            print("[out]", p2, flush=True)

    # 拼接总图（二值叠加 + 热力图两套）
    for suffix, fname in (("_panel", "all_domains.png"), ("_heat", "all_domains_heat.png")):
        panels = [f for f in DOMAINS
                  if os.path.exists(os.path.join(args.out, "%s%s.png" % (f, suffix)))]
        if len(panels) != len(DOMAINS):
            continue
        import imageio.v2 as iio
        ims = [iio.imread(os.path.join(args.out, "%s%s.png" % (f, suffix)))
               for f in DOMAINS]
        fixed = []
        for i in ims:
            if i.ndim == 2:                       # 灰度 → RGB
                i = np.stack([i] * 3, axis=-1)
            if i.shape[2] == 4:                   # RGBA → 白底合成 RGB
                a = i[:, :, 3:4].astype(np.float32) / 255.0
                rgb = i[:, :, :3].astype(np.float32)
                i = (rgb * a + 255.0 * (1 - a)).astype(np.uint8)
            fixed.append(i)
        ims = fixed
        w = max(i.shape[1] for i in ims)
        ims = [i if i.shape[1] == w
               else np.pad(i, ((0, 0), (0, w - i.shape[1]), (0, 0)), constant_values=255)
               for i in ims]
        hsum = sum(i.shape[0] for i in ims) + 8 * (len(ims) - 1)
        canvas = np.full((hsum, w, 3), 255, dtype=np.uint8)
        y = 0
        for i in ims:
            canvas[y:y + i.shape[0], :i.shape[1]] = i
            y += i.shape[0] + 8
        p = os.path.join(args.out, fname)
        iio.imwrite(p, canvas)
        print("[out]", p, flush=True)

    mp = os.path.join(args.out, "qualitative_manifest.json")
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print("[out]", mp, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
