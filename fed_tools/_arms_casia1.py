# -*- coding: utf-8 -*-
"""五臂 global.pth 在同一批 CASIA1 留出图上的"排序 vs 判决点"检验。

问：A（soft_dice 准入）把 eval 的 IoU 抬了一大截，是像素排序真变好了（AUC /
最优阈值 IoU 上升），还是只是把 logit 整体往下压、把判决点从"超报"挪回 1× 面积？

CASIA1 留出集（pretrain 的 val，93 张）不参与预训练选模之外的任何训练：
联邦阶段只吃 5 条业务线的 train split，所以五臂在这批图上都是"没见过的样本"。

用法：python fed_tools/_arms_casia1.py [--tag ...]
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fed import config as C          # noqa: E402
from fed import data as Da           # noqa: E402
from fed import origapi              # noqa: E402

CFG = "fed_config_casia1_unet_quick.yaml"
ARMS = [("base", "u_c1q_in1k"), ("A_sd", "u_c1q_sd"), ("B_col", "u_c1q_B"),
        ("C_mean", "u_c1q_C"), ("D_dice", "u_c1q_D")]
THS = [0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98]


def pixel_auc(p, g):
    """像素级 AUC（Mann-Whitney U），用秩和算，6M 像素可承受。"""
    p = p.ravel().astype(np.float64)
    g = g.ravel().astype(bool)
    npos = int(g.sum()); nneg = int(g.size - npos)
    order = np.argsort(p, kind="stable")
    ranks = np.empty(p.size, dtype=np.float64)
    ranks[order] = np.arange(1, p.size + 1)
    # 并列取平均秩（sigmoid 输出基本连续，但空图/饱和像素会撞值）
    sp = p[order]
    i = 0
    while i < p.size:
        j = i
        while j + 1 < p.size and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = 0.5 * (i + 1 + j + 1)
        i = j + 1
    rpos = float(ranks[g].sum())
    return (rpos - npos * (npos + 1) / 2.0) / max(1e-30, npos * nneg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", action="append", default=[])
    ap.add_argument("--out", default="runs_fed/_diag/arms_casia1_curve.json")
    args = ap.parse_args()
    arms = [(n, t) for n, t in ARMS if not args.tag or t in args.tag]

    cfg = C.load_config(CFG)
    img = int(C.get(cfg, "model.img_size", 256))
    _ds, info = Da.build_pretrain(cfg, img, verbose=False)
    vt = info["val_tampered"]
    loader = torch.utils.data.DataLoader(vt, batch_size=8, shuffle=False, num_workers=0)
    print("留出集：%d 张" % len(vt))

    model = origapi.build_model().eval()
    out = {}
    for lab, tag in arms:
        ck = "runs_fed/%s/global.pth" % tag
        if not os.path.isfile(ck):
            print("缺 %s，跳过" % ck); continue
        origapi.load_checkpoint(model, ck)
        probs, gts = [], []
        with torch.no_grad():
            for x, masks, _c in loader:
                lg = model(x)
                if isinstance(lg, (list, tuple)):
                    lg = lg[0]
                if lg.dim() == 4:
                    lg = lg.squeeze(1)
                probs.append(torch.sigmoid(lg).cpu().numpy())
                gts.append(masks[0].cpu().numpy() > 0.5)
        P = np.concatenate(probs).reshape(len(vt), img, img)
        G = np.concatenate(gts).reshape(len(vt), img, img)
        g = G.ravel()
        auc = pixel_auc(P, g)
        curve = {}
        for t in THS:
            p = P > t
            tp = float((p & G).sum()); fp = float((p & ~G).sum()); fn = float((~p & G).sum())
            per = []
            for i in range(P.shape[0]):
                pi = P[i] > t; gi = G[i]
                tpi = float((pi & gi).sum())
                per.append(tpi / max(1e-9, tpi + float((pi & ~gi).sum()) + float((~pi & gi).sum())))
            curve["%.2f" % t] = dict(
                iou=tp / max(1e-9, tp + fp + fn), prec=tp / max(1e-9, tp + fp),
                rec=tp / max(1e-9, tp + fn), cover=float(p.mean()) / max(1e-9, float(g.mean())),
                per_img_med=float(np.median(per)))
        bi = max(curve.items(), key=lambda kv: kv[1]["iou"])
        lgts = np.log(np.clip(P, 1e-7, 1 - 1e-7) / np.clip(1 - P, 1e-7, 1 - 1e-7))
        out[lab] = dict(tag=tag, auc=auc, curve=curve, best_thr=bi[0], best_iou=bi[1]["iou"],
                        iou50=curve["0.50"]["iou"], cover50=curve["0.50"]["cover"],
                        fg_mean=float(lgts[G].mean()), fg_std=float(lgts[G].std()),
                        bg_mean=float(lgts[~G].mean()), bg_std=float(lgts[~G].std()))
        r = out[lab]
        print("\n== %-6s (%s)  pixelAUC=%.4f  best_iou=%.4f @thr=%s  iou@.5=%.4f  cover@.5=%.2f" % (
            lab, tag, auc, r["best_iou"], r["best_thr"], r["iou50"], r["cover50"]))
        print("   logit: fg %.3f±%.3f | bg %.3f±%.3f  (分开度 d'=%.3f)" % (
            r["fg_mean"], r["fg_std"], r["bg_mean"], r["bg_std"],
            (r["fg_mean"] - r["bg_mean"]) / max(1e-9, 0.5 * (r["fg_std"] + r["bg_std"]))))
        print("   thr : " + " ".join("%6s" % k for k in curve))
        print("   IoU : " + " ".join("%6.3f" % v["iou"] for v in curve.values()))
        print("   cov : " + " ".join("%6.2f" % v["cover"] for v in curve.values()))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    import json
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n写出 %s" % args.out)


if __name__ == "__main__":
    main()
