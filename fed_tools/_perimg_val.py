# -*- coding: utf-8 -*-
"""逐图诊断 u_c1q_in1k/pretrain.pth 在 CASIA1 留出集上的表现：谁把分拖下来的。

只做三件事：
  1) 每张图的 IoU@0.5 / IoU@0.85、gt 面积、原图尺寸、文件名里的类别 token；
  2) 按 token / 按 gt 面积分桶看平均 IoU —— 找"是不是小目标全灭"；
  3) 打印最差 15 张与最好 10 张，供人工核对。
"""
import os
import sys
import json
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fed import config as C          # noqa: E402
from fed import data as Da           # noqa: E402
from fed import origapi              # noqa: E402

CFG = "fed_config_casia1_unet_quick.yaml"
CKPT = "runs_fed/u_c1q_in1k/pretrain.pth"


def iou(p, g):
    tp = float((p & g).sum())
    return tp / max(1e-9, tp + float((p & ~g).sum()) + float((~p & g).sum()))


def main():
    cfg = C.load_config(CFG)
    img_size = int(C.get(cfg, "model.img_size", 256))
    ds, info = Da.build_pretrain(cfg, img_size, verbose=False)
    vt = info.get("val_tampered")
    print("留出集：%d 张，pairs=%d" % (len(vt), len(getattr(vt, "pairs", []))))

    model = origapi.build_model().eval()
    origapi.load_checkpoint(model, CKPT)          # strict 载入，键不符会直接抛

    loader = torch.utils.data.DataLoader(vt, batch_size=4, shuffle=False, num_workers=0)
    rows, k = [], 0
    with torch.no_grad():
        for x, masks, _c in loader:
            lg = model(x)
            if isinstance(lg, (list, tuple)):
                lg = lg[0]
            if lg.dim() == 4:
                lg = lg.squeeze(1)
            prob = torch.sigmoid(lg).cpu().numpy()
            g01 = (masks[0].cpu().numpy() > 0.5)
            for i in range(prob.shape[0]):
                p5 = prob[i] > 0.5
                p85 = prob[i] > 0.85
                g = g01[i]
                ip, mp = vt.pairs[k]
                name = os.path.basename(ip)
                stem = os.path.splitext(name)[0]
                tok = stem.split("_")
                cnt = {}
                for t in (0.10, 0.20, 0.50, 0.85):
                    p = prob[i] > t
                    cnt[t] = {"tp": float((p & g).sum()), "fp": float((p & ~g).sum()),
                              "fn": float((~p & g).sum()), "pred_px": float(p.sum())}
                rows.append({
                    "i": k, "name": name,
                    "c": cnt,
                    "tok": tok,
                    "kind": tok[1] if len(tok) > 1 else "?",
                    "obj": tok[4][:3] if len(tok) > 4 else "?",
                    "gt_frac": float(g.mean()),
                    "gt_px": int(g.sum()),
                    "iou50": iou(p5, g),
                    "iou20": iou(prob[i] > 0.20, g),
                    "iou10": iou(prob[i] > 0.10, g),
                    "iou85": iou(p85, g),
                    "pred50": float(p5.mean()),
                    "pred85": float(p85.mean()),
                    "prob_mean_fg": float(prob[i][g].mean()) if g.any() else float("nan"),
                    "prob_mean_bg": float(prob[i][~g].mean()),
                })
                k += 1
    print("跑了 %d 张" % len(rows))

    i50 = np.array([r["iou50"] for r in rows])
    i85 = np.array([r["iou85"] for r in rows])
    gf = np.array([r["gt_frac"] for r in rows])
    print("\nIoU@0.50 中位 %.4f 均值 %.4f | IoU@0.85 中位 %.4f 均值 %.4f"
          % (np.median(i50), i50.mean(), np.median(i85), i85.mean()))
    bins = [("IoU>=0.9", i50 >= 0.9), ("0.7~0.9", (i50 >= 0.7) & (i50 < 0.9)),
            ("0.4~0.7", (i50 >= 0.4) & (i50 < 0.7)), ("0< IoU<0.4", (i50 > 0) & (i50 < 0.4)),
            ("IoU==0", i50 == 0)]
    print("\n分档：")
    for nm, m in bins:
        print("  %-12s %3d 张 (%.1f%%)  gt面积中位 %.4f"
              % (nm, int(m.sum()), 100.0 * m.mean(),
                 float(np.median(gf[m])) if m.any() else float("nan")))

    print("\ngt 面积分桶（按 gt_frac 分位）：")
    qs = np.quantile(gf, [0, .2, .4, .6, .8, 1.0])
    for a, b in zip(qs[:-1], qs[1:]):
        m = (gf >= a) & (gf <= b)
        if m.sum():
            print("  gt_frac %.4f~%.4f  n=%2d  IoU@0.5 均值 %.4f 中位 %.4f  ==0 %d 张"
                  % (a, b, int(m.sum()), i50[m].mean(), np.median(i50[m]), int((i50[m] == 0).sum())))

    # 文件名 token 维度
    for pos, label in ((1, "第2段 D/S"), (2, "第3段 C??"), (3, "第4段 A/R/C/T")):
        agg = defaultdict(list)
        for r in rows:
            agg[r["tok"][pos] if len(r["tok"]) > pos else "?"].append(r["iou50"])
        if len(agg) <= 12:
            print("\n按文件名%s分组：" % label)
            for kk in sorted(agg, key=lambda z: -len(agg[z])):
                v = np.array(agg[kk])
                print("  %-6s n=%3d  IoU@0.5 均值 %.4f  ==0 %d"
                      % (kk, len(v), v.mean(), int((v == 0).sum())))

    agg = defaultdict(list)
    for r in rows:
        agg[r["obj"]].append(r["iou50"])
    print("\n按第5段（物体1前3字母）分组，只列 n>=5：")
    for kk in sorted(agg, key=lambda z: -len(agg[z])):
        v = np.array(agg[kk])
        if len(v) >= 5:
            print("  %-6s n=%3d  IoU@0.5 均值 %.4f  ==0 %d" % (kk, len(v), v.mean(), int((v == 0).sum())))

    # 14 张 IoU==0 的图：降阈值能不能救回来？—— 区分"能力不足"与"判决点错位"
    zero = [r for r in rows if r["iou50"] == 0]
    print("\nIoU@0.5 == 0 的 %d 张，降到 0.20 / 0.10 后的 IoU：" % len(zero))
    print("  %-52s %-7s %-7s %-7s %-6s %-6s" % ("图名", "@0.5", "@0.2", "@0.1", "p_fg", "p_bg"))
    for r in sorted(zero, key=lambda z: -z["iou20"]):
        print("  %-52s %.4f  %.4f  %.4f  %.3f  %.3f"
              % (r["name"], r["iou50"], r["iou20"], r["iou10"],
                 r["prob_mean_fg"], r["prob_mean_bg"]))
    up2 = sum(1 for r in zero if r["iou20"] >= 0.10)
    up1 = sum(1 for r in zero if r["iou10"] >= 0.10)
    print("  → 阈值降到 0.20 能救回 %d/%d 张，降到 0.10 能救回 %d/%d 张"
          % (up2, len(zero), up1, len(zero)))

    # 全留出集：三档阈值下的池化 IoU（不看单图，看总量）
    print("\n整集池化（93 张合并算，才可比 summary.json 的 iou_fg_t）：")
    for t in (0.10, 0.20, 0.50, 0.85):
        tp = sum(r["c"][t]["tp"] for r in rows)
        fp = sum(r["c"][t]["fp"] for r in rows)
        fn = sum(r["c"][t]["fn"] for r in rows)
        print("  thr=%.2f  池化 IoU %.4f  (prec %.3f, rec %.3f, 预测前景占比 %.2f%%)"
              % (t, tp / max(1e-9, tp + fp + fn), tp / max(1e-9, tp + fp),
                 tp / max(1e-9, tp + fn),
                 100.0 * sum(r["c"][t]["pred_px"] for r in rows) / sum(r["gt_px"] / max(1e-9, r["gt_frac"]) for r in rows)))

    print("\n最差 15 张（按 IoU@0.5）：")
    for r in sorted(rows, key=lambda z: z["iou50"])[:15]:
        print("  %.4f  gt_frac %.4f  pred %.3f  p_fg %.3f  p_bg %.3f  %s"
              % (r["iou50"], r["gt_frac"], r["pred50"], r["prob_mean_fg"],
                 r["prob_mean_bg"], r["name"]))
    print("\n最好 10 张：")
    for r in sorted(rows, key=lambda z: -z["iou50"])[:10]:
        print("  %.4f  gt_frac %.4f  pred %.3f  %s"
              % (r["iou50"], r["gt_frac"], r["pred50"], r["name"]))

    with open("runs_fed/_diag/u_c1q_in1k_perimg.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("\n[json] runs_fed/_diag/u_c1q_in1k_perimg.json")


if __name__ == "__main__":
    main()
