"""逐图 oracle 阈值上界：判"0.85 是校准问题还是边界问题"。

为什么要它
----------
diag_ckpt 给的是**单一全局阈值**的最优 IoU（v7 512 在 240 张探针上是 0.782 @0.90）。
但"多报"的幅度是逐图不同的（v7 逐图 IoU 中位 0.710、p90 0.909），所以全局阈值
一定不是上限。本脚本给每张图**各自**选最优阈值，再池化回一个数——那是"任何逐图
校准方案（可学习阈值 / 面积归一 / Otsu）能拿到的天花板"。

判读
----
    oracle_pooled >= 0.85  → 缺口全是判决点/面积校准，不必重训，做逐图阈值即可。
    oracle_pooled ~= 0.80  → 阈值这条腿封顶，必须回 loss（区域项/边界项）。

两组数都要看：
    全局最优（global）    = diag_ckpt 的 IoU@best，可部署的单一阈值
    oracle_pooled         = 每图各自最优阈值后池化，逐图方案的**上界**（不可部署，仅诊断）
    oracle_mean_per_image = 每图最优 IoU 的算术平均，看尾部有多重

用法（GPU 机，项目根目录）
    python fed_tools/oracle_thr.py --ckpt runs_fed/casia2_full_v7_img512/pretrain.pth \
        --config fed_config_casia2_fullfit512.yaml --n-train 240
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed import config as C          # noqa: E402
from fed import data as Da           # noqa: E402
from fed import origapi              # noqa: E402

THS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def collect(model, dataset, device, batch_size=8, num_workers=0):
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                         num_workers=num_workers, drop_last=False)
    probs, gts = [], []
    model.eval()
    with torch.no_grad():
        for x, masks, _cls in loader:
            out = model(x.to(device))
            if isinstance(out, (list, tuple)):
                out = out[0]
            if out.dim() == 4:
                out = out.squeeze(1)
            g = masks[0].to(device).float()
            if out.shape[-2:] != g.shape[-2:]:
                out = torch.nn.functional.interpolate(
                    out.unsqueeze(1), size=g.shape[-2:], mode="bilinear",
                    align_corners=True).squeeze(1)
            probs.append(torch.sigmoid(out).float().cpu().numpy())
            gts.append((g > 0.5).float().cpu().numpy())
    return np.concatenate(probs), np.concatenate(gts)


def iou_of(pred, gt):
    tp = float((pred & gt).sum())
    fp = float((pred & ~gt).sum())
    fn = float((~pred & gt).sum())
    return tp / max(1e-9, tp + fp + fn), tp, fp, fn


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True, help="必须给，别用默认 fed_config.yaml（img 256）")
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--n-train", type=int, default=240)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    cfg = C.load_config(args.config)
    img = int(C.get(cfg, "model.img_size", 256))
    ds, info = Da.build_pretrain(cfg, img, verbose=True)

    if args.split == "val":
        ds = info.get("val_tampered") or info.get("val")
        if ds is None:
            raise SystemExit("配置里没有验证集")
    else:
        for sub in getattr(ds, "datasets", [ds]):
            sub.aug = False          # 诊断必须关增强，否则和训练时的 tr_iou_fg 不可比
        n = min(args.n_train, len(ds))
        ds = torch.utils.data.Subset(ds, list(range(n)))
        print("[oracle] 输入分辨率 %d，前 %d 张（与 train_probe 同批）" % (img, n))

    model = origapi.build_model().to(args.device)
    origapi.load_checkpoint(model, args.ckpt, map_location=args.device)
    prob, gt01 = collect(model, ds, args.device, args.batch_size)
    gt = gt01 > 0.5
    n_img = prob.shape[0]
    gt_frac = float(gt.mean())

    # ---- 全局阈值 ----
    glob = []
    for t in THS:
        i, tp, fp, fn = iou_of(prob > t, gt)
        glob.append((t, i, tp, fp, fn))
    gbest = max(glob, key=lambda r: r[1])
    i50 = min(glob, key=lambda r: abs(r[0] - 0.5))

    # ---- 逐图 oracle ----
    per_best, per_thr = [], []
    for k in range(n_img):
        g = gt[k]
        if g.sum() == 0:                      # 空掩膜（真图）没有 oracle 阈值，跳过
            per_best.append(np.nan)
            per_thr.append(np.nan)
            continue
        best = (-1.0, 0.5)
        for t in THS:
            i, _, _, _ = iou_of(prob[k] > t, g)
            if i > best[0]:
                best = (i, t)
        per_best.append(best[0])
        per_thr.append(best[1])
    per_best = np.asarray(per_best, dtype=np.float64)
    per_thr = np.asarray(per_thr, dtype=np.float64)
    has = ~np.isnan(per_best)

    # 逐图各自阈值后**池化**（上界，不可部署）
    tp = fp = fn = 0.0
    for k in range(n_img):
        if np.isnan(per_thr[k]):
            i, a, b, c = iou_of(prob[k] > gbest[0], gt[k])
        else:
            i, a, b, c = iou_of(prob[k] > per_thr[k], gt[k])
        tp, fp, fn = tp + a, fp + b, fn + c
    oracle_pooled = tp / max(1e-9, tp + fp + fn)

    print("\n  n=%d 张  gt_frac=%.2f%%（空掩膜 %d 张不计 oracle）"
          % (n_img, 100 * gt_frac, int((~has).sum())))
    print("  IoU@0.50             %.4f" % i50[1])
    print("  全局最优（可部署）   %.4f @thr=%.2f   (prec %.3f, rec %.3f)"
          % (gbest[1], gbest[0],
             gbest[2] / max(1e-9, gbest[2] + gbest[3]),
             gbest[2] / max(1e-9, gbest[2] + gbest[4])))
    print("  oracle 逐图池化      %.4f   ← 任何逐图校准方案的上界" % oracle_pooled)
    print("  oracle 逐图均值      %.4f   (中位 %.4f, p10 %.4f, p90 %.4f)"
          % (float(np.nanmean(per_best)), float(np.nanmedian(per_best)),
             float(np.nanpercentile(per_best, 10)), float(np.nanpercentile(per_best, 90))))
    print("  oracle 阈值分布      中位 %.2f  p10 %.2f  p90 %.2f"
          % (float(np.nanmedian(per_thr)), float(np.nanpercentile(per_thr, 10)),
             float(np.nanpercentile(per_thr, 90))))

    print("\n" + "=" * 62)
    if oracle_pooled >= 0.85:
        print("结论：**缺口是校准问题**。逐图阈值上界 %.3f >= 0.85，不用重训；"
              % oracle_pooled)
        print("      收敛办法：可学习的逐图阈值，或按预测面积做归一（多报幅度约 1.39x 很稳）。")
    elif oracle_pooled >= 0.80:
        print("结论：**阈值吃不下 0.85**。逐图上界只有 %.3f，全局最优 %.3f。"
              % (oracle_pooled, gbest[1]))
        print("      剩下的缺口在边界精度上 → 回 loss（区域项 lambda_dice 0.2~0.3）。")
    else:
        print("结论：**阈值这条腿封顶在 %.3f**，与 0.85 无关。" % oracle_pooled)
        print("      必须改 loss / 解码器，不要再在阈值上花时间。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
