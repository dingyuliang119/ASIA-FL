#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""collapse_probe.py —— 判定"模型是不是在输出同一个先验斑块"（模式塌缩）。

要回答的问题
------------
CASIA2 那份权重覆盖 1.05x（面积猜对了）但 IoU 只有 0.18（位置全错），
acc 还低于空预测。这三条同时出现，最可能的解释是：模型根本没在看输入，
而是对所有图吐同一块"平均位置"的先验。

那么不管图换成哪一张，输出的掩膜都应该几乎一样。这可以直接量：

    两两预测 IoU 中位数（median pairwise IoU, 下文 MPI）

  · 正常模型：每张图的位置各不相同，MPI 很低（NIST16 200ep 基线 ≈ 0.0x）
  · 塌缩模型：所有图输出同一块斑，MPI 趋近 1.0

这个指标不需要 GT、不需要重新推理，只要有落盘的预测 PNG 就能算，
所以也能拿去查任何一份历史结果。

判读口径
--------
    MPI < 0.10        正常，预测随输入变化
    0.10 ~ 0.30       可疑，部分塌缩（可能学到"大致位置"的先验）
    > 0.30            塌缩，基本可以认定没有在做条件预测

用法
----
    # NIST16 正常基线（本地已有）
    python fed_tools/collapse_probe.py \
        --pred val_result/NIST16_results \
        --gt "G:/project/dataset/testdata/NIST16/mask" --gt-invert --max 200

    # CASIA2 那份权重（先在 GPU 机上 dump）
    python fed_tools/dump_masks.py --ckpt runs_fed/canary_t200/pretrain.pth \
        --domain casia --max-images 0 --tag canary_t200 --mode prob
    python fed_tools/collapse_probe.py \
        --pred val_result/canary_t200/casia_results --max 200
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
from PIL import Image


def _bin(path: str, size=None) -> np.ndarray:
    im = Image.open(path).convert("L")
    if size is not None and im.size != (size[1], size[0]):
        im = im.resize((size[1], size[0]), Image.NEAREST)   # 原图常比预测大得多
    a = np.asarray(im, dtype=np.float32) / 255.0
    return a > 0.5


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    if u == 0:
        return float("nan")
    return float(np.logical_and(a, b).sum()) / float(u)


def _centroid(m: np.ndarray):
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return None
    h, w = m.shape
    return float(xs.mean()) / w, float(ys.mean()) / h


def _match_gt(pred_stem: str, gt_files: List[str], gt_index: Dict[str, str]) -> Optional[str]:
    if pred_stem in gt_index:
        return gt_index[pred_stem]
    for g in gt_files:
        s = os.path.splitext(os.path.basename(g))[0]
        if s.startswith(pred_stem) or pred_stem.startswith(s):
            return g
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="预测掩膜目录（0/255 单通道 PNG）")
    ap.add_argument("--gt", default="", help="GT 掩膜目录，不填则只算 MPI 不算 IoU")
    ap.add_argument("--gt-invert", action="store_true",
                    help="GT 白色是背景（NIST16 口径），需要取反")
    ap.add_argument("--max", type=int, default=200, help="最多取多少张算 MPI（0=全部）")
    ap.add_argument("--pair-cap", type=int, default=300,
                    help="两两比较的张数上限，超过就抽样（O(n^2) 很贵）")
    ap.add_argument("--out", default="", help="JSON 落盘路径")
    ap.add_argument("--label", default="", help="报告里的名字")
    a = ap.parse_args(argv)

    files = sorted(glob.glob(os.path.join(a.pred, "*.png")))
    if not files:
        raise SystemExit("目录里没有 png: %s" % a.pred)
    if a.max and len(files) > a.max:
        step = len(files) / float(a.max)
        files = [files[min(len(files) - 1, int(i * step))] for i in range(a.max)]

    masks = []
    names = []
    for f in files:
        m = _bin(f)
        if m.size == 0:
            continue
        masks.append(m)
        names.append(os.path.splitext(os.path.basename(f))[0])

    label = a.label or os.path.basename(os.path.normpath(a.pred))
    areas = np.array([m.mean() for m in masks])
    print("[%s] n=%d  预测面积 中位 %.4f 均值 %.4f  p10 %.4f p90 %.4f"
          % (label, len(masks), np.median(areas), areas.mean(),
             np.percentile(areas, 10), np.percentile(areas, 90)))

    # ---- 两两 IoU：塌缩的直接证据
    n = len(masks)
    if n > a.pair_cap:
        keep = np.linspace(0, n - 1, a.pair_cap).astype(int)
        sub = [masks[i] for i in keep]
    else:
        sub = masks
    vs = []
    for i in range(len(sub)):
        for j in range(i + 1, len(sub)):
            v = _iou(sub[i], sub[j])
            if v == v:
                vs.append(v)
    vs = np.array(vs) if vs else np.array([np.nan])
    mpi_med = float(np.nanmedian(vs))
    mpi_mean = float(np.nanmean(vs))
    mpi_p90 = float(np.nanpercentile(vs, 90))
    print("[%s] 两两预测 IoU：中位 %.4f 均值 %.4f p90 %.4f（%d 对）"
          % (label, mpi_med, mpi_mean, mpi_p90, len(vs)))

    # ---- 质心散布：位置是否随输入变化
    cs = [c for c in (_centroid(m) for m in masks) if c is not None]
    if cs:
        cx = np.array([c[0] for c in cs])
        cy = np.array([c[1] for c in cs])
        spread = float(np.sqrt(cx.var() + cy.var()))
    else:
        cx = cy = np.array([np.nan])
        spread = float("nan")
    print("[%s] 质心散布 std %.4f（归一化坐标，正常应 >0.10）" % (label, spread))

    # ---- 平均掩膜：如果每像素都被同一答案覆盖，均值会非常极端
    stack = np.stack([m.astype(np.float32) for m in masks], 0)
    mean_mask = stack.mean(0)
    extreme = float(((mean_mask < 0.05) | (mean_mask > 0.95)).mean())
    print("[%s] 平均掩膜极端像素占比 %.4f（所有图答案一致的像素；越高越像固定输出）"
          % (label, extreme))

    # ---- 与 GT 比（可选）
    gt_iou = None
    gt_cov = None
    if a.gt and os.path.isdir(a.gt):
        gt_files = sorted(glob.glob(os.path.join(a.gt, "*.png")))
        gt_index = {os.path.splitext(os.path.basename(g))[0]: g for g in gt_files}
        vals, covs = [], []
        miss = 0
        for nm, m in zip(names, masks):
            g = _match_gt(nm, gt_files, gt_index)
            if g is None:
                miss += 1
                continue
            gt = _bin(g, size=m.shape)
            if a.gt_invert:
                gt = ~gt
            v = _iou(m, gt)
            if v == v:
                vals.append(v)
                covs.append(m.mean() / max(1e-9, gt.mean()))
        if vals:
            gt_iou = {"n": len(vals), "med": float(np.median(vals)),
                      "mean": float(np.mean(vals)),
                      "p10": float(np.percentile(vals, 10)),
                      "p90": float(np.percentile(vals, 90))}
            gt_cov = float(np.median(covs))
            print("[%s] 与 GT：IoU 中位 %.4f 均值 %.4f (p10 %.4f p90 %.4f)  覆盖 %.2fx  未配上 %d 张"
                  % (label, gt_iou["med"], gt_iou["mean"], gt_iou["p10"], gt_iou["p90"],
                     gt_cov, miss))
            pairs = sorted(zip(vals, [n for n in names]))
            print("       最好 3 张：%s" % ", ".join("%s=%.2f" % (n, v) for v, n in pairs[-3:]))
            print("       最差 3 张：%s" % ", ".join("%s=%.2f" % (n, v) for v, n in pairs[:3]))

    if mpi_med > 0.30:
        verdict = "塌缩：不同图输出几乎同一块区域，模型没有在做条件预测"
    elif mpi_med > 0.10:
        verdict = "部分塌缩：输出集中在少数几个位置，介于先验与条件预测之间"
    else:
        verdict = "正常：预测位置随输入变化，输出不是固定斑块"
    print("[%s] 判定：%s" % (label, verdict))

    res = {"label": label, "pred": os.path.abspath(a.pred), "n": len(masks),
           "area_med": float(np.median(areas)), "area_mean": float(areas.mean()),
           "mpi_med": mpi_med, "mpi_mean": mpi_mean, "mpi_p90": mpi_p90,
           "centroid_spread": spread, "extreme_pixel_frac": extreme,
           "gt_iou": gt_iou, "gt_coverage": gt_cov, "verdict": verdict}
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("写出:", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
