#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""severity_probe.py —— 量化"目标尺度不同，同样的定位误差会得到多不同的 IoU"。

背景：NIST16（564 张）训到 IoU 0.94，CASIA2（4649 张）训到 0.18。
两者评估图都是整图 resize 到 256 后算 IoU，但篡改面积差着量级。
本脚本不训练、不碰 GPU，只回答一个问题：

    若预测相对 GT 只有 δ 像素的平移误差（面积再放大 r 倍），
    在 256 分辨率下，NIST16 与 CASIA2 的中位 IoU 分别是多少？

如果 (a) 两个数据集的面积分布差数倍，且 (b) 让 CASIA2 中位 IoU 掉到 0.18
只需要很小的 δ，而同一个 δ 下 NIST16 仍 >0.9 —— 那么"同样四万步差 5 倍"
里相当大一块是**指标对目标尺度的敏感度**，而不是定位能力差 5 倍。

用法:
    python fed_tools/severity_probe.py                 # 默认抽样
    python fed_tools/severity_probe.py --casia-n 800 --out runs_fed/severity.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

NIST_DIR = os.environ.get("NIST16_DIR", r"G:/project/dataset/testdata/NIST16/mask")
CASIA_DIR = os.path.join(ROOT, "data_dir", "CASIA2", "mask")
SIZE = 256


def load_mask_256(path: str, invert: bool = False) -> np.ndarray:
    """invert=True 对应原代码对 NIST16 做的 `torch.abs(mask-1)`：
    NIST16 的 GT 里白是"未篡改"，黑才是篡改区域。极性搞反会让面积统计差 30 倍。"""
    a = Image.open(path).convert("L").resize((SIZE, SIZE), Image.NEAREST)
    arr = np.asarray(a)
    m = (arr <= 127) if invert else (arr > 127)
    return m


def shift_and_scale(m: np.ndarray, dy: int, dx: int, r: float = 1.0) -> np.ndarray:
    """先按面积比 r 膨胀/腐蚀（近似：以质心为中心缩放），再平移 (dy,dx)。"""
    out = m
    if abs(r - 1.0) > 1e-3:
        # 用最近邻缩放到 r 倍尺寸再贴回中心，得到近似面积缩放
        ys, xs = np.nonzero(m)
        if len(ys) == 0:
            return m
        cy, cx = ys.mean(), xs.mean()
        h = max(2, int(round(SIZE * r)))
        small = Image.fromarray((m * 255).astype(np.uint8)).resize((h, h), Image.NEAREST)
        tmp = np.zeros((SIZE, SIZE), dtype=np.uint8)
        arr = np.asarray(small)
        # 以质心为锚点贴回：缩放后质心也随比例移动
        ny = int(round(cy * r))
        nx = int(round(cx * r))
        y0 = int(round(cy)) - ny
        x0 = int(round(cx)) - nx
        # 计算源取块
        sy0 = max(0, -y0)
        sx0 = max(0, -x0)
        ty0 = max(0, y0)
        tx0 = max(0, x0)
        hh = min(h - sy0, SIZE - ty0)
        ww = min(h - sx0, SIZE - tx0)
        if hh > 0 and ww > 0:
            tmp[ty0:ty0 + hh, tx0:tx0 + ww] = arr[sy0:sy0 + hh, sx0:sx0 + ww]
        out = tmp > 127
    if dy or dx:
        s = np.zeros_like(out)
        ys0, ys1 = max(0, dy), SIZE + min(0, dy)
        xs0, xs1 = max(0, dx), SIZE + min(0, dx)
        s[ys0:ys1, xs0:xs1] = out[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
        out = s
    return out


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter) / float(union) if union else float("nan")


def collect(paths, n_sample, seed=0, invert=False):
    ms = []
    random.Random(seed).shuffle(paths)
    for p in paths[:n_sample]:
        m = load_mask_256(p, invert=invert)
        if m.sum() == 0:
            continue
        ms.append(m)
    return ms


def sweep(masks, deltas, ratios):
    rows = []
    for r in ratios:
        for d in deltas:
            vals = []
            for m in masks:
                p = shift_and_scale(m, d, d, r)
                v = iou(p, m)
                if v == v:
                    vals.append(v)
            rows.append({"r": r, "delta": d,
                         "iou_med": float(np.median(vals)) if vals else None,
                         "iou_p10": float(np.percentile(vals, 10)) if vals else None,
                         "iou_mean": float(np.mean(vals)) if vals else None})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--casia-n", type=int, default=600)
    ap.add_argument("--nist-n", type=int, default=400)
    ap.add_argument("--nist-no-invert", action="store_true",
                    help="NIST16 掩膜白=未篡改，默认取反；加此参数则不取反")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs_fed", "severity_probe.json"))
    a = ap.parse_args()

    nist = sorted(glob.glob(os.path.join(NIST_DIR, "*.png")))
    casia = sorted(p for p in glob.glob(os.path.join(CASIA_DIR, "*.png"))
                   if not p.endswith("_gt.png"))
    print("NIST16 mask %d / CASIA2 mask %d" % (len(nist), len(casia)))

    mn = collect(nist, a.nist_n, invert=not a.nist_no_invert)
    mc = collect(casia, a.casia_n)

    def stat(ms):
        f = np.array([m.mean() for m in ms])
        return {"n": len(ms), "area_med": float(np.median(f)),
                "area_mean": float(np.mean(f)), "area_p10": float(np.percentile(f, 10)),
                "area_p90": float(np.percentile(f, 90)),
                "area_px_med": float(np.median(f) * SIZE * SIZE)}

    sn, sc = stat(mn), stat(mc)
    print("\n面积占比（256x256 下）")
    for name, s in (("NIST16", sn), ("CASIA2", sc)):
        print("  %-7s n=%-4d 中位 %.4f (%.0f px) 均值 %.4f  p10 %.4f p90 %.4f"
              % (name, s["n"], s["area_med"], s["area_px_med"], s["area_mean"],
                 s["area_p10"], s["area_p90"]))
    print("  面积比 NIST16/CASIA2 = %.2fx" % (sn["area_med"] / max(1e-9, sc["area_med"])))

    deltas = [0, 2, 4, 6, 8, 12, 16, 24, 32]
    ratios = [1.0, 1.12]
    rn = sweep(mn, deltas, ratios)
    rc = sweep(mc, deltas, ratios)

    print("\n同样的 (面积放大 r, 平移 δ px) 下的中位 IoU")
    print("  r     δ      NIST16    CASIA2   比值")
    for x, y in zip(rn, rc):
        print("  %-5.2f %-4d   %-8.4f  %-8.4f %s"
              % (x["r"], x["delta"], x["iou_med"], y["iou_med"],
                 ("%.1fx" % (x["iou_med"] / y["iou_med"])) if y["iou_med"] else "-"))

    # 反解：CASIA2 中位 IoU 掉到 0.18 需要多大 δ；该 δ 下 NIST16 是多少
    target = 0.18
    cand = [y for y in rc if y["r"] == 1.0]
    d_at = None
    for i in range(1, len(cand)):
        if cand[i]["iou_med"] <= target <= cand[i - 1]["iou_med"]:
            d_at = cand[i]["delta"]
            break
    res = {"nist": sn, "casia": sc,
           "area_ratio": sn["area_med"] / max(1e-9, sc["area_med"]),
           "sweep_nist": rn, "sweep_casia": rc,
           "delta_at_iou018": d_at}
    if d_at is not None:
        n_at = [x for x in rn if x["r"] == 1.0 and x["delta"] == d_at]
        if n_at:
            res["nist_iou_at_same_delta"] = n_at[0]["iou_med"]
            print("\n>> CASIA2 中位 IoU 降到 %.2f 只需 δ≈%d px 平移；"
                  "同样 δ 下 NIST16 中位 IoU = %.4f"
                  % (target, d_at, n_at[0]["iou_med"]))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\n写出:", a.out)


if __name__ == "__main__":
    main()
