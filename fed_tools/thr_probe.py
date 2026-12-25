#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""thr_probe.py —— 一次推理，扫遍所有判决阈值，回答"是阈值错了还是能力不够"。

为什么需要它
------------
CASIA2 全量（4979 张带掩膜）读数：真值 8.9%、预测 18.1%、覆盖 2.04x、IoU 0.2019。
反推交集 4.5% → 召回 50.6%、精度 24.9%。也就是说模型**确实定位到了一半的篡改区域**，
但输出面积是真值的两倍，多出来的部分全是 FP，把 IoU 压到 0.2。

问题是：这 2 倍超报，是"模型只能学到这么大的区域"，还是"0.5 这个判决点对平衡 BCE
训出来的输出偏低了"？两者要分开，因为处置完全不同：

  · 阈值问题 → 提判决点 or 温度校准 or 面积后处理，几行代码就能救回一大截
  · 能力问题 → 才需要动模型/loss/数据

判据就在这张表里：
  · 某个阈值处 IoU 明显高于 0.5 档，且命中率也上去 → 阈值问题
  · 所有阈值下 IoU 都压在 0.25 以内            → 能力问题
  · oracle（每图取最优阈值）远高于单阈值最优   → 阈值不可全局统一，需要逐图校准

同时按 GT 面积分桶，看是不是"只有大面积篡改能命中、小面积全被超报吃掉"——
743 张命中很可能就集中在大桶里。

用法
----
    python fed_tools/thr_probe.py \
        --ckpt runs_fed/canary_t200/pretrain.pth \
        --root data_dir/CASIA2 --kind casia2 \
        --out runs_fed/thr_casia.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F

from fed import data as Da
from fed import origapi


def _iou_terms(pred: np.ndarray, gt: np.ndarray):
    inter = float(np.logical_and(pred, gt).sum())
    union = float(np.logical_or(pred, gt).sum())
    return inter, union


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoint/Convnext_checkpoint/Convnext.pth")
    ap.add_argument("--root", default="", help="直接指数据目录，如 data_dir/CASIA2")
    ap.add_argument("--domain", default="nist16", help="走 fed_config 业务线时的名字")
    ap.add_argument("--split", default="all", choices=["all", "admit", "test"],
                    help="走 fed_config 时用哪个分片：all=整条业务线（旧行为）| admit | test。"
                         "要和各臂 summary.eval 对口径就用 test（同一批图、同样不做增强）")
    ap.add_argument("--kind", default="", help="配合 --root，默认取 --domain")
    ap.add_argument("--config", default=os.path.join(ROOT, "fed_config.yaml"))
    ap.add_argument("--max", type=int, default=0, help="最多多少张（0=全部）")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--thrs", default="0.20,0.30,0.40,0.50,0.55,0.60,0.622,0.65,0.70,0.75,0.80,0.85,0.90,0.95")
    ap.add_argument("--bins", default="0,0.01,0.05,0.15,1.01",
                    help="GT 面积分桶边界（占比），默认 0~1%% / 1~5%% / 5~15%% / 15%%+")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    thrs = [float(t) for t in a.thrs.split(",") if t.strip()]
    bins = [float(b) for b in a.bins.split(",") if b.strip()]

    if a.root:
        kind = a.kind or a.domain
        pairs, st = Da.scan_domain(a.root, "", kind, keep_missing=False)
        name = a.domain
        if a.split != "all":
            print("[thr] 注意：--root 模式没有 train/admit/test 划分，--split %s 按 all 处理" % a.split)
            a.split = "all"
    else:
        from fed import config as C
        cfg = C.load(a.config) if hasattr(C, "load") else C.load_config(a.config)
        dom = Da.build_domains(cfg, 256, verbose=False)
        if a.domain not in dom:
            raise SystemExit("业务线 %r 不存在，现有 %s" % (a.domain, sorted(dom)))
        d = dom[a.domain]
        if a.split == "all":
            pairs, st = d["pairs"], {}
        else:
            # 与 fed_train 的 eval 完全同一批图（同一 split、同样 aug=False、同样 256 裁剪）
            pairs, st = Da.subset(d["pairs"], d["split"][a.split]), {}
            print("[thr] 分片 = %s（%d/%d 张）" % (a.split, len(pairs), len(d["pairs"])))
        kind = a.domain
        name = a.domain
    if not pairs:
        raise SystemExit("扫不到样本：%s %s" % (a.root, st.get("error", "")))

    pairs = [(i, m) for i, m in pairs if m is not None]      # 只算带掩膜的
    if a.max and len(pairs) > a.max:
        idx = np.linspace(0, len(pairs) - 1, a.max).round().astype(int).tolist()
        pairs = [pairs[i] for i in idx]
    n = len(pairs)
    print("[thr] %s：%d 张（只含有掩膜的）| 设备 %s | 判决点 %s"
          % (name, n, a.device, [round(t, 3) for t in thrs]), flush=True)

    flip = bool(Da.KINDS.get(Da.normalize_kind(kind), {}).get("flip"))
    ds = Da.DomainDataset(pairs, crop_size=(256, 256), aug=False, flip=flip, tag=name)

    model = origapi.build_model()
    origapi.load_checkpoint(model, a.ckpt, map_location=a.device)
    model.to(a.device).eval()
    print("[thr] 权重 %s（flip=%s）" % (a.ckpt, flip), flush=True)

    # 累加器：每个阈值一组逐图 IoU；每个 (桶, 阈值) 一组
    per_thr = {t: {"iou": [], "inter": 0.0, "union": 0.0, "pred": 0.0, "gt": 0.0}
               for t in thrs}
    nb = len(bins) - 1
    per_bin = [[{"iou": [], "pred": 0.0, "gt": 0.0, "n": 0} for _ in thrs] for _ in range(nb)]
    oracle = []
    area_ratio = {t: [] for t in thrs}

    with torch.no_grad():
        for i in range(n):
            image, masks, _cls = ds[i]
            gt = masks[0]
            while gt.dim() > 2:
                gt = gt[0]
            gt_np = gt.numpy() > 0.5
            g = float(gt_np.mean())
            if g <= 0:
                continue

            x = image.unsqueeze(0).to(a.device)
            out = model(x)
            if out.dim() == 4:
                out = out[:, 0]
            if tuple(out.shape[-2:]) != tuple(gt_np.shape):
                out = F.interpolate(out.unsqueeze(1), size=tuple(gt_np.shape),
                                    mode="bilinear", align_corners=True)[:, 0]
            prob = torch.sigmoid(out[0].float().cpu()).numpy()

            bi = nb - 1
            for k in range(nb):
                if bins[k] <= g < bins[k + 1]:
                    bi = k
                    break
            else:
                bi = 0 if g < bins[0] else nb - 1

            best = (0.0, thrs[0])
            for j, t in enumerate(thrs):
                pred = prob > t
                inter, union = _iou_terms(pred, gt_np)
                v = inter / union if union > 0 else 0.0
                hw = float(pred.size)
                per_thr[t]["iou"].append(v)
                per_thr[t]["inter"] += inter / hw      # 全部换成"像素占比"，量纲一致
                per_thr[t]["union"] += union / hw
                per_thr[t]["pred"] += float(pred.mean())
                per_thr[t]["gt"] += g
                per_bin[bi][j]["iou"].append(v)
                per_bin[bi][j]["pred"] += float(pred.mean())
                per_bin[bi][j]["gt"] += g
                per_bin[bi][j]["n"] += 1
                area_ratio[t].append(float(pred.mean()) / max(1e-9, g))
                if v > best[0]:
                    best = (v, t)
            oracle.append(best[0])

            if (i + 1) % 200 == 0:
                print("  ... %d/%d" % (i + 1, n), flush=True)

    def summarize(d):
        v = np.array(d["iou"])
        p = d["pred"] / max(1e-9, d["gt"])          # 覆盖倍数（预测面积 / 真值面积）
        prec = d["inter"] / max(1e-9, d["pred"])    # 微平均：都基于像素占比
        rec = d["inter"] / max(1e-9, d["gt"])
        return {"n": len(v), "iou_mean": float(v.mean()), "iou_med": float(np.median(v)),
                "hit": float((v > 0.5).mean()), "cover": float(p),
                "prec": float(prec), "rec": float(rec),
                "pred_frac": float(d["pred"] / max(1, len(v)))}

    print("\n%-7s %-8s %-8s %-8s %-8s %-8s %-8s"
          % ("阈值", "预测面积", "覆盖", "精确率", "召回率", "IoU均值", "命中率"))
    rows = []
    for t in thrs:
        s = summarize(per_thr[t])
        rows.append(dict(thr=t, **s))
        print("%-7.3f %-8.4f %-8.2f %-8.3f %-8.3f %-8.4f %-8.3f"
              % (t, s["pred_frac"], s["cover"], s["prec"], s["rec"],
                 s["iou_mean"], s["hit"]))

    bi_best = max(range(len(thrs)), key=lambda j: rows[j]["iou_mean"])
    t_best = thrs[bi_best]
    print("\n>> 全量最优阈值 %.3f：IoU 均值 %.4f（0.5 档是 %.4f），命中率 %.3f，覆盖 %.2fx"
          % (t_best, rows[bi_best]["iou_mean"], rows[thrs.index(0.5)]["iou_mean"]
             if 0.5 in thrs else float("nan"), rows[bi_best]["hit"], rows[bi_best]["cover"]))
    print(">> oracle（每图自选阈值）IoU 均值 %.4f  → 与单阈值最优差 %.4f"
          % (float(np.mean(oracle)), float(np.mean(oracle)) - rows[bi_best]["iou_mean"]))

    print("\n按 GT 面积分桶（在最优阈值 %.3f 下）" % t_best)
    print("%-18s %-8s %-8s %-8s %-8s" % ("GT 面积区间", "张数", "GT面积", "IoU均值", "命中率"))
    bin_rows = []
    j = bi_best
    for k in range(nb):
        d = per_bin[k][j]
        if not d["iou"]:
            continue
        v = np.array(d["iou"])
        lo, hi = bins[k], bins[k + 1]
        lab = "%.0f%%~%s" % (lo * 100, "更大" if hi > 1 else "%.0f%%" % (hi * 100))
        bin_rows.append({"bin": lab, "n": d["n"],
                         "gt_area": d["gt"] / max(1, d["n"]),
                         "iou_mean": float(v.mean()), "hit": float((v > 0.5).mean())})
        print("%-18s %-8d %-8.4f %-8.4f %-8.3f"
              % (lab, d["n"], d["gt"] / max(1, d["n"]), v.mean(), (v > 0.5).mean()))

    res = {"domain": name, "split": a.split, "ckpt": a.ckpt, "n": n, "thrs": rows,
           "best_thr": t_best, "oracle_iou": float(np.mean(oracle)),
           "bins": bin_rows}
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("\n写出:", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
