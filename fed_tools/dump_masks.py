"""把验证集的预测掩膜按**原仓库 `utils/utils.py::save_image` 的约定**落盘，并生成对照页。

为什么要这个工具
----------------
原 `train.validation(args.save_tag=True)` 会把每张验证图的二值预测写到::

    ./val_result/<data_label>_results/<stem>.png      # 0/255 单通道

于是"看 mask 变化"就是翻这几张 PNG。这套约定要保留 —— 只有这样，我这边跑出来的
图和 `val_result/NIST16_results/` 里的旧图才能**同名并排放**，肉眼直接对。

但只有预测掩膜是判不了对错的（不知道真值在哪、也不知道报多报少），所以这里额外产出
一个 `<domain>_masks_compare.html`：每行「原图 | 真值 | 模型A 预测 | 模型A 误差叠加
| 模型B 预测 | ...」，误差叠加里 红=多报(FP)、绿=漏报(FN)、白=命中(TP)。

用法
----
    # 单个权重：默认写到 ./val_result/<domain>_results/，与你的旧图同名
    # （**会覆盖同名文件**，想留原图就加 --tag mine → val_result/mine/NIST16_results/）
    python fed_tools/dump_masks.py --ckpt runs_fed/canary_v2/pretrain.pth \
        --domain nist16 --tag mine --max-images 20

    # 两个 epoch 对比：各自一个标签，同一张对照页并排
    python fed_tools/dump_masks.py \
        --ckpt checkpoint/Convnext_checkpoint/Convnext_40.pth  --label ep40 \
        --ckpt checkpoint/Convnext_checkpoint/Convnext_800.pth --label ep800 \
        --domain nist16 --max-images 16

    # 两套已经落盘的掩膜互相比（你的 val_result vs 我的），只比同名 stem
    python fed_tools/dump_masks.py --diff-dirs val_result/NIST16_results \
        val_result/mine/NIST16_results --domain nist16 \
        --label 原train.py --label fed

    # 数据不在 fed_config 的业务线表里，就直接指目录
    python fed_tools/dump_masks.py --ckpt ... --domain casia --root data_dir/CASIA2 --kind casia
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed import config as C          # noqa: E402
from fed import data as Da           # noqa: E402
from fed import origapi              # noqa: E402


# ------------------------------------------------------------------ 读写
def _u8(a: np.ndarray) -> np.ndarray:
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(_u8(arr) if arr.dtype != np.uint8 else arr).save(buf, format="PNG")
    return buf.getvalue()


def _b64(arr: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_bytes(arr)).decode()


def _overlay(img_u8: np.ndarray, gt: np.ndarray, pr: np.ndarray) -> np.ndarray:
    """红=多报(FP)、绿=漏报(FN)、白=命中(TP)，压在原图上。"""
    out = img_u8.astype(np.float32).copy() * 0.45
    tp = (pr > 0.5) & (gt > 0.5)
    fp = (pr > 0.5) & (gt <= 0.5)
    fn = (pr <= 0.5) & (gt > 0.5)
    out[fp] = [255, 40, 40]
    out[fn] = [40, 220, 90]
    out[tp] = [255, 255, 255]
    return np.clip(out, 0, 255).astype(np.uint8)


def _iou(gt: np.ndarray, pr: np.ndarray) -> Dict[str, float]:
    g, p = gt > 0.5, pr > 0.5
    tp = float((g & p).sum())
    fp = float((~g & p).sum())
    fn = float((g & ~p).sum())
    return {"iou": tp / max(1e-9, tp + fp + fn),
            "prec": tp / max(1e-9, tp + fp),
            "rec": tp / max(1e-9, tp + fn),
            "gt": float(g.mean()), "pred": float(p.mean())}


# ------------------------------------------------------------------ 推理
@torch.no_grad()
def _predict(model, image: torch.Tensor, size, device, mode: str = "prob") -> torch.Tensor:
    model.eval()
    x = image.unsqueeze(0).to(device)
    prob = model(x)
    if prob.dim() == 4:                       # (B,1,H,W) → (B,H,W)
        prob = prob[:, 0]
    # 与原 `validation()` 一致：先上采样到真值尺寸，再判决
    if tuple(prob.shape[-2:]) != tuple(size):
        prob = F.interpolate(prob.unsqueeze(1), size=tuple(size),
                             mode="bilinear", align_corners=True)[:, 0]
    prob = prob[0].float().cpu()
    # 模型输出的是 **logits**（实测范围 ±1），不是概率。两种判决口径：
    #   prob（默认）= sigmoid 后取 0.5，与 fed/metrics.py 的训练日志同口径；
    #   raw        = 直接对模型输出取 0.5，**这才是原 train.py 的字面行为**
    #                （`binary_mask1[pred_mask > 0.5] = 1`，等价于概率 0.62）。
    # 两者在同一批图上能差好几倍面积，比较时必须说清用的是哪一种。
    return torch.sigmoid(prob) if mode == "prob" else prob


def _load(model, path: str, device):
    origapi.load_checkpoint(model, path, map_location=device)


def _resolve_domain(cfg, args, img):
    """返回 (pairs, flip, split)。给了 --root 就直读，否则走 fed_config 的业务线表。"""
    if args.root:
        kind = args.kind or args.domain
        pairs, st = Da.scan_domain(args.root, "", kind,
                                   keep_missing=bool(args.allow_missing_mask))
        if not pairs:
            raise SystemExit("扫不到可用配对：%s（%s）\n  %s"
                             % (args.root, st.get("error", ""),
                                "缺掩膜示例：" + str(st.get("missing_examples", [])[:3])))
        return pairs, bool(Da.KINDS[kind].get("flip")), None
    dom = Da.build_domains(cfg, img, verbose=False)
    if args.domain in dom:
        d = dom[args.domain]
        return d["pairs"], bool(d["flip"]), d["split"]
    raise SystemExit(
        "fed_config 里没有业务线 %r（当前只有 %s）。\n"
        "  想直接指目录：--root data_dir/NIST16 --kind nist16"
        % (args.domain, sorted(dom)))


# ------------------------------------------------------------------ 主流程
def _read_mask_png(path: str) -> np.ndarray:
    a = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return (a > 0.5).astype(np.float32)


def _diff_mode(args) -> int:
    """不推理，只比两套已经落盘的掩膜（例如 你的 val_result vs 我这边的输出）。"""
    a_dir, b_dir = [os.path.abspath(d) for d in args.diff_dirs]
    for d in (a_dir, b_dir):
        if not os.path.isdir(d):
            raise SystemExit("目录不存在：%s" % d)
    name_a = args.label[0] if args.label else "A"
    name_b = args.label[1] if args.label and len(args.label) > 1 else "B"

    def _list(d):
        return {os.path.splitext(f)[0]: os.path.join(d, f) for f in os.listdir(d)
                if f.lower().endswith(".png")}

    A, B = _list(a_dir), _list(b_dir)
    stems = sorted(set(A) & set(B))
    print("[diff] %s：%d 张 | %s：%d 张 | 同名 %d 张"
          % (name_a, len(A), name_b, len(B), len(stems)), flush=True)
    if not stems:
        print("  没有同名文件。原脚本的命名是 `<stem>.png`；检查两边是否同一批验证图。")
        return 1

    rows, ious, ra, rb = [], [], [], []
    for s in stems:
        ma, mb = _read_mask_png(A[s]), _read_mask_png(B[s])
        if ma.shape != mb.shape:
            print("  !! %s 尺寸不同 %s vs %s，跳过" % (s, ma.shape, mb.shape))
            continue
        tp = float(((ma > 0.5) & (mb > 0.5)).sum())
        fa = float(((ma > 0.5) & (mb <= 0.5)).sum())
        fb = float(((ma <= 0.5) & (mb > 0.5)).sum())
        iou = tp / max(1e-9, tp + fa + fb)
        ious.append(iou)
        ra.append(float(ma.mean()))
        rb.append(float(mb.mean()))
        rows.append({"stem": s, "a": ma, "b": mb, "iou": iou,
                     "d": float((ma != mb).mean())})
        print("  %-30s IoU(%s,%s) %.3f | 面积 %s %.3f vs %s %.3f | 不一致 %.1f%%"
              % (s, name_a, name_b, iou, name_a, ma.mean(), name_b, mb.mean(),
                 100 * rows[-1]["d"]), flush=True)

    print("\n[汇总] n=%d  IoU(%s,%s) 均值 %.4f | %s 面积 %.1f%% vs %s 面积 %.1f%%"
          % (len(rows), name_a, name_b, float(np.mean(ious)), name_a,
             100 * float(np.mean(ra)), name_b, 100 * float(np.mean(rb))))
    print("  两张掩膜完全一致的比例：%.1f%%"
          % (100 * float(np.mean([1 - r["d"] for r in rows]))))

    if args.html and rows:
        os.makedirs(args.out or ".", exist_ok=True)
        path = os.path.join(args.out, "%s_masks_diff.html" % args.domain)
        _write_diff_html(path, args.domain, rows, name_a, name_b)
        print("\n[对照页] %s" % os.path.abspath(path), flush=True)
    return 0


def _write_diff_html(path, domain, rows, name_a, name_b):
    body = []
    for r in rows:
        out = np.zeros(r["a"].shape + (3,), dtype=np.uint8)
        both = (r["a"] > 0.5) & (r["b"] > 0.5)
        only_a = (r["a"] > 0.5) & (r["b"] <= 0.5)
        only_b = (r["a"] <= 0.5) & (r["b"] > 0.5)
        out[both] = [255, 255, 255]
        out[only_a] = [255, 60, 60]
        out[only_b] = [60, 200, 255]
        body.append(
            '<tr><td class="n">%s<br><span class="s">IoU %.3f<br>不一致 %.1f%%</span></td>'
            '<td><img src="%s"></td><td><img src="%s"></td><td><img src="%s"></td></tr>'
            % (r["stem"], r["iou"], 100 * r["d"], _b64(r["a"]), _b64(r["b"]), _b64(out)))
    html = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<title>%s 两套掩膜对照</title>
<style>
 body{margin:24px;background:#0f1115;color:#e6e8ee;font:14px/1.6 -apple-system,"Segoe UI",sans-serif}
 h1{font-size:18px;margin:0 0 6px} p{color:#9aa3b2;margin:0 0 16px}
 table{border-collapse:collapse} th{position:sticky;top:0;background:#171a21;padding:8px 10px;
 font-weight:600;font-size:12px;color:#c8cfdb;border-bottom:1px solid #2a2f3a;text-align:left}
 td{padding:6px 10px;border-bottom:1px solid #1d212a;vertical-align:top}
 td.n{font-size:12px;color:#c8cfdb;white-space:nowrap} .s{color:#8a93a3;font-size:11px}
 img{width:170px;image-rendering:pixelated;border-radius:4px;display:block}
 .k{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 12px}
</style>
<h1>%s：%s 与 %s 的掩膜差异</h1>
<p>第三列：<b>白</b>=两者都报，<span style="color:#ff3c3c">红</span>=只有 %s 报，
<span style="color:#3cc8ff">蓝</span>=只有 %s 报。面积与 IoU 见表内。</p>
<table><thead><tr><th>样本</th><th>%s</th><th>%s</th><th>差异</th></tr></thead>
<tbody>%s</tbody></table></html>""" % (domain, domain, name_a, name_b, name_a, name_b,
                                       name_a, name_b, "\n".join(body))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=None,
                    help="权重路径，可重复（配 --label 做多模型对比）")
    ap.add_argument("--label", action="append", default=None,
                    help="每个权重的标签，可重复；默认取权重的上级目录名")
    ap.add_argument("--domain", default="nist16",
                    choices=["nist16", "casia", "columbia", "coverage", "dso", "imd2020"],
                    help="要落盘哪条业务线（原 save_image 的 data_label）")
    ap.add_argument("--split", default="all", choices=["all", "train", "admit", "test"],
                    help="all = 原 ValNIST16 的整份清单；其余按 build_domains 的三分")
    ap.add_argument("--out", default="val_result", help="与原脚本一致的根目录")
    ap.add_argument("--tag", default="", help="非空则写到 <out>/<tag>/<domain>_results/")
    ap.add_argument("--max-images", type=int, default=16, help="0 = 全量")
    ap.add_argument("--thr", type=float, default=0.5, help="判决点，默认 0.5")
    ap.add_argument("--mode", default="prob", choices=["prob", "raw"],
                    help="prob=sigmoid 后取阈值（与 fed 日志同口径）；"
                         "raw=直接对模型输出取阈值（= 原 train.py 的字面行为）")
    ap.add_argument("--html", dest="html", action="store_true", default=True)
    ap.add_argument("--no-html", dest="html", action="store_false")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--config", default=None)
    ap.add_argument("--root", default="",
                    help="直接指定该域目录（如 data_dir/NIST16），绕过 fed_config 的业务线列表")
    ap.add_argument("--allow-missing-mask", action="store_true",
                    help="没有掩膜也照跑（只看预测，不算 IoU）；本地 NIST16 就只有图没有 mask")
    ap.add_argument("--kind", default="", help="配合 --root：目录形态，默认取 --domain")
    ap.add_argument("--diff-dirs", nargs=2, default=None, metavar=("A", "B"),
                    help="不再推理，只把两套已落盘的掩膜目录并排对照（同名 stem 才比）")
    args = ap.parse_args(argv)

    if args.diff_dirs:
        return _diff_mode(args)
    if not args.ckpt:
        raise SystemExit("要么给 --ckpt，要么用 --diff-dirs A B 对照两套已落盘的掩膜")

    labels = list(args.label or [])
    if labels and len(labels) != len(args.ckpt):
        raise SystemExit("--label 个数必须与 --ckpt 相同")
    if not labels:
        labels = [os.path.basename(os.path.dirname(os.path.abspath(p))) or "model"
                  for p in args.ckpt]

    cfg = C.load_config(args.config)
    img = int(C.get(cfg, "project.img_size", 256))
    pairs, flip, split = _resolve_domain(cfg, args, img)
    if args.split != "all":
        if split is None:
            raise SystemExit("--root 直读时没有 train/admit/test 三分，请用 --split all")
        pairs = [pairs[i] for i in split[args.split]]
    if args.max_images:
        # 等距取样：比取前 N 张更能覆盖整个清单（原 stride 切分也是这个思路）
        n = min(int(args.max_images), len(pairs))
        idx = np.linspace(0, len(pairs) - 1, n).round().astype(int).tolist()
        pairs = [pairs[i] for i in idx]

    ds = Da.DomainDataset(pairs, crop_size=(img, img), aug=False,
                          flip=bool(flip), tag=args.domain)
    print("[dump] %s：%d 张（split=%s，翻转=%s，判决点 %.2f，口径=%s）→ %s"
          % (args.domain, len(ds), args.split, "是" if flip else "否",
             args.thr, "概率" if args.mode == "prob" else "模型原始输出", args.device),
          flush=True)
    if not len(ds):
        raise SystemExit("没有样本可落盘：检查数据根与清单")

    if args.tag:
        root = os.path.join(args.out, args.tag, "%s_results" % args.domain)
    else:
        root = os.path.join(args.out, "%s_results" % args.domain)
    os.makedirs(root, exist_ok=True)
    print("[dump] 掩膜落盘目录：%s（文件名 = 原图 stem + .png）" % root, flush=True)

    models = []
    for p in args.ckpt:
        m = origapi.build_model()
        _load(m, p, args.device)
        m.to(args.device).eval()
        models.append(m)

    rows = []
    for i in range(len(ds)):
        image, masks, _cls = ds[i]
        has_gt = pairs[i][1] is not None
        m0 = masks[0]
        while m0.dim() > 2:            # 有的实现给 (1,H,W)，有的给 (H,W)
            m0 = m0[0]
        gt = m0.numpy().astype(np.float32) if has_gt else None
        img_u8 = (image.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
        stem = os.path.splitext(os.path.basename(pairs[i][0]))[0]
        rec = {"stem": stem, "img": img_u8, "gt": gt, "pred": {}, "prob": {}, "stat": {}}
        ref = gt if has_gt else np.zeros(image.shape[1:], np.float32)
        for lab, m in zip(labels, models):
            prob = _predict(m, image, ref.shape, args.device, args.mode).numpy()
            pred = (prob > args.thr).astype(np.float32)
            rec["pred"][lab] = pred
            rec["prob"][lab] = prob
            rec["stat"][lab] = _iou(gt, pred) if has_gt else {"pred": float(pred.mean())}
            if len(models) == 1 or lab == labels[0]:
                # 原脚本的落盘格式：0/255 单通道，同名可覆盖
                Image.fromarray(_u8(pred), mode="L").save(
                    os.path.join(root, "%s.png" % stem))
        rows.append(rec)
        if len(models) > 1:
            for lab in labels[1:]:
                d = os.path.join(args.out, lab, "%s_results" % args.domain)
                os.makedirs(d, exist_ok=True)
                Image.fromarray(_u8(rec["pred"][lab]), mode="L").save(
                    os.path.join(d, "%s.png" % stem))
        if has_gt:
            print("  %-28s gt %.3f | %s" % (
                stem, rec["stat"][labels[0]]["gt"],
                "  ".join("%s: pred %.3f IoU %.3f" % (lab, rec["stat"][lab]["pred"],
                                                      rec["stat"][lab]["iou"])
                          for lab in labels)), flush=True)
        else:
            print("  %-28s gt  --  | %s" % (
                stem, "  ".join("%s: pred %.3f" % (lab, rec["stat"][lab]["pred"])
                                for lab in labels)), flush=True)

    # ---- 汇总：这一批的 IoU / 覆盖率，与原日志同一口径
    any_gt = any(r["gt"] is not None for r in rows)
    print("\n[汇总] %s  n=%d%s" % (args.domain, len(rows), "" if any_gt else "（无掩膜，只统计预测面积）"))
    for lab in labels:
        pd = float(np.mean([r["stat"][lab]["pred"] for r in rows]))
        if not any_gt:
            print("  %-10s 预测面积 %.1f%%" % (lab, 100 * pd))
            continue
        iou = float(np.mean([r["stat"][lab]["iou"] for r in rows if r["gt"] is not None]))
        gt = float(np.mean([r["stat"][lab]["gt"] for r in rows if r["gt"] is not None]))
        print("  %-10s IoU %.4f | 真值 %.1f%% 预测 %.1f%% 覆盖 %.2fx | 命中 %d/%d 张 IoU>0.5"
              % (lab, iou, 100 * gt, 100 * pd, pd / max(1e-9, gt),
                 sum(1 for r in rows if r["gt"] is not None and r["stat"][lab]["iou"] > 0.5),
                 sum(1 for r in rows if r["gt"] is not None)))

    if args.html and rows:
        path = os.path.join(args.out, "%s_masks_compare.html" % args.domain)
        _write_html(path, args.domain, rows, labels, args.thr)
        print("\n[对照页] %s" % path, flush=True)
    return 0


def _heat(p: np.ndarray) -> np.ndarray:
    """概率热力：蓝(0) → 青 → 黄 → 红(1)。没有真值时用来看"哪里被报了"。"""
    p = np.clip(p, 0.0, 1.0)[..., None]
    stops = np.array([[20, 30, 90], [0, 170, 200], [250, 210, 60], [235, 40, 40]], np.float32)
    t = p * (len(stops) - 1)
    i0 = np.clip(np.floor(t).astype(int), 0, len(stops) - 2)
    f = t - i0
    lo = np.take(stops, i0[..., 0], axis=0)
    hi = np.take(stops, i0[..., 0] + 1, axis=0)
    return (lo * (1 - f) + hi * f).astype(np.uint8)


def _write_html(path, domain, rows, labels, thr):
    any_gt = any(r["gt"] is not None for r in rows)
    head = ["原图"] + (["真值(GT)"] if any_gt else [])
    for lab in labels:
        head += ["%s 预测" % lab, ("%s 误差" % lab) if any_gt else ("%s 概率" % lab)]
    th = "".join("<th>%s</th>" % h for h in head)
    body = []
    for r in rows:
        tds = ['<td><img src="%s"></td>' % _b64(r["img"])]
        if any_gt:
            tds.append('<td><img src="%s"></td>'
                       % _b64(r["gt"] if r["gt"] is not None
                              else np.zeros(r["img"].shape[:2], np.float32)))
        for lab in labels:
            tds.append('<td><img src="%s"></td>' % _b64(r["pred"][lab]))
            if any_gt:
                tds.append('<td><img src="%s"></td>'
                           % _b64(_overlay(r["img"], r["gt"], r["pred"][lab])
                                  if r["gt"] is not None else np.zeros_like(r["img"])))
            else:
                tds.append('<td><img src="%s"></td>' % _b64(_heat(r["prob"][lab])))
        if any_gt:
            stat = " ".join("%s IoU %.3f / P %.3f / R %.3f" % (
                lab, r["stat"][lab]["iou"], r["stat"][lab]["prec"], r["stat"][lab]["rec"])
                for lab in labels if r["gt"] is not None)
        else:
            stat = " ".join("%s 面积 %.3f" % (lab, r["stat"][lab]["pred"]) for lab in labels)
        body.append('<tr><td class="n">%s<br><span class="s">%s</span></td>%s</tr>'
                    % (r["stem"], stat, "".join(tds)))
    legend = ('<div class="lg">图例<span class="k" style="background:#ff2828"></span>多报'
              '<span class="k" style="background:#28dc5a"></span>漏报'
              '<span class="k" style="background:#fff"></span>命中</div>') if any_gt else (
              '<div class="lg">无掩膜：第二列是概率热力（蓝 0 → 红 1），'
              '用来看预测落在哪里、面积有多大。</div>')
    html = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<title>%s 掩膜对照</title>
<style>
 body{margin:24px;background:#0f1115;color:#e6e8ee;font:14px/1.6 -apple-system,"Segoe UI",sans-serif}
 h1{font-size:18px;margin:0 0 6px} p{color:#9aa3b2;margin:0 0 18px}
 table{border-collapse:collapse} th{position:sticky;top:0;background:#171a21;padding:8px 10px;
 font-weight:600;font-size:12px;color:#c8cfdb;border-bottom:1px solid #2a2f3a;text-align:left}
 td{padding:6px 10px;vertical-align:top;border-bottom:1px solid #1d212a}
 td.n{font-size:12px;color:#c8cfdb;white-space:nowrap} .s{color:#8a93a3;font-size:11px}
 img{width:150px;image-rendering:pixelated;border-radius:4px;display:block}
 .lg{margin:10px 0 18px;font-size:12px;color:#9aa3b2}
 .k{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 12px}
</style>
<h1>%s：预测掩膜对照（判决点 %.2f）</h1>
<p>每张图 150px 显示；「误差」列 红=多报(FP) 绿=漏报(FN) 白=命中(TP)。</p>
%s
<table><thead><tr><th>样本</th>%s</tr></thead><tbody>%s</tbody></table>
</html>""" % (domain, domain, thr, legend, th, "\n".join(body))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    raise SystemExit(main())
