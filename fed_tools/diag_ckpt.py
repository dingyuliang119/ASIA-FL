"""诊断一个 checkpoint：IoU 低到底是"没学会"、"判决点错位"，还是"掩膜极性反了"。

为什么需要它
------------
`IoU_fg` 是**在固定 0.5 判决点**上算的二值指标。同一套权重换一个阈值，
IoU 可以差 3–5 倍（mainA 的全局模型就是：recall 56%、precision 16%，
即"多报"，IoU 被压到 0.13，而图像级 AUC 反而升到 0.666）。
所以看到 IoU 低，不能直接判"主干坏了"——必须把阈值这一维拉开看。

用法（GPU 机上）
----------------
    # 预训练源：训练集抽样 vs 验证集（默认对比，最能区分"没学会"和"过拟合"）
    python fed_tools/diag_ckpt.py --ckpt runs_fed/canary_clean/pretrain.pth

    # 某个业务线的 test 分片（跨域口径）
    python fed_tools/diag_ckpt.py --ckpt runs_fed/mainB/global.pth --domain columbia

    # 只看验证集，不跑训练集（更快）
    python fed_tools/diag_ckpt.py --ckpt ... --split val --n-train 0

输出怎么读
----------
    AUC_pix     像素级 ROC-AUC，阈值无关。>=0.9 说明"排序是对的"，只是判决点错。
    IoU@0.5     现在的口径。
    IoU@best    扫出来的最优阈值上的 IoU，以及那个阈值。
    IoU@反极性   用 (1-p) 当预测的最优 IoU。若它明显更高 → 掩膜极性反了。
    train vs val 训练集抽样上的 IoU 若也很低 → 不是泛化问题，是优化/标签问题。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed import config as C          # noqa: E402
from fed import data as Da           # noqa: E402
from fed import origapi              # noqa: E402


def _collect(model, dataset, device, batch_size=8, max_images=0, num_workers=0):
    """跑一遍，返回 (logits[N,H,W] float32, gt[N,H,W] float32)，都在 CPU 上。"""
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                         num_workers=num_workers, drop_last=False)
    lg, gt = [], []
    n = 0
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
            lg.append(out.detach().float().cpu())
            gt.append((g > 0.5).float().cpu())
            n += int(out.shape[0])
            if max_images and n >= max_images:
                break
    if not lg:
        return None, None
    return torch.cat(lg), torch.cat(gt)


def _auc(score: np.ndarray, label: np.ndarray, max_n: int = 2_000_000, seed: int = 0):
    """像素级 ROC-AUC（秩公式，不依赖 sklearn）。像素太多时下采样，正负各半保留。"""
    s, y = score.ravel(), label.ravel().astype(bool)
    if s.size > max_n:
        rng = np.random.RandomState(seed)
        pos = np.flatnonzero(y)
        neg = np.flatnonzero(~y)
        k_pos = min(pos.size, max_n // 2)
        k_neg = min(neg.size, max_n // 2)
        idx = np.concatenate([rng.choice(pos, k_pos, replace=False),
                              rng.choice(neg, k_neg, replace=False)])
        s, y = s[idx], y[idx]
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(s.size, dtype=np.float64)
    ranks[order] = np.arange(1, s.size + 1, dtype=np.float64)
    # 并列秩取平均（否则 AUC 会被同一批 logits 的任意排序带偏）
    uniq, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if uniq.size < s.size:
        sums = np.zeros(uniq.size)
        np.add.at(sums, inv, ranks)
        ranks = (sums / cnt)[inv]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _sweep(prob: np.ndarray, gt01: np.ndarray, ths=None):
    """阈值扫描：返回每个阈值上的 IoU / precision / recall / pred_frac。"""
    ths = np.arange(0.05, 0.96, 0.05) if ths is None else np.asarray(ths)
    g = gt01.ravel() > 0.5
    out = []
    for t in ths:
        p = prob.ravel() > t
        tp = float((p & g).sum())
        fp = float((p & ~g).sum())
        fn = float((~p & g).sum())
        out.append({"t": float(t),
                    "iou": tp / max(1e-9, tp + fp + fn),
                    "prec": tp / max(1e-9, tp + fp),
                    "rec": tp / max(1e-9, tp + fn),
                    "pred": float(p.mean())})
    return out


def _report(tag, lg, gt, show_curve=False):
    if lg is None:
        print("  %s：没有样本，跳过" % tag)
        return None
    prob = torch.sigmoid(lg).numpy()
    g01 = gt.numpy()
    auc = _auc(prob, g01)
    curve = _sweep(prob, g01)
    gt_frac = float((g01 > 0.5).mean())
    # 退化阈值得排除：gt_frac 只有 6-8% 时，"全预测前景"也能拿到 IoU=gt_frac，
    # 不排除就会把 t=0.05（pred 100%）选成"最优"，得出荒谬的结论。
    cap = max(0.30, 20.0 * gt_frac)
    ok = [r for r in curve if 0.002 <= r["pred"] <= cap] or curve
    best = max(ok, key=lambda r: r["iou"])
    at50 = min(curve, key=lambda r: abs(r["t"] - 0.5))
    # 极性检查：把预测取反再扫一遍
    curve_inv = _sweep(1.0 - prob, g01)
    ok_inv = [r for r in curve_inv if 0.002 <= r["pred"] <= cap] or curve_inv
    best_inv = max(ok_inv, key=lambda r: r["iou"])
    n_img = int(lg.shape[0])

    # 逐图 IoU（用最优全局阈值），看是否被少数图拖死
    per = []
    for i in range(n_img):
        p = prob[i] > best["t"]
        g = g01[i] > 0.5
        tp = float((p & g).sum())
        per.append(tp / max(1e-9, tp + float((p & ~g).sum()) + float((~p & g).sum())))
    per = np.asarray(per)

    print("\n  [%s] n=%d 张  gt_frac=%.2f%%" % (tag, n_img, 100 * gt_frac))
    print("    AUC_pix   %.4f        soft_dice %.4f"
          % (auc, float(2 * (prob * g01).sum() / max(1e-9, prob.sum() + g01.sum()))))
    print("    IoU@0.50  %.4f   (pred %.2f%%, prec %.3f, rec %.3f)"
          % (at50["iou"], 100 * at50["pred"], at50["prec"], at50["rec"]))
    print("    IoU@best  %.4f   @thr=%.2f  (pred %.2f%%, prec %.3f, rec %.3f)"
          % (best["iou"], best["t"], 100 * best["pred"], best["prec"], best["rec"]))
    print("    基线      %s   ← 全预测前景的 IoU 恒等于 gt_frac，低于它等于没学到"
          % ("%.4f" % gt_frac))
    print("    逐图 IoU  中位 %.4f  p10 %.4f  p90 %.4f"
          % (float(np.median(per)), float(np.percentile(per, 10)),
             float(np.percentile(per, 90))))
    print("    极性对照  取反后最优 IoU %.4f%s"
          % (best_inv["iou"], "   ←!! 取反更好，掩膜极性可能反了"
             if best_inv["iou"] > best["iou"] + 0.05 else ""))
    if show_curve:
        print("    阈值曲线： " + "  ".join("%.2f:%.3f" % (r["t"], r["iou"]) for r in curve))
    return {"auc": auc, "iou50": at50["iou"], "iou_best": best["iou"],
            "thr": best["t"], "iou_inv": best_inv["iou"], "n": n_img, "base": gt_frac,
            "prec": best["prec"], "rec": best["rec"],
            # 逐图分布：判"留出集是不是泄漏进训练集"靠 median 与 train 比，
            # 靠 p10 看有没有一撮彻底失败的图（泄漏时 median≈train、p10 仍可能很低）
            "median_iou": float(np.median(per)), "p10_iou": float(np.percentile(per, 10)),
            "p90_iou": float(np.percentile(per, 90)),
            "prec50": at50["prec"], "rec50": at50["rec"], "pred50": at50["pred"]}


def _verdict(tr, va):
    """给一句能直接照着办事的结论。判定顺序：极性 → 有没学到 → 好坏 → 阈值 → 过拟合。"""
    print("\n" + "=" * 62)
    if va is None:
        print("没有验证集结果，无法判定。")
        return

    # ① 极性：取反明显更好，那就不是训练问题
    if va["iou_inv"] > va["iou_best"] + 0.05:
        print("结论：**掩膜极性反了**。预测取反后 IoU %.3f > %.3f。"
              % (va["iou_inv"], va["iou_best"]))
        print("      先查 KINDS[kind]['flip']；这一条会让模型学成\"互补掩膜\"，"
              "loss 照降、IoU 恒低。")
        return

    # ② 有没学到：跟"全预测前景"基线比，并用 AUC 交叉验证
    if va["iou_best"] <= va["base"] * 1.2 or va["auc"] < 0.62:
        print("结论：**基本没学到**。IoU@best %.3f 只有基线 %.3f 的 %.1f 倍，AUC %.3f。"
              % (va["iou_best"], va["base"],
                 va["iou_best"] / max(1e-9, va["base"]), va["auc"]))
        if tr is not None:
            print("      训练集抽样：IoU@best %.3f、AUC %.3f —— 训练侧同样没起来，"
                  % (tr["iou_best"], tr["auc"]))
            print("      所以既不是泛化也不是数据量，是训练本身没生效。")
        print("      依次查：① 预训练 lr 是否全程 2e-4 没衰减（已知偏差，已修）"
              " ② 掩膜与图是否对齐 ③ loss 是否真在反传 ④ 学习率/步数是否太小。")
        return

    # ③ 好：同域能到 0.7 以上，主干就是有效的
    if va["iou_best"] >= 0.7 and (tr is None or tr["iou_best"] >= 0.7):
        print("结论：**主干有效**。IoU@best %.3f（@thr %.2f）、AUC %.3f%s"
              % (va["iou_best"], va["thr"], va["auc"],
                 "，训练集 %.3f" % tr["iou_best"] if tr is not None else ""))
        if va["iou_best"] - va["iou50"] >= 0.10:
            print("      但 0.5 判决点上只有 %.3f → 判决点错位，别用 IoU@0.5 当成绩。"
                  % va["iou50"])
        return

    # ④ 排序对、判决点错
    if va["auc"] >= 0.85 and (va["iou_best"] - va["iou50"] >= 0.10):
        print("结论：**判决点错位，主干没坏**。AUC %.3f 说明排序是对的。" % va["auc"])
        print("      IoU@0.5 %.3f → IoU@%.2f %.3f（prec %.3f / rec %.3f）。"
              % (va["iou50"], va["thr"], va["iou_best"], va["prec"], va["rec"]))
        print("      改 eval.logit_threshold 或用重标阈值，主指标别只报 IoU@0.5。")
        return

    # ⑤ 训练集能、验证集不能
    if tr is not None and tr["iou_best"] >= 0.7 and va["iou_best"] <= tr["iou_best"] - 0.25:
        print("结论：**过拟合/域差距**。train %.3f vs val %.3f。主干能学，问题在数据量或域差异。"
              % (tr["iou_best"], va["iou_best"]))
        return

    print("结论：IoU@best %.3f、AUC %.3f —— \"能学但不够好\"。"
          % (va["iou_best"], va["auc"]))
    print("      先看 @thr %.2f 处的 prec/rec（%.3f / %.3f）判断是\"多报\"还是\"漏报\"。"
          % (va["thr"], va["prec"], va["rec"]))


def _load_state(path):
    """读 ckpt → (state_dict(去 module. 前缀), 是否带 module. 前缀)。"""
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict) and "model" in obj and not any(
            k.startswith("module.") or k.startswith(("i_net", "decoder")) for k in obj):
        obj = obj["model"]
    if not isinstance(obj, dict):
        raise SystemExit("ckpt 不是 state_dict：%s（%s）" % (path, type(obj)))
    dp = any(k.startswith("module.") for k in obj)
    return origapi.strip_prefix(obj), dp


def _resolve_use_ham(ckpt_path, state, dp_prefix, cfg_flag):
    """判断这份权重该按"有 ham"还是"无 ham"结构评估。返回 (flag, 依据)。

    为什么必须判：`remove_ham()` 只把 `HamBurger.ham` 换成 `nn.Identity()`，
    而 `ham_attn` 的 lower_bread / cheese / upper_bread 仍是它的兄弟模块 →
    **两种结构的 state_dict 键完全相同**（503 个、70.96M），load_state_dict
    两种都能 strict 过。判错了不报错，只是数字全废（差一个全局低秩重构）。

    判据只能靠"来源"，按可信度排序：
      ① `module.` 前缀 → 原 `train.py` 的 DataParallel 产物，原仓库从不摘 ham → True
      ② 同目录 summary.json 里 `recipe.use_ham`（fed 管线每次都会写）→ 按它
      ③ 都没有 → 用配置，并**显式警告**（此时只有文件名能担保）
    """
    if dp_prefix:
        return True, "ckpt 带 module. 前缀 → 原 train.py 产物（原仓库从不摘 ham）"
    summ = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "summary.json")
    if os.path.isfile(summ):
        try:
            with open(summ, encoding="utf-8") as f:
                doc = json.load(f)
            r = _find_use_ham(doc)          # recipe 在 top 或 pretrain 下，都找一遍
            if r is not None:
                return bool(r), "同目录 summary.json 的 recipe.use_ham=%s" % bool(r)
        except Exception:
            pass
    return bool(cfg_flag), "!! 无线索，沿用配置 model.use_ham=%s（判错则数字全废）" % bool(cfg_flag)


def _find_use_ham(node, depth=0):
    """在 summary.json 里递归找 recipe.use_ham（位置随版本变过，不写死层级）。"""
    if depth > 4 or not isinstance(node, dict):
        return None
    for v in node.values():
        if isinstance(v, dict):
            if "use_ham" in v and ("lr_strategy" in v or "batch_size" in v):
                return v["use_ham"]
            got = _find_use_ham(v, depth + 1)
            if got is not None:
                return got
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="checkpoint 定性诊断：没学会 / 阈值 / 极性")
    ap.add_argument("--config", default=None, help="默认项目根目录的 fed_config.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--domain", default=None,
                    help="给某个业务线名（如 columbia），改在该域 test 分片上诊断")
    ap.add_argument("--split", default="both", choices=["both", "train", "val"])
    ap.add_argument("--n-train", type=int, default=200, help="训练集抽样张数（0=不跑训练集）")
    ap.add_argument("--max-images", type=int, default=0, help="每个集合最多多少张（0=全量）")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--curve", action="store_true", help="打印整条阈值曲线")
    ap.add_argument("--use-ham", default="auto", choices=["auto", "on", "off"],
                    help="结构开关：auto=按 ckpt 来源判（推荐）；on/off 强制")
    ap.add_argument("--out", default=None, help="把三组数字写成 json（供 A/B 对比）")
    args = ap.parse_args(argv)

    cfg = C.load_config(args.config)
    img = int(C.get(cfg, "model.img_size", 256))

    state, dp = _load_state(args.ckpt)
    if args.use_ham == "auto":
        use_ham, why = _resolve_use_ham(args.ckpt, state, dp, C.use_ham())
    else:
        use_ham, why = (args.use_ham == "on"), "--use-ham 显式指定"
    print("checkpoint: %s" % args.ckpt)
    print("device    : %s" % args.device)
    print("[struct] use_ham=%s  ← %s" % (use_ham, why))
    if use_ham != bool(C.use_ham()):
        print("[struct] 与配置 model.use_ham=%s 不一致，已按上面的判断建网"
              % bool(C.use_ham()))

    model = origapi.build_model(use_ham=use_ham).to(args.device)
    model.load_state_dict(state)          # 键与结构都判过，这里 strict 才有意义

    tr_res = va_res = None

    if args.domain:
        doms = Da.build_domains(cfg, img, verbose=True)
        if args.domain not in doms:
            raise SystemExit("没有这个域：%s（可选 %s）" % (args.domain, list(doms)))
        d = doms[args.domain]
        if args.split in ("both", "train") and args.n_train:
            ds = torch.utils.data.Subset(d["train"], list(range(min(args.n_train, len(d["train"])))))
            tr_res = _report("train/%s" % args.domain, *_collect(
                model, ds, args.device, args.batch_size, args.max_images), args.curve)
        if args.split in ("both", "val"):
            va_res = _report("test/%s" % args.domain, *_collect(
                model, d["test"], args.device, args.batch_size, args.max_images), args.curve)
    else:
        ds, info = Da.build_pretrain(cfg, img, verbose=True)
        if args.split in ("both", "train") and args.n_train:
            # 训练集用的是 aug=True 的实例，诊断时必须关掉增强，否则指标不可比
            for sub in getattr(ds, "datasets", [ds]):
                sub.aug = False
            n = min(args.n_train, len(ds))
            tr_res = _report("pretrain-train(抽样 %d)" % n, *_collect(
                model, torch.utils.data.Subset(ds, list(range(n))),
                args.device, args.batch_size, args.max_images), args.curve)
        if args.split in ("both", "val"):
            vt = info.get("val_tampered") or info.get("val")
            if vt is None:
                print("  !! 配置里没有验证集")
            else:
                n_val = len(vt)
                if args.max_images:
                    vt = torch.utils.data.Subset(vt, list(range(min(args.max_images, n_val))))
                va_res = _report("pretrain-val(仅篡改)", *_collect(
                    model, vt, args.device, args.batch_size, 0), args.curve)

    _verdict(tr_res, va_res)
    if args.out:
        rec = {"ckpt": os.path.abspath(args.ckpt), "use_ham": bool(use_ham),
               "use_ham_why": why, "img_size": img, "config": args.config,
               "domain": args.domain, "split": args.split,
               "n_train_probe": args.n_train, "train": tr_res, "val": va_res}
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
        print("\n[json] %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
