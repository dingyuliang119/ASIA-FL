"""overfit_probe.py —— 「这套管线能不能把它背下来」的最小判决实验。

背景
----
CASIA2 全量训练集成绩 IoU 0.2019（4979 张里 4649 张训过，每张被喂约 200 遍）。
NIST16 只 564 张、每张 6 遍就到 0.96。两个数差 5 倍，但不该用"数据集难"解释——
一个 70M 参数的网，看同一批图 200 遍，只要标签和图像是对齐的，**理论上一定能背下来**。

所以把问题切成最小可判定的一格：**固定 24 张图，反复训到收敛，看能不能把 IoU 顶到 0.9 以上。**

- 能顶上 0.9   → 管线（配图 / 掩膜极性 / resize / 损失）都是对的，问题是"图一多就学不动"，
                 属于容量或优化问题，下一步该动 lr / loss / 数据配比，不该再查代码。
- 顶不上 0.5   → 连 24 张都记不住，说明喂进去的\"输入→标签\"这层关系本身有问题
                 （配错图、掩膜反了、resize 把目标弄没了……），必须先修管线。

用法（GPU 上 1~2 分钟；CPU 上约 6~9 s/step）
------------------------------------------
  # CASIA2 24 张
  python fed_tools/overfit_probe.py --kind casia2 --root data_dir/CASIA2 \
      --n 24 --passes 200 --device cuda

  # 容量阶梯：固定"每张图 200 遍"，只把 n 抬高，看 IoU 在哪一档塌
  #   n=24 (基准) → n=240 → n=1200
  python fed_tools/overfit_probe.py --kind casia2 --root data_dir/CASIA2 \
      --n 240 --passes 200 --eval-every 500 --device cuda

  # 对照：NIST16 同样 24 张（已知能到 0.96，用来证明脚本本身没毛病）
  python fed_tools/overfit_probe.py --kind nist16 --root G:/project/dataset/testdata/NIST16 \
      --n 24 --passes 200 --device cuda

  # 全量档（2026-12-08 加）：训练集直接顶到整份数据集，回答"是不是代码问题"
  #   --n 0          = 全量（种子打散后取全部）
  #   --keep-auth    = 把真图（空掩膜）也留在训练集里，与 fed_train 的 include_authentic 对齐
  #   --dump-per-image = 逐图 IoU/分类型表落盘，池化 IoU 掉下来时靠它定位坏样本
  python fed_tools/overfit_probe.py --kind casia2 --root data_dir/CASIA2 \
      --n 0 --keep-auth --passes 200 --lr 2e-5 --eval-every 2000 --device cuda \
      --dump-per-image runs_fed/overfit_full_v6_perimg.json \
      --out runs_fed/overfit_full_v6.json

  # 只打分（不训）：拿已经训好的权重，直接出"全量训练集逐图分布 + 分类型表"
  # 用途：判断 v6 的 0.67 是"每张都 0.67"还是"一撮 0.02 拖死平均"。2 分钟出结果。
  python fed_tools/overfit_probe.py --kind casia2 --root data_dir/CASIA2 \
      --n 0 --keep-auth --ckpt runs_fed/casia2_full_v6/pretrain.pth --device cuda \
      --dump-per-image runs_fed/v6_train_perimg.json --out runs_fed/v6_train_score.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed import config as C          # noqa: E402
from fed import data as Da          # noqa: E402
from fed import engine              # noqa: E402
from fed import metrics as M        # noqa: E402
from fed import origapi             # noqa: E402

# kind 默认掩膜极性：NIST16 白=未篡改，需要取反；CASIA2 白=篡改，不取反
DEFAULT_FLIP = {"nist16": True, "casia2": False, "casia": False,
                "columbia": False, "coverage": False, "imd2020": False}


def _img_type(path: str) -> str:
    """伪造类型标签：CASIA2 的 `Tp_D_CNN_...` 取前 3 段，其它数据集退化成父目录名。"""
    stem = os.path.splitext(os.path.basename(path))[0]
    toks = stem.split("_")
    if len(toks) >= 3 and toks[0].startswith("Tp"):
        return "_".join(toks[:3])
    return os.path.basename(os.path.dirname(path))


@torch.no_grad()
def _per_image(model, ds, device: str, batch_size: int):
    """逐图 tp/fp/fn + 池化 IoU。

    池化 IoU 是全局累加量，一个平均值盖住全部信息：0.67 既可能是"每张都 0.67"，
    也可能是"六成 0.95、四成 0.02"。全量档要判"是不是代码/数据问题"，必须看分布。
    """
    model.eval()
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False,
                                         num_workers=0, drop_last=False)
    rows, idx = [], 0
    thr_counts = {t: [0.0, 0.0, 0.0] for t in M.THR_GRID}
    for x, masks, _cls in loader:
        x = x.to(device)
        gt = masks[0].to(device).float()
        out = model(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        if out.dim() == 4:
            out = out.squeeze(1)
        if out.shape[-2:] != gt.shape[-2:]:
            out = torch.nn.functional.interpolate(
                out.unsqueeze(1), size=gt.shape[-2:], mode="bilinear",
                align_corners=True).squeeze(1)
        prob = torch.sigmoid(out)
        for b in range(out.shape[0]):
            p = prob[b] > 0.5
            g = gt[b] > 0.5
            tp = float((p & g).sum())
            fp = float((p & ~g).sum())
            fn = float((~p & g).sum())
            ipath, mpath = ds.pairs[idx]
            rows.append({"path": ipath, "mask": mpath, "type": _img_type(ipath),
                         "tp": tp, "fp": fp, "fn": fn,
                         "iou": (tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else None,
                         "gt_frac": float(g.float().mean()),
                         "pred_frac": float(p.float().mean())})
            idx += 1
        # 阈值扫描顺手累加（不再多跑一遍前向）：回答"多报"能不能靠抬判决点白拿回来
        gf = (gt > 0.5).reshape(-1)
        npos = float(gf.sum())
        pf = prob.reshape(-1)
        for t, c in thr_counts.items():
            pt = pf > t
            tp_t = float((pt & gf).sum())
            c[0] += tp_t
            c[1] += float(pt.sum()) - tp_t
            c[2] += npos - tp_t
    return rows, thr_counts


def _pooled(rows):
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    d = tp + fp + fn
    return (tp / d) if d > 0 else float("nan"), (tp / (tp + fp) if tp + fp > 0 else float("nan")), \
        (tp / (tp + fn) if tp + fn > 0 else float("nan"))


def _report_sweep(thr_counts, verbose: bool = True) -> dict:
    """全局阈值扫描：判决点从 0.5 抬上去能白捡多少 IoU。"""
    if not thr_counts:
        return {}
    cur = []
    for t, (tp, fp, fn) in sorted(thr_counts.items()):
        d = tp + fp + fn
        if d <= 0:
            continue
        cur.append({"thr": t, "iou": tp / d, "prec": tp / max(1e-9, tp + fp),
                    "rec": tp / max(1e-9, tp + fn), "pred": (tp + fp) / max(1e-9, d)})
    if not cur:
        return {}
    best = max(cur, key=lambda r: r["iou"])
    at50 = min(cur, key=lambda r: abs(r["thr"] - 0.5))
    if verbose:
        print("[overfit] 阈值扫描：@0.50 IoU %.4f → @%.2f IoU %.4f（+%.4f，P %.3f / R %.3f）"
              % (at50["iou"], best["thr"], best["iou"], best["iou"] - at50["iou"],
                 best["prec"], best["rec"]), flush=True)
    return {"iou_best": best["iou"], "thr_best": best["thr"], "iou_at50": at50["iou"],
            "gain": best["iou"] - at50["iou"], "prec_best": best["prec"],
            "rec_best": best["rec"], "curve": cur}


def _report_per_image(rows, verbose: bool = True) -> dict:
    """池化 + 分位数 + 按伪造类型分组。空掩膜图单列（只产 FP、永不产 TP）。"""
    has_gt = [r for r in rows if r["gt_frac"] > 0]
    empty = [r for r in rows if r["gt_frac"] <= 0]
    out = {}
    if has_gt:
        iou, prec, rec = _pooled(has_gt)
        vals = sorted(r["iou"] for r in has_gt if r["iou"] is not None)
        q = [vals[int((len(vals) - 1) * f)] for f in (0.1, 0.5, 0.9)] if vals else [0, 0, 0]
        out.update({"n_masked": len(has_gt), "iou_masked": iou, "precision_masked": prec,
                    "recall_masked": rec, "iou_p10": q[0], "iou_p50": q[1], "iou_p90": q[2],
                    "frac_iou_ge_0.9": sum(1 for v in vals if v >= 0.9) / max(1, len(vals)),
                    "frac_iou_le_0.1": sum(1 for v in vals if v <= 0.1) / max(1, len(vals))})
        if verbose:
            print("[overfit] 逐图（仅带掩膜 %d 张）：池化 IoU %.4f | P %.4f | R %.4f"
                  % (len(has_gt), iou, prec, rec), flush=True)
            print("[overfit]   IoU 分位 p10 %.4f / p50 %.4f / p90 %.4f | "
                  "≥0.90 占 %.1f%% | ≤0.10 占 %.1f%%"
                  % (q[0], q[1], q[2], 100 * out["frac_iou_ge_0.9"],
                     100 * out["frac_iou_le_0.1"]), flush=True)
        by = {}
        for r in has_gt:
            by.setdefault(r["type"], []).append(r)
        tab = []
        for k, rs in by.items():
            pi, _, _ = _pooled(rs)
            tab.append((pi, k, len(rs), sum(r["gt_frac"] for r in rs) / len(rs)))
        tab.sort()
        out["by_type"] = [{"type": k, "n": n, "iou": pi, "gt_frac": gf}
                          for pi, k, n, gf in tab]
        if verbose:
            print("[overfit] 按类型（池化 IoU 升序，最差在上）：", flush=True)
            for pi, k, n, gf in tab[:8]:
                print("[overfit]   %-12s n=%4d  池化IoU %.4f  掩膜占比 %.4f"
                      % (k, n, pi, gf), flush=True)
            if len(tab) > 8:
                print("[overfit]   ...（共 %d 类，全量见 --dump-per-image）" % len(tab), flush=True)
    if empty:
        fp_area = sum(r["pred_frac"] for r in empty) / len(empty)
        out.update({"n_empty": len(empty), "empty_pred_frac": fp_area})
        if verbose:
            print("[overfit] 空掩膜 %d 张：平均预测正例占比 %.4f（只产 FP，越接近 0 越好）"
                  % (len(empty), fp_area), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, help="数据形态：casia2 / nist16 / ...")
    ap.add_argument("--root", required=True, help="该域的数据目录（含图片与掩膜）")
    # 2026-12-14：必须能指定配置。`build_model()` 读的是 `C.head_cfg()` 这份**运行时**
    # 值，而本脚本原来不读 yaml —— 于是默认建成 head=legacy（43M 旧头）。换到 unet
    # 线之后，不加 --config 跑出来的每个数都是另一套结构的结果，而且日志里看不出来。
    ap.add_argument("--config", default="",
                    help="fed_config_*.yaml。给了才按 yaml 的解码头/dec_dim/refine 建网；"
                         "不给就用 fed/config.py 的默认值（head=legacy），日志会显式警告")
    ap.add_argument("--n", type=int, default=24,
                    help="固定几张图（默认 24，正好一个 batch）。**0 = 全量**"
                         "（即把'扩大训练集'这一档直接顶到整份数据集）")
    ap.add_argument("--keep-auth", action="store_true",
                    help="把真图（空掩膜）也留在训练集里，与 fed_train 的 "
                         "include_authentic=true 对齐。缺省剔除（只背'图→掩膜'这层关系）")
    ap.add_argument("--steps", type=int, default=400,
                    help="总优化步数（与 --passes 二选一；给了 --passes 则以它为准）")
    ap.add_argument("--passes", type=float, default=0.0,
                    help="按\"每张图被看多少遍\"给预算，自动折算成步数："
                         "steps = ceil(passes × n / batch)。"
                         "做容量阶梯时**必须用它**，否则 n 一变，过图遍数跟着变，"
                         "比出来的差异分不清是容量还是训练量")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--img", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lambda-dice", type=float, default=0.0,
                    help="与目标实验对齐：canary 用 0，boost 用 0.2")
    ap.add_argument("--dice-mode", default="pooled",
                    help="pooled = 原实现（batch 池化，真图上恒≈1 且梯度≈0）；"
                         "image = 逐图、空掩膜图不参与")
    ap.add_argument("--aug", action="store_true",
                    help="打开 8 向旋转翻转。默认关：背 24 张不需要增强，关掉更干净")
    ap.add_argument("--flip", dest="flip", action="store_true", default=None,
                    help="强制掩膜取反（NIST16 用）；缺省按 kind 自动")
    ap.add_argument("--no-flip", dest="flip", action="store_false")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=40)
    ap.add_argument("--eval-every", type=int, default=100, help="每多少步量一次 IoU")
    ap.add_argument("--ckpt", default="",
                    help="只打分模式：给一个 checkpoint 就跳过训练，直接出逐图/分类型诊断。"
                         "已有权重（如 v6 的 pretrain.pth）走这条 2 分钟出结果，"
                         "不用为了看分布再训一遍")
    ap.add_argument("--dump-per-image", default="",
                    help="结尾把逐图 IoU/覆盖率落盘（json）。全量档必带：池化 IoU 降下来时，"
                         "只有逐图分布能分清'整体都半会不会'还是'一撮图彻底废掉'")
    ap.add_argument("--out", default="", help="结果 JSON 落盘路径")
    ap.add_argument("--no-ham", dest="no_ham", action="store_true",
                    help="按 model.use_ham=false 建网（去掉 NMF Hamburger）。"
                         "本脚本不读 yaml，所以开关只能从这里给；"
                         "**权重是什么结构训练出来的，这里就必须同结构评估**，否则数字全废")
    a = ap.parse_args()

    if a.config:
        C.load_config(a.config)

    flip = a.flip if a.flip is not None else DEFAULT_FLIP.get(a.kind, False)
    dev = origapi.pick_device(a.device)

    pairs, st = Da.scan_domain(a.root, "", a.kind, keep_missing=False,
                              include_auth=bool(a.keep_auth))
    if not a.keep_auth:
        pairs = [(i, m) for (i, m) in pairs if m]
    pairs = list(pairs)
    if not pairs:
        raise SystemExit("没扫到带掩膜的样本：%s（st=%s）" % (a.root, st))

    rng = random.Random(a.seed)
    rng.shuffle(pairs)
    # --n 0 = 全量：这一档的意义不是"能不能背下来 24 张"，而是"同一个循环、
    # 同一份损失，把训练集换成整份数据集后还能不能背下来"。
    # 能背 → 代码没问题，v6 卡在 0.67 是优化/配比问题；
    # 背不动 → 要么容量/干扰，要么这份数据里有一撮样本的标签本身是坏的。
    n_take = len(pairs) if int(a.n) <= 0 else min(int(a.n), len(pairs))
    sub = pairs[: n_take]

    # 训练预算：--passes 优先，按"每张图看多少遍"折算步数
    if a.passes and a.passes > 0:
        a.steps = max(1, int(round(a.passes * len(sub) / max(1, a.batch))))
        budget = "%.0f 遍/张 → %d step" % (a.passes, a.steps)
    else:
        budget = "%d step ≈ %.0f 遍/张" % (a.steps,
                                          a.steps * a.batch / max(1, len(sub)))

    print("[overfit] kind=%s 源 %d 条 / 目录共 %d 条（真图 %d，缺掩膜 %d）；"
          "本次固定 %d 张%s  flip=%s  aug=%s  dice=%.2f"
          % (a.kind, len(pairs), st.get("n", 0), st.get("n_auth", 0),
             st.get("n_missing_mask", 0), len(sub),
             "（全量）" if int(a.n) <= 0 else "",
             flip, a.aug, a.lambda_dice), flush=True)
    print("[overfit] 预算 %s（batch %d，lr %.1e）%s"
          % (budget, a.batch, a.lr, "  ← --ckpt 给了，预算不生效" if a.ckpt else ""),
          flush=True)
    if len(sub) > 12:
        print("[overfit] 样本：%s ...（共 %d 张，种子打散后取前 %d）"
              % (", ".join(os.path.basename(p[0]) for p in sub[:6]), len(sub), len(sub)),
              flush=True)
    else:
        print("[overfit] 样本：" + ", ".join(os.path.basename(p[0]) for p in sub), flush=True)

    ds = Da.DomainDataset(sub, (a.img, a.img), aug=a.aug, flip=flip,
                          epoch_len=len(sub), seed=a.seed, tag="overfit")
    # 评估用同一批图、关增强（判定"记住没有"，不是"泛化没有"）
    ds_eval = Da.DomainDataset(sub, (a.img, a.img), aug=False, flip=flip,
                               epoch_len=len(sub), seed=a.seed, tag="overfit-eval")

    model = origapi.build_model(use_ham=None if not a.no_ham else False)
    _hc = C.head_cfg()
    print("[overfit] 网络：head=%s（dec_dim=%d, refine=%s）| %.2fM 参数 | use_ham=%s%s"
          % (_hc["kind"], _hc["dec_dim"], _hc["refine"],
             sum(p.numel() for p in model.parameters()) / 1e6,
             getattr(model, "_fed_use_ham", "?"),
             "" if a.config else
             "  ← !! 没有 --config：head 取默认值 legacy，**与 unet 线的权重不兼容**"),
          flush=True)
    if a.ckpt:
        origapi.load_checkpoint(model, a.ckpt, map_location=str(dev))
        model.to(dev)
        print("[overfit] 只打分模式：跳过训练，直接用 %s 对上面这批图做逐图诊断"
              % a.ckpt, flush=True)
    n_batch = max(1, (len(sub) + a.batch - 1) // a.batch)
    epochs = max(1, int(round(a.steps / n_batch)))

    hist, marks = [], []
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    t0 = time.time()
    done = 0
    while (not a.ckpt) and done < a.steps:
        k = min(a.eval_every, a.steps - done)
        res = engine.local_train(model, ds, epochs=max(1, -(-k // n_batch)),
                               lr_strategy=[a.lr], decay_step=10 ** 9,
                               batch_size=a.batch, num_workers=0, device=str(dev),
                               loss_scope="batch", lambda_dice=a.lambda_dice,
                               dice_mode=a.dice_mode,
                               optimizer=opt, verbose=False, log_every=0)
        done += k
        h = res.get("history") or []
        hist.extend(h)
        r = M.evaluate(model, ds_eval, device=str(dev), batch_size=a.batch,
                       num_workers=0, sweep_thr=True, with_img_metrics=False)
        mark = {"step": done, "train_loss": res.get("last_loss"),
                "iou_fg": r.get("iou_fg"), "iou_fg_best": r.get("iou_fg_best"),
                "thr_best": r.get("thr_best"), "pred_frac": r.get("pred_frac"),
                "gt_frac": r.get("gt_frac")}
        marks.append(mark)
        print("[overfit] step %4d | %5.1fs | iou_fg %.4f | best %.4f @%.2f | 覆盖 %.2fx"
              % (done, time.time() - t0, mark["iou_fg"] or 0,
                 mark["iou_fg_best"] or 0, mark["thr_best"] or 0,
                 (mark["pred_frac"] / max(1e-9, mark["gt_frac"]))), flush=True)

    last = marks[-1] if marks else {"iou_fg": None, "iou_fg_best": None}
    if not marks and not a.ckpt:
        raise SystemExit("一步都没跑（--steps/--passes 折算成 0 步）：调大预算再试")
    # 结尾的逐图诊断：全量档唯一能分清"整体半会不会"和"一撮图废掉"的证据
    per_img, per_img_sum, sweep_sum = [], {}, {}
    if a.ckpt or a.dump_per_image or len(sub) > 64:
        per_img, thr_counts = _per_image(model, ds_eval, str(dev), a.batch)
        per_img_sum = _report_per_image(per_img, verbose=True)
        sweep_sum = _report_sweep(thr_counts, verbose=True)
    # 判决优先用"仅带掩膜"的池化 IoU（真图只产 FP，会把尺子拉偏）
    iou_ref = per_img_sum.get("iou_masked", None)
    iou_ref = (last["iou_fg_best"] or 0) if (iou_ref is None or iou_ref != iou_ref) else iou_ref
    if a.ckpt:
        # 只打分模式：不问"能不能背"，只问"这批图的拟合是均匀的还是被一撮图拖死的"
        dead = per_img_sum.get("frac_iou_le_0.1")
        p90 = per_img_sum.get("iou_p90") or 0.0
        if dead is not None and dead > 0.20 and p90 >= 0.50:
            verdict = ("分布是双峰：%.0f%% 的图 IoU≤0.10，但 p90 已到 %.3f、池化 %.3f → "
                       "是一撮样本废掉，不是整体学不会。看上面按类型的表（和逐图明细），"
                       "IoU≈0 的那几类就是配图/掩膜有问题的那几类"
                       % (100 * dead, p90, iou_ref))
        elif iou_ref >= 0.85:
            verdict = "这批图基本都拟合了（池化 %.3f）→ 没有坏样本，问题在优化/泛化" % iou_ref
        else:
            verdict = ("分布是单峰、整体偏低（池化 %.3f，p90 %.3f，≤0.10 占 %.0f%%）→ "
                       "不是个别坏样本，是这一档优化/容量没吃下来"
                       % (iou_ref, p90, 100 * (dead or 0)))
    elif a.steps < 100:
        verdict = "样本不足：只跑了 %d 步，判决不作数（至少 100 步再看）" % a.steps
    elif iou_ref >= 0.90:
        verdict = ("PASS：%d 张全量也能背到 %.3f → 管线（配图/极性/resize/损失）没问题，"
                   "卡在 0.6x 是优化或数据配比问题，回去动 lr/批次/真图比例，别再查代码"
                   % (len(sub), iou_ref))
    elif iou_ref >= 0.50:
        verdict = ("HALF：全量只到 %.3f → 交叉验证通过（不是配图错），但'记不住'；"
                   "先看上面按类型的表，某几类 IoU≈0 就是那几类的掩膜/目标有问题" % iou_ref)
    else:
        verdict = "FAIL：连 %d 张都记不住（%.3f）→ 先查配图/掩膜极性/resize，别急着调超参" \
                  % (len(sub), iou_ref)
    print("[overfit] 判决：" + verdict, flush=True)

    out = {"kind": a.kind, "root": a.root, "n": len(sub), "steps": a.steps,
           "batch": a.batch, "passes_per_image": a.steps * a.batch / max(1, len(sub)),
           "flip": flip, "aug": a.aug, "lambda_dice": a.lambda_dice,
           "dice_mode": a.dice_mode, "keep_auth": bool(a.keep_auth),
           "lr": a.lr, "device": str(dev), "marks": marks, "ckpt": a.ckpt,
           "per_image_summary": per_img_sum, "sweep": sweep_sum, "verdict": verdict}
    if a.dump_per_image and per_img:
        os.makedirs(os.path.dirname(os.path.abspath(a.dump_per_image)), exist_ok=True)
        with open(a.dump_per_image, "w", encoding="utf-8") as f:
            json.dump(per_img, f, ensure_ascii=False)
        print("[overfit] 逐图明细已写入 " + a.dump_per_image, flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print("[overfit] 已写入 " + a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
