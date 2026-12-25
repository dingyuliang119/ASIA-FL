"""评估：像素级 + 逐图级，两套口径都保留并标注来源。

口径一：像素级（= 原 train.py:249-254 的 `current_score`）
    correct / total，pred 由 `pred > 0.5` 二值化。
    ⚠️ 原脚本把 **logits** 直接和 0.5 比（等价 sigmoid>0.62）。想完全复刻就设
    `eval.logit_threshold: true`；默认走 sigmoid>0.5（更符合直觉，便于和常见论文比）。

口径二：逐图级（= 原 test_Convnext_HR.py:125-138）
    F1：macro-F1，且把预测整体取反后再算一次，取两次里大的那个（原作者用来
        消除"掩膜极性"的影响）。
    AUC：在 **二值** 预测上算（原代码 `pred_mask_score = binary_mask1`，loss_type='ce'
        分支），再取 max(auc, 1-auc)。
    这里额外给一个 `img_auc_soft`：在 sigmoid 概率上算的 AUC，诊断用（二值 AUC
    在预测几乎全 0/全 1 时信息量很低，做曲线会很难看）。

BCE 有两个，别混用
------------------
`bce`     未加权，等价原 `train.py:249-254` 的口径。背景占 90% 时"全预测背景"也能让它变小，
          所以**不能**拿它判能力，也不能拿它做准入/选模（会把退化误判成进步）。
`bce_bal` 逐图套 `mask_balance`（与训练同权重）后平均。图内无正像素时权重全 1，
          退化为普通 BCE —— 与 `train.py:114` 的分支一致。准入与选模默认用它。

判决点（阈值）为什么要单独扫
----------------------------
训练目标是**平衡 BCE**（正负像素各占 0.5 的权重），它把输出概率往"平衡先验"（≈0.5）
拉，所以最小化它的模型在 `sigmoid>0.5` 处天然**超报**：CASIA2 上 gt 占 12%，实测
pred_frac 却到 18~26%（cover 1.5~2.2 倍），IoU 被 FP 直接压住。这不是"没学会"，
是"判决点不在 0.5"。

`evaluate(..., sweep_thr=True)` 会在同一批前向上扫一遍阈值，额外给出
`iou_fg_best / thr_best / precision_best / recall_best / pred_frac_best`。
注意区分两件事：
  · `iou_fg`（阈值 0.5）  = 部署口径，模型 + 固定判决点
  · `iou_fg_best`（扫出来的）= 能力上限，**不能当成绩报**，但能一眼分清
    "模型不行"（best 也低）与"判决点错位"（best 高、0.5 处低）。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .losses import mask_balance

try:
    from sklearn.metrics import f1_score as _sk_f1
    from sklearn.metrics import roc_auc_score as _sk_auc
    _HAS_SK = True
except Exception:                                    # pragma: no cover
    _HAS_SK = False


# --------------------------------------------------------------------- AUC
def _auc_rank(y: np.ndarray, s: np.ndarray) -> float:
    """秩和法 AUC（Mann-Whitney），无 sklearn 时兜底。"""
    y = y.astype(np.int64)
    npos = int((y == 1).sum())
    nneg = int(y.size - npos)
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(s.size, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < s.size:                                 # 处理并列，取平均秩
        j = i
        while j + 1 < s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def auc_score(y: np.ndarray, s: np.ndarray) -> float:
    if _HAS_SK:
        try:
            return float(_sk_auc(y, s))
        except Exception:
            return float("nan")
    return _auc_rank(y, s)


def f1_macro(y: np.ndarray, p: np.ndarray) -> float:
    if _HAS_SK:
        try:
            return float(_sk_f1(y.astype(np.int64), p.astype(np.int64), average="macro"))
        except Exception:
            return float("nan")
    tp = float(((p == 1) & (y == 1)).sum())
    fp = float(((p == 1) & (y == 0)).sum())
    fn = float(((p == 0) & (y == 1)).sum())
    tn = float(((p == 0) & (y == 0)).sum())
    f1p = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1n = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    return 0.5 * (f1p + f1n)


# --------------------------------------------------------------------- 像素级
# 阈值扫描网格。0.05~0.95 每 0.05 一档：平衡 BCE 训练出来的模型最优点常在 0.6~0.9，
# 但也不会偏到 0.99（那就等于"什么都不报"），这个范围够用且只要 19 次累加。
THR_GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))


class BinaryMeter:
    """像素级混淆矩阵累加器（acc / mIoU / F1 / BCE / 平衡 BCE / 正像素占比）。

    `bce`     未加权（= 原 train.py:249-254 的口径），对"全预测背景"有利，
              极端不均衡时不能作为能力判据。
    `bce_bal` 逐图套 `mask_balance` 后再平均（= 训练目标的同款权重）。图内无正像素时
              权重全 1，等价普通 BCE —— 与 train.py:114 的分支一致。准入判据用它。
    `sweep_thr=True` 时额外累加 THR_GRID 上每个阈值的 TP/FP/FN，用来把"模型能力"
              与"判决点"分开（见模块 docstring）。
    """

    def __init__(self, sweep_thr: bool = False):
        self.tp = self.fp = self.fn = self.tn = 0.0
        self.bce_sum = 0.0
        self.bce_bal_sum = 0.0
        self.n_img_bal = 0.0
        self.n_pix = 0.0
        self.pred_sum = 0.0
        self.gt_sum = 0.0
        self.n_img_nopos = 0.0
        self.sweep_thr = bool(sweep_thr)
        # thr -> [tp, fp, fn]；只累加，不保留概率图（省内存）
        self.thr_counts = {t: [0.0, 0.0, 0.0] for t in THR_GRID} if self.sweep_thr else {}

    def update(self, logits: torch.Tensor, gt: torch.Tensor, logit_threshold: bool = False):
        pred = (logits > 0.5) if logit_threshold else (torch.sigmoid(logits) > 0.5)
        g = gt > 0.5
        self.tp += float((pred & g).sum())
        self.fp += float((pred & ~g).sum())
        self.fn += float((~pred & g).sum())
        self.tn += float((~pred & ~g).sum())
        if self.sweep_thr:
            # 概率只算一次；扫阈值时不再走 sigmoid。logit_threshold 口径下
            # sigmoid 与 logits 不同尺度，扫描就按概率口径做（部署用概率更直观）。
            prob = torch.sigmoid(logits.float()).reshape(-1)
            gflat = g.reshape(-1)
            npos = float(gflat.sum())
            nneg = float(gflat.numel() - npos)
            for t, c in self.thr_counts.items():
                pt = prob > t
                tp_t = float((pt & gflat).sum())
                c[0] += tp_t
                c[1] += float(pt.sum()) - tp_t
                c[2] += npos - tp_t
        with torch.no_grad():
            bce = F.binary_cross_entropy_with_logits(logits.float(), gt.float(), reduction="sum")
            # 逐图平衡 BCE（与训练同权重）：按图统计正负占比，与 batch_size 无关
            lg = logits.float().reshape(logits.shape[0], -1)
            gf = gt.float().reshape(gt.shape[0], -1)
            for i in range(lg.shape[0]):
                per = F.binary_cross_entropy_with_logits(lg[i], gf[i], reduction="none")
                if float((gf[i] == 1).sum()) == 0:
                    self.n_img_nopos += 1
                self.bce_bal_sum += float(torch.mean(per * mask_balance(gf[i])))
            self.n_img_bal += float(lg.shape[0])
        self.bce_sum += float(bce)
        self.n_pix += float(gt.numel())
        self.pred_sum += float(pred.sum())
        self.gt_sum += float(g.sum())

    def compute(self) -> Dict[str, float]:
        eps = 1e-9
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        iou_fg = tp / (tp + fp + fn + eps)
        iou_bg = tn / (tn + fn + fp + eps)
        prec = tp / (tp + fp + eps)
        rec = tp / (tp + fn + eps)
        f1_fg = 2 * prec * rec / (prec + rec + eps)
        prec0 = tn / (tn + fn + eps)
        rec0 = tn / (tn + fp + eps)
        f1_bg = 2 * prec0 * rec0 / (prec0 + rec0 + eps)
        n = max(1.0, self.n_pix)
        # Cohen's κ：pe = 预测边际 × 真值边际（两类各自对齐后相加）
        _pp = self.pred_sum / n
        _gp = self.gt_sum / n
        _pe = _pp * _gp + (1.0 - _pp) * (1.0 - _gp)
        kappa = (((tp + tn) / n) - _pe) / max(eps, 1.0 - _pe)
        out = {
            "n_pix": int(self.n_pix),
            "acc": (tp + tn) / n,
            "miou": 0.5 * (iou_fg + iou_bg),
            "iou_fg": iou_fg,
            "f1": 0.5 * (f1_fg + f1_bg),
            "f1_fg": f1_fg,
            "precision": prec,
            "recall": rec,
            "bce": self.bce_sum / n,
            "bce_bal": self.bce_bal_sum / max(1.0, self.n_img_bal),
            "n_img_nopos": int(self.n_img_nopos),
            "pred_frac": self.pred_sum / n,
            "gt_frac": self.gt_sum / n,
            # 像素准确率的"空预测基线"与 Cohen's κ。
            #   acc_null = 1 - gt_frac：全预测背景的准确率。正像素越少这个数越高
            #              （NIST16 正像素约 0.1 → 0.90），所以 acc 不能跨域比。
            #   kappa    = (acc - pe) / (1 - pe)，pe 用预测与真值各自的边际占比算：
            #              pe = pred_frac*gt_frac + (1-pred_frac)*(1-gt_frac)。
            #              它是"扣掉双方各自乱猜就能对上的那部分"之后的一致度，落在 [-1,1]：
            #                0 = 与"按比例随便报"持平；<0 = 还不如不报（乱报）；
            #                1 = 完全重合。它对 gt_frac 不敏感，可以跨域比 —— 这正是
            #                原 train.py 的 current_score（纯 acc）缺的东西。
            "acc_null": 1.0 - self.gt_sum / n,
            "kappa": kappa,
        }
        if self.thr_counts:
            best = None
            curve = []
            for t in sorted(self.thr_counts):
                c_tp, c_fp, c_fn = self.thr_counts[t]
                v = c_tp / max(1e-9, c_tp + c_fp + c_fn)
                curve.append((t, v))
                # 并列时取更靠近 0.5 的阈值（部署更稳）：平台区很常见，
                # 取平台最左端会挑到 0.05 这种"稍微一抖就全变"的点。
                if best is None or v > best[1] + 1e-12 or (
                        abs(v - best[1]) <= 1e-12 and abs(t - 0.5) < abs(best[0] - 0.5)):
                    best = (t, v, c_tp, c_fp, c_fn)
            t_b, v_b, c_tp, c_fp, c_fn = best
            out["thr_best"] = float(t_b)
            out["iou_fg_best"] = float(v_b)
            out["precision_best"] = c_tp / max(1e-9, c_tp + c_fp)
            out["recall_best"] = c_tp / max(1e-9, c_tp + c_fn)
            out["pred_frac_best"] = (c_tp + c_fp) / n
            out["iou_gain_from_thr"] = float(v_b - iou_fg)
            out["iou_curve"] = [[float(a), float(b)] for a, b in curve]
        return out


# --------------------------------------------------------------------- 逐图级
def per_image_f1_auc(logits: torch.Tensor, gt: torch.Tensor,
                     logit_threshold: bool = False) -> Dict[str, float]:
    """单张图的三件套，公式见模块 docstring（对应 test_Convnext_HR.py:125-138）。"""
    x = logits.detach().float().cpu()
    g = (gt.detach().float().cpu() > 0.5).numpy().reshape(-1).astype(np.int64)

    prob = torch.sigmoid(x).numpy().reshape(-1)
    binary = ((x > 0.5) if logit_threshold else (torch.sigmoid(x) > 0.5)).numpy()
    binary = binary.reshape(-1).astype(np.int64)

    f1_a = f1_macro(g, binary)
    f1_b = f1_macro(g, 1 - binary)
    f1 = max(f1_a, f1_b) if not (math.isnan(f1_a) or math.isnan(f1_b)) else float("nan")

    a_bin = auc_score(g, binary)
    a_soft = auc_score(g, prob)
    if not math.isnan(a_bin):
        a_bin = max(a_bin, 1.0 - a_bin)
    if not math.isnan(a_soft):
        a_soft = max(a_soft, 1.0 - a_soft)
    return {"f1": f1, "auc_bin": a_bin, "auc_soft": a_soft}


def _nanmean(vals: List[float]) -> float:
    v = [x for x in vals if x == x]
    return float(np.mean(v)) if v else float("nan")


# --------------------------------------------------------------------- 统一入口
@torch.no_grad()
def evaluate(model, dataset, device="cpu", batch_size: int = 4, num_workers: int = 0,
             logit_threshold: bool = False, with_img_metrics: bool = True,
             max_images: int = 0, sweep_thr: bool = False) -> Dict[str, float]:
    """在 `dataset` 上评估，返回像素级 + 逐图级指标。

    ⚠️ `dataset` 里的样本必须是 (image, [mask1..4], cls)；只用 mask1，和训练一致。
    `sweep_thr=True` 时多返回 `iou_fg_best / thr_best / ...`（见模块 docstring）。
    """
    was_training = model.training
    model.eval()
    model.to(device)

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=False, drop_last=False)

    meter = BinaryMeter(sweep_thr=sweep_thr)
    f1s, aucb, aucs = [], [], []
    dice_num, dice_den = 0.0, 0.0
    n_img = 0
    for x, masks, _cls in loader:
        x = x.to(device)
        gt = masks[0].to(device).float()
        out = model(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        if out.dim() == 4:
            out = out.squeeze(1)
        if out.shape[-2:] != gt.shape[-2:]:
            out = F.interpolate(out.unsqueeze(1), size=gt.shape[-2:],
                                mode="bilinear", align_corners=True).squeeze(1)

        meter.update(out, gt, logit_threshold=logit_threshold)
        # 连续 Dice（阈值无关）：对"整体抬升概率"的敏感度低于 bce，对"只在真值区抬升"
        # 更敏感，是 bce 家族之外的一个独立视角。
        prob = torch.sigmoid(out).clamp(0.0, 1.0)
        g01 = (gt > 0.5).float()
        dice_num += float((prob * g01).sum())
        dice_den += float(prob.sum() + g01.sum())
        if with_img_metrics:
            for i in range(out.shape[0]):
                r = per_image_f1_auc(out[i], gt[i], logit_threshold=logit_threshold)
                f1s.append(r["f1"])
                aucb.append(r["auc_bin"])
                aucs.append(r["auc_soft"])
        n_img += int(out.shape[0])
        if max_images and n_img >= max_images:
            break

    m = meter.compute()
    m["n"] = n_img
    # 像素级连续 Dice：2Σ(p·g)/(Σp+Σg)。与阈值无关，也不像 bce 那样被"整体平移"
    # 完全支配（平移对分子分母影响同阶，只在真值区抬升时收益才大）。
    m["soft_dice"] = 2.0 * dice_num / max(1e-9, dice_den)
    # 预测退化标记：全 0（或全 1）时 mIoU 会**恰好等于** acc/2（或接近 acc），
    # F1/精确率/召回全 0，二值 AUC 恒为 0.5。这是"什么都没预测"，
    # 不是"mIoU 0.41 还行"。判重时请只看 bce_bal / img_auc_soft。
    pf = float(m.get("pred_frac", float("nan")))
    m["degenerate"] = bool(pf == pf and (pf < 1e-4 or pf > 1.0 - 1e-4))
    # 覆盖度失配：预测正例占比与真值差 5 倍以上 → 校准严重偏离（比"全 0/全 1"更常见，
    # 也更难看出来：acc 仍然很高，IoU_fg 却接近 0）。
    gf = float(m.get("gt_frac", 0.0))
    if gf > 1e-6 and pf == pf:
        m["cover_ratio"] = pf / gf
        m["mismatch"] = bool(pf < 0.2 * gf or pf > 5.0 * gf)
    else:
        m["cover_ratio"] = float("nan")
        m["mismatch"] = False
    if with_img_metrics:
        m["img_f1"] = _nanmean(f1s)
        m["img_auc"] = _nanmean(aucb)          # 原测试脚本口径（二值）
        m["img_auc_soft"] = _nanmean(aucs)     # 诊断用（概率）
    if was_training:
        model.train()
    return m


def pixel_acc(logits: torch.Tensor, gt: torch.Tensor, logit_threshold: bool = False) -> float:
    pred = (logits > 0.5) if logit_threshold else (torch.sigmoid(logits) > 0.5)
    g = gt > 0.5
    return float((pred == g).sum()) / max(1, int(g.numel()))
