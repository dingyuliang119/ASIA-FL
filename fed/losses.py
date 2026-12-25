"""损失：逐位复刻 train.py 的 `mask_balance` 中频平衡 BCE。

对应关系
--------
train.py:109-135  mask1..mask4_balance 的构造：`bal = ones`；若有正像素，
                  正像素权重 `0.5 / 正像素占比`、负像素权重 `0.5 / 负像素占比`。
train.py:114      `print('Mask1 balance is not working!')` —— 即 **没有正像素时
                  权重保持全 1，仍然算普通 BCE**。这条分支不能省（见下）。
train.py:165      `torch.mean(BCE_loss_full(pred_mask, mask1) * mask1_balance)`
train.py:172      `loss = seg_loss`（原代码里 edge/noise/dice 项全部注释掉，这里同样不加）

为什么"没有正像素就跳过"是错的
------------------------------
纯真图的掩膜全 0。原代码在这种情况下用全 1 权重，loss = 普通 BCE，
梯度会把 logits 整体往下压 —— 这正是**教会模型"这张图没有篡改"的唯一信号**。
若按"pos==0 就 return 0 损失"处理，这些 step 的梯度恒为 0，优化器空转；
而取证数据里真图占绝大多数（本仓库 Au 源 7491 张全是真图），
于是绝大多数 step 白跑，模型学不到"背景"这一极，训练必然无效。

数学等价式（仅当正负都存在时成立）：
    mean(bce * bal) = 0.5 * (mean_{pos} bce + mean_{neg} bce)
因为 Σ像素 bal / N = 0.5 + 0.5 = 1。所以平衡权重等价于"正负各半的均值"。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def mask_balance(gt: torch.Tensor) -> torch.Tensor:
    """train.py:109-135 的同式实现，**永不返回 None**。

    - 有正像素：正负各占 0.5 的权重（和 = 1，见模块 docstring 的等价式）
    - 无正像素（纯真图）：返回全 1 → 退化为普通 BCE（原代码的 else 分支）
    """
    bal = torch.ones_like(gt)
    if gt.numel() == 0:
        return bal
    pos_mask = gt == 1
    pos = pos_mask.sum()
    if int(pos) <= 0:
        return bal                                  # ← 原代码: print + 保持全 1
    total = gt.numel()
    bal[pos_mask] = 0.5 / (pos.to(torch.float) / total)
    neg_mask = gt == 0
    neg = neg_mask.sum()
    if int(neg) > 0:
        bal[neg_mask] = 0.5 / (neg.to(torch.float) / total)
    return bal


# 旧名字保留（曾对外暴露，语义现在是"权重张量"而不是 Optional）
def balanced_weights(gt: torch.Tensor) -> torch.Tensor:
    return mask_balance(gt)


def positive_frac(gt: torch.Tensor) -> float:
    """正像素占比，用于日志判断这条 batch 是不是纯真图。"""
    if gt.numel() == 0:
        return 0.0
    return float((gt == 1).sum()) / float(gt.numel())


def balanced_bce(pred: torch.Tensor, gt: torch.Tensor, scope: str = "batch",
                 warn: bool = False) -> torch.Tensor:
    """平衡 BCE。

    scope='batch'（默认）：一个 batch 统一统计正负占比，逐位复刻 train.py:165。
    scope='image'：逐图统计再平均。小 batch 或混采比例极端时比 batch 级稳，
                   但**不是**原实现口径，论文里对比要说明。
    """
    bce = F.binary_cross_entropy_with_logits(pred, gt, reduction="none")

    if str(scope).lower() == "image" and pred.dim() == 3:
        per = []
        for i in range(pred.shape[0]):
            gi = gt[i].reshape(-1)
            bi = bce[i].reshape(-1)
            if warn and float((gi == 1).sum()) == 0:
                print("[loss] 该图无正像素（纯真图）：权重全 1，按普通 BCE 计算")
            per.append(torch.mean(bi * mask_balance(gi)))
        return torch.stack(per).mean()

    if warn and float((gt == 1).sum()) == 0:
        print("[loss] 该 batch 无正像素（纯真图）：权重全 1，按普通 BCE 计算"
              "（与原代码 'Mask balance is not working!' 分支一致）")
    return torch.mean(bce * mask_balance(gt))


def dice_loss(pred: torch.Tensor, gt: torch.Tensor, smooth: float = 1.0,
              mode: str = "pooled") -> torch.Tensor:
    """train.py:22-29 的 dice_loss（原代码算了但没加进 loss，保留以便消融）。

    两种口径，公式一字不动，只改**池化范围**与**空掩膜**的处理：

    `mode="pooled"`（默认，= 原实现逐字复刻）
        整个 batch 摊平成一个 dice：`Σg·p / (Σg² + Σp²)`。
        两个已知缺陷，都是原实现的固有属性：

        ① **空掩膜图会把它变成常数**。g 全 0 且同 batch 没有别的正像素时，
           分母只剩 `Σp²`，loss = 1 − 1/(Σp²+1)。p 从 0.5 降到 0.01，
           Σp² 从 1.6e4 降到 6.6，loss 只从 0.99994 走到 0.867——**几乎不动**；
           实测梯度 ‖g‖ ≈ 2e-9，比同批 bce_bal 的 4e-4 小 **5 个数量级**。
           也就是说真图上的 dice 项是**哑的**：值恒 ≈1 污染总损失，梯度≈0。
        ② **池化掉了"逐图"这件事**。batch 24 张揉成一个 dice，一张小目标图
           的正像素被另外 23 张稀释，所以"用 dice 抬小目标权重"的初衷并不成立。

    `mode="image"`（新口径）
        逐图算 dice 再平均，且 **空掩膜图不参与**（纯真图交给 bce_bal 处理，
        它对空图本来就是全 1 权重的普通 BCE，方向一致）。
        这才是 dice 该有的语义：只在前景上做归一化，小目标不会被大面积压掉。
        全空 batch 时返回 0（哑火），不会把常数 1 灌进总损失。
    """
    p = torch.sigmoid(pred)
    g = gt.float()
    if str(mode).lower() in ("image", "per_image", "per-image"):
        dims = tuple(range(1, p.dim()))
        inter = (g * p).sum(dim=dims)
        sgg = torch.square(g).sum(dim=dims)
        spp = torch.square(p).sum(dim=dims)
        loss = 1.0 - (2.0 * inter + smooth) / (sgg + spp + smooth)
        m = sgg > 0
        if bool(m.any()):
            return loss[m].mean()
        return loss.sum() * 0.0          # 全空 batch：dice 不参与，别灌常数
    p = p.view(-1)
    g = g.view(-1)
    inter = (g * p).sum()
    dice = (2.0 * inter + smooth) / (torch.square(g).sum() + torch.square(p).sum() + smooth)
    return 1.0 - dice


def total_loss(pred: torch.Tensor, gt: torch.Tensor, scope: str = "batch",
               lambda_dice: float = 0.0, warn: bool = False,
               dice_mode: str = "pooled") -> torch.Tensor:
    loss = balanced_bce(pred, gt, scope=scope, warn=warn)
    if lambda_dice:
        loss = loss + float(lambda_dice) * dice_loss(pred, gt, mode=dice_mode)
    return loss


def is_loss_metric(metric: str = "bce_bal") -> bool:
    """该判据是不是"越小越好"的损失类指标。

    这个判断要单独抽出来：准入表里 `score_base/score_after` 存的是**取负后**的分，
    直接打印会出现 `-0.684241 → -0.682943` 这种"看着变小、其实变好"的行，
    极易被当成符号写反。展示层必须按口径决定是否把负号还原回损失。
    """
    key = str(metric).lower()
    return key.startswith("bce") or key in ("loss", "val_loss")


def score_from_metrics(m: dict, metric: str = "bce_bal") -> float:
    """把评估结果转成"越大越好"的打分，供准入判定用。

    bce / bce_bal 越低越好 → 取负。这样 gain = score(after) − score(before) > 0 就表示变好。
    注意：对损失类判据，`gain` 在数值上就等于「损失下降了多少」，
    所以 `gain` 与「基线分 − 注入后分」同号、同值，不存在两套符号。
    """
    key = str(metric).lower()
    v = m.get(key)
    if v is None or v != v:
        return float("-inf")
    if is_loss_metric(key):
        return -float(v)
    return float(v)
