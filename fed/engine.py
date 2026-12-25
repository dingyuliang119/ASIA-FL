"""训练/评估引擎：本地训练循环逐行对应 Convnext_our/train.py。

对应关系（train.py 行号）
------------------------
:46      `optimizer = torch.optim.Adam(params, lr=args['learning_rate'])`
:97      `adjust_learning_rate(optimizer, epoch, lr_strategy, lr_decay_step)`
:103-106 `image, masks, cls = train_data; mask1..4 = masks`
:108-135 `mask1_balance` 的中频平衡权重
:142-149 `cls[cls!=0]=1; FENet.train(); feat = FENet(image)`
:155-172 `pred_mask = feat.squeeze(1); loss = mean(BCE*balance); backward; step`
:180-196 `binary_mask1 = pred>0.5` 定位准确率，每 3 个 batch 打一行
:200-213 每 5 个 epoch 存 checkpoint + validation + 择优（联邦里由 Server 承担）

和单机版的唯一区别：`epoch` 的起点由联邦轮次决定（`epoch_offset`），这样
5 档学习率是沿着**全局**训练进度走的，而不是每个客户端各自从 2e-4 重新开始。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import metrics as M
from . import origapi
from .losses import total_loss


def ladder_lr(epoch: int, strategy: Sequence[float], decay_step: int) -> float:
    """阶梯学习率，与 `utils/utils.adjust_learning_rate` 同式，只多了越界夹取。

    原实现是 `lr_strategy[epoch // lr_decay_step]`，越界直接 IndexError。
    这里夹到最后一档，方便"继续训几轮"时不炸。
    """
    if not strategy:
        return 0.0
    step = max(1, int(decay_step))
    i = int(epoch) // step
    i = max(0, min(i, len(strategy) - 1))
    return float(strategy[i])


# 原始 `utils/config.py` 的取值：num_epochs=800，learning_step=5 → lr_decay_step=160。
# 关键在于 **它是常量，不随"这次实际跑多少 epoch"变化**：
# 跑 40 / 60 / 175 epoch 都是同一个 160，所以短跑全程恒为第一档 2e-4。
_DECAY_REF_EPOCHS = 800


def resolve_decay_step(cfg: dict, epochs: int) -> Tuple[int, str]:
    """返回 (lr_decay_step, 口径说明)，决定 5 档学习率铺多宽。

    这里曾经踩过一个坑，必须写清楚，否则同一份"recipe"会被静默改成另一份：

    * `faithful`（默认）= 原仓库语义：`lr_decay_step = 800 // 5 = 160`。
      跑 60 个 epoch 时 lr 全程 2e-4 —— 这正是原 train.py 能"几轮就收敛"的原因。
    * `spread` = 我一度改成"5 档铺满本次训练"：`decay_step = epochs // 5`。
      60 epoch → 每 12 个 epoch 降一档，到第 36 个 epoch 已经是 2.5e-5（低 8 倍），
      第 48 个 epoch 只剩 1.25e-5。**这不是原仓库的 schedule**，把"同 recipe"这件事
      悄悄换掉了：同样的 epoch 数下有效学习量少一个量级，表现出来就是"不收敛"。

    `spread` 只有在"确实要跑满 5 档、且接受它与原脚本不同"时才打开，日志会明确标注。
    """
    from . import config as C
    mode = str(C.get(cfg, "recipe.lr_schedule", "faithful") or "faithful").lower()
    step = max(1, int(C.get(cfg, "recipe.learning_step", 5)))
    ref = max(1, int(C.get(cfg, "recipe.lr_decay_ref", _DECAY_REF_EPOCHS)))
    if mode == "spread":
        n = max(1, int(epochs))
        return max(1, n // step), (
            "spread：5 档铺满本次 %d epoch → 每 %d epoch 降一档（**与原仓库不同**）"
            % (n, max(1, n // step)))
    return max(1, ref // step), (
        "faithful：lr_decay_step = %d//%d = %d，与本次 epoch 数无关（= utils/config.py 的取值）"
        % (ref, step, max(1, ref // step)))


def _set_lr(optimizer, epoch: int, strategy: Sequence[float], decay_step: int,
            verbose: bool) -> float:
    """verbose=True 时直接调用原仓库的 `adjust_learning_rate`（保持同一条代码路径）。"""
    lr = ladder_lr(epoch, strategy, decay_step)
    if verbose:
        m = origapi.orig()
        try:
            m["adjust_learning_rate"](optimizer, int(epoch), list(strategy), int(decay_step))
            return lr
        except IndexError:
            pass
    for g in optimizer.param_groups:
        g["lr"] = lr
    return lr


def state_from_model(model: nn.Module, to_cpu: bool = True) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in model.state_dict().items():
        out[k] = v.detach().cpu().clone() if to_cpu else v.detach().clone()
    return out


def make_loader(dataset, batch_size: int, num_workers: int = 0, shuffle: bool = True,
                sampler=None, drop_last: bool = False):
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=(shuffle if sampler is None else False),
        sampler=sampler, num_workers=num_workers, pin_memory=False, drop_last=drop_last)


def local_train(model: nn.Module, dataset, baseline_state: Optional[Dict[str, torch.Tensor]] = None,
                epochs: int = 1, lr_strategy: Optional[Sequence[float]] = None,
                decay_step: int = 1, batch_size: int = 24, num_workers: int = 0,
                device: str = "cpu", loss_scope: str = "batch", lambda_dice: float = 0.0,
                epoch_offset: int = 0, sampler=None, verbose: bool = True,
                tag: str = "", log_every: int = 3, optimizer=None,
                dice_mode: str = "pooled") -> dict:
    """从 `baseline_state` 出发本地训练 `epochs` 个 epoch（等价原单机训练）。

    `optimizer` 非空时复用它（预训练分 epoch 调用时要保住 Adam 的一二阶矩，
    否则每轮都相当于重新开训，学到的动量白扔）。
    """
    if baseline_state is not None:
        model.load_state_dict({k: v for k, v in baseline_state.items()})
    model.to(device)
    model.train()

    strategy = list(lr_strategy or [2e-4])
    params = [p for p in model.parameters() if p.requires_grad]
    if optimizer is None:
        optimizer = torch.optim.Adam(params, lr=strategy[0])

    loader = make_loader(dataset, batch_size=batch_size, num_workers=num_workers,
                         shuffle=True, sampler=sampler)

    hist: List[dict] = []
    for e in range(int(epochs)):
        cur_lr = _set_lr(optimizer, int(epoch_offset) + e, strategy, decay_step, verbose)

        seg_correct = seg_total = 0
        loss_sum, n_step, n_img = 0.0, 0, 0
        n_nopos = n_zero = 0

        for batch_id, batch in enumerate(loader):
            image, masks, cls = batch
            mask1 = masks[0]
            image = image.to(device)
            mask1 = mask1.to(device)

            optimizer.zero_grad()

            # 原代码：FENet.train(); feat = FENet(image); pred = feat.squeeze(1)
            feat = model(image)
            if isinstance(feat, (list, tuple)):
                feat = feat[0]
            pred_mask = feat.squeeze(1) if feat.dim() == 4 else feat
            if pred_mask.shape[-2:] != mask1.shape[-2:]:
                pred_mask = F.interpolate(pred_mask.unsqueeze(1), size=mask1.shape[-2:],
                                          mode="bilinear", align_corners=True).squeeze(1)

            # train.py:109-114：无正像素的 batch 权重全 1，走普通 BCE（不是跳过）
            has_pos = bool(int((mask1 == 1).sum()) > 0)
            if not has_pos:
                n_nopos += 1

            loss = total_loss(pred_mask, mask1, scope=loss_scope, lambda_dice=lambda_dice,
                              dice_mode=dice_mode)
            if float(loss.detach()) == 0.0:
                n_zero += 1
            loss.backward()
            optimizer.step()

            # 原代码的定位准确率（pred>0.5 对 logits）
            with torch.no_grad():
                binary = (pred_mask > 0.5).float()
                seg_correct += int((binary == (mask1 > 0.5)).sum())
                seg_total += int(mask1.numel())

            loss_sum += float(loss)
            n_step += 1
            n_img += int(image.shape[0])

            if verbose and log_every and batch_id % log_every == log_every - 1:
                print("[%s] [%d, %d] batch_loc_acc: [%d/%d] %.2f, seg_loss: %.4f"
                      % (tag or "local", int(epoch_offset) + e + 1, batch_id + 1,
                         seg_correct, seg_total,
                         100.0 * seg_correct / max(1, seg_total), loss_sum / max(1, n_step)),
                      flush=True)
                seg_correct = seg_total = 0
                loss_sum = 0.0

        hist.append({"epoch": int(epoch_offset) + e, "lr": cur_lr, "steps": n_step,
                     "n_img": n_img, "loss": (loss_sum / max(1, n_step)) if n_step else None,
                     "acc": (seg_correct / seg_total) if seg_total else None,
                     "n_nopos_batch": n_nopos, "n_zero_loss": n_zero})
        if verbose:
            print("[%s] epoch %d 完成：%d 步 / %d 张，最后一个 lr=%.2e%s"
                  % (tag or "local", int(epoch_offset) + e, n_step, n_img, cur_lr,
                     ("，纯真图 batch %d 个（权重全 1，走普通 BCE）" % n_nopos)
                     if n_nopos else ""), flush=True)
            if n_zero:
                print("[%s] !! 有 %d 个 step 的 loss 恒为 0（梯度为 0，优化器空转）。"
                      "正常应为 0，出现说明掩膜/极性有问题。" % (tag or "local", n_zero),
                      flush=True)

    return {"history": hist, "n_steps": sum(h["steps"] for h in hist),
            "n_img": len(dataset) * int(epochs),
            "last_loss": hist[-1]["loss"] if hist else None,
            "n_nopos_batch": sum(h["n_nopos_batch"] for h in hist),
            "n_zero_loss": sum(h["n_zero_loss"] for h in hist)}


def evaluate_state(model: nn.Module, state: Optional[Dict[str, torch.Tensor]], dataset,
                   batch_size: int = 4, num_workers: int = 0, device: str = "cpu",
                   logit_threshold: bool = False, with_img_metrics: bool = True) -> dict:
    if state is not None:
        model.load_state_dict(state)
    return M.evaluate(model, dataset, device=device, batch_size=batch_size,
                      num_workers=num_workers, logit_threshold=logit_threshold,
                      with_img_metrics=with_img_metrics)
