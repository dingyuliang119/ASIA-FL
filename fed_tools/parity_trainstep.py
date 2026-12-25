"""训练步逐位对拍：原 train.py 的内层循环 vs fed.engine.local_train。

用途
----
把"我的集中式训练跑不到原脚本那个水平"拆成两种原因并隔离：
  (a) 训练数学 / 数据管道不一致 → 实现有 bug；
  (b) 训练量、数据域、切分口径不同 → 实现没问题，只是比较对象不对。
本脚本只测 (a)：同一初始权重、同一批图、同一 lr、同样 N 个 Adam 步，两条路径各跑一遍，
比较 loss 与最终权重。

注意：本网络 `network/hamburger.py` 的 `rand_init` 在**每次前向**都 torch.rand 重建
NMF 基矩阵（原仓库行为），所以两条路径必须从同一 RNG 位置起跑，否则必然不同。
脚本已对两侧各设一次相同的 torch.manual_seed。

用法
----
    python fed_tools/parity_trainstep.py --ckpt checkpoint/Convnext_checkpoint/Convnext.pth \
        --root G:/project/dataset/testdata/NIST16 --kind nist16 --steps 4 --batch 2
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import SequentialSampler  # noqa: E402

from fed import data as Da, engine as E, origapi  # noqa: E402


def mask_balance_orig(mask1: torch.Tensor) -> torch.Tensor:
    """train.py:108-114 原式，逐行照抄（含 else 分支"权重全 1"的语义）。"""
    bal = torch.ones_like(mask1)
    if (mask1 == 1).sum():
        bal[mask1 == 1] = 0.5 / ((mask1 == 1).sum().to(torch.float) / mask1.numel())
        bal[mask1 == 0] = 0.5 / ((mask1 == 0).sum().to(torch.float) / mask1.numel())
    else:
        print("Mask1 balance is not working!")
    return bal


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="训练步逐位对拍（原 train.py vs fed.local_train）")
    ap.add_argument("--ckpt", default="checkpoint/Convnext_checkpoint/Convnext.pth",
                    help="初始权重；传 none 则用随机初始化")
    ap.add_argument("--root", default="G:/project/dataset/testdata/NIST16")
    ap.add_argument("--kind", default="nist16")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--decay-step", type=int, default=160)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args(argv)

    pairs, _st = Da.scan_domain(args.root, "", args.kind)
    pairs = [p for p in pairs if p[1]][:args.steps * args.batch]
    if len(pairs) < args.steps * args.batch:
        print("!! 带掩膜的样本只有 %d 张，不够 %d 步 × batch %d"
              % (len(pairs), args.steps, args.batch))
    print("[对拍] %d 张 | batch %d | %d 步 | lr %.1e | 同 RNG 起点 seed=%d"
          % (len(pairs), args.batch, args.steps, args.lr, args.seed), flush=True)

    base = origapi.build_model()
    if str(args.ckpt).lower() not in ("none", "no", "-", ""):
        origapi.load_checkpoint(base, args.ckpt, map_location="cpu")
        print("[对拍] 起点：%s" % args.ckpt)
    else:
        torch.manual_seed(args.seed)
        base = origapi.build_model()
        print("[对拍] 起点：随机初始化（seed=%d）" % args.seed)
    init = copy.deepcopy(base.state_dict())
    m_a, m_b = copy.deepcopy(base), copy.deepcopy(base)

    # ---------------- Path A：train.py 内层循环的逐行转写
    ds_a = Da.DomainDataset(pairs, crop_size=(256, 256), aug=False, flip=True, tag="parityA")
    loader_a = torch.utils.data.DataLoader(ds_a, batch_size=args.batch, shuffle=False)
    opt_a = torch.optim.Adam(list(m_a.parameters()), lr=args.lr)
    bce_full = nn.BCEWithLogitsLoss(reduction="none")
    m_a.train()
    torch.manual_seed(args.seed)
    loss_a = []
    for step, (image, masks, _cls) in enumerate(loader_a):
        if step >= args.steps:
            break
        mask1 = masks[0]
        bal = mask_balance_orig(mask1)
        opt_a.zero_grad()
        m_a.train()
        feat = m_a(image)
        pred = feat.squeeze(dim=1) if feat.dim() == 4 else feat
        seg_loss = torch.mean(bce_full(pred, mask1) * bal)      # train.py:165
        seg_loss.backward()
        opt_a.step()
        loss_a.append(float(seg_loss.detach()))
        print("  [A] step %d loss %.10f" % (step + 1, loss_a[-1]), flush=True)

    # ---------------- Path B：fed.engine.local_train
    ds_b = Da.DomainDataset(pairs, crop_size=(256, 256), aug=False, flip=True, tag="parityB")
    torch.manual_seed(args.seed)
    rec = E.local_train(m_b, ds_b, baseline_state=None, epochs=1,
                        lr_strategy=[args.lr] * 5, decay_step=args.decay_step,
                        batch_size=args.batch, num_workers=0, device="cpu",
                        loss_scope="batch", lambda_dice=0.0, epoch_offset=0,
                        sampler=SequentialSampler(ds_b), verbose=False, log_every=0)
    print("  [B] %d 步，末段平均 loss %.10f" % (rec["n_steps"], rec["last_loss"] or 0.0))

    sd_a, sd_b = m_a.state_dict(), m_b.state_dict()
    worst = []
    for k in sd_a:
        if sd_a[k].is_floating_point():
            worst.append((float((sd_a[k].float() - sd_b[k].float()).abs().max()), k))
    worst.sort(reverse=True)
    d_init = max(float((sd_a[k].float() - init[k].float()).abs().max())
                 for k in sd_a if sd_a[k].is_floating_point())

    print("\n[结果]")
    print("  A 逐步 loss : %s" % " ".join("%.6f" % v for v in loss_a))
    print("  A 均值      : %.6f" % (sum(loss_a) / max(1, len(loss_a))))
    print("  B 末段均值  : %.6f" % (rec["last_loss"] or 0.0))
    print("  训练幅度    : %.3e" % d_init)
    print("  两路径最大差: %.3e（相对训练幅度 %.3e）"
          % (worst[0][0] if worst else 0.0, (worst[0][0] / max(1e-12, d_init)) if worst else 0.0))
    ok = bool(worst) and worst[0][0] <= 1e-7 * max(1.0, d_init)
    print("  结论        : %s" % ("逐位相同 → 训练数学与数据管道一致"
                                 if ok else "!! 存在差异，需继续排查（见上面最大的几层）"))
    for d, k in worst[:5]:
        print("    %-54s |Δ| %.3e" % (k, d))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
