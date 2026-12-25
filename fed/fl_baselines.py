#!/usr/bin/env python
"""fl_baselines.py —— 外部联邦学习方法对比（论文 4.2 节补充）的独立实现。

设计约束（2026-12-22 定）
------------------------
**不改 fed_train.py 与 fed/engine.py 的任何一行**：对比实验是外挂，
主实验（delta 协议 / FedAvg 对照）的代码路径必须与原来逐字节一致。
本文件因此自带一份 `fl_local_train`（engine.local_train 的隔离副本），
与原版的**唯一**差异是三处外挂点（见下），主训练循环逐行对应原版。

四种方法（全部在整模型上传协议上实现，与 FedAvg 臂同预算同数据）：
  fedprox   Karimireddy et al., ICML 2020：本地损失加 (μ/2)·‖θ−θ_g‖²，聚合同 FedAvg
            —— Adam 下"损失加项"与"梯度加 μ(θ−θ_g)"不等价（逐坐标归一化），
            必须走损失项，这是它单独占一个外挂点的原因。
  scaffold  Karimireddy et al., ICML 2020：grad ← grad + (c − c_i)，每客户端维护
            c_i，服务端聚合 Δy（加权平均）+ c（均匀平均）。上行 2×（Δy+Δc），
            方法固有开销。
  feddyn    Tian et al., ICLR 2021：grad ← grad + α_i·(h_i − θ)，
            服务端动态平均 θ_g = Σα_iθ_i/Σα_i − (1/n)Σh_i，
            h_i ← h_i − α_i(θ_i − θ_g)，α_i ← γ·α_i。
  fedmask   Li et al., SenSys 2021：每客户端只保留 |w| top-ρ 的权重参与更新
            与上行（掩膜外投影回全局值），服务端按软掩膜 top-ρ 聚合。
            实现为每 epoch 末投影（原论文为逐步 STE）：掩膜机制与聚合协议忠实，
            逐步/逐步末的差异在论文对比协议里说明。

汇总产物（与主实验的 summary.json 分开）：
  runs_fed/<tag>/summary_fl.json  —— 方法名、超参、逐轮上行、通信总量
  runs_fed/<tag>/fedmethod_state.pt —— scaffold/feddyn 的跨轮状态（供 --resume）

入口：fed_train_fl.py（替换 fed_train.main 内的 run_federated 后走原主流程）。
"""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from . import engine as E
from . import origapi
from . import utils as U
from .engine import make_loader, ladder_lr
from .losses import total_loss
from .server import average_states

# =====================================================================
# 一、fl_local_train：engine.local_train 的隔离副本
#     三处外挂：① prox_pairs 对齐（FedProx 损失项）
#              ② loss 上加近端项
#              ③ backward 后 / step 前调 grad_hook（SCAFFOLD/FedDyn）
#     其余逐行对应 engine.local_train，原版改动时这里需要人工同步。
# =====================================================================

def fl_local_train(model: nn.Module, dataset,
                   baseline_state: Optional[Dict[str, torch.Tensor]] = None,
                   epochs: int = 1, lr_strategy: Optional[Sequence[float]] = None,
                   decay_step: int = 1, batch_size: int = 24, num_workers: int = 0,
                   device: str = "cpu", loss_scope: str = "batch", lambda_dice: float = 0.0,
                   epoch_offset: int = 0, sampler=None, verbose: bool = True,
                   tag: str = "", log_every: int = 3, optimizer=None,
                   dice_mode: str = "pooled",
                   prox_mu: float = 0.0,
                   prox_state: Optional[Dict[str, torch.Tensor]] = None,
                   grad_hook: Optional[Callable[[nn.Module], None]] = None,
                   grad_accum: Optional[Dict[str, torch.Tensor]] = None) -> dict:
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

    # —— 外挂①：FedProx 的全局侧张量按参数名对齐并搬 device ——
    prox_pairs: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    if prox_mu > 0.0 and prox_state is not None:
        named = dict(model.named_parameters())
        for k, tgt in prox_state.items():
            if k in named and named[k].requires_grad and named[k].is_floating_point():
                prox_pairs.append((named[k], tgt.to(device)))
        if not prox_pairs:
            print("[%s] !! FedProx：prox_state 与模型无对齐参数，近端项未生效"
                  % (tag or "local"), flush=True)

    hist: List[dict] = []
    for e in range(int(epochs)):
        cur_lr = ladder_lr(int(epoch_offset) + e, strategy, decay_step)
        for g in optimizer.param_groups:
            g["lr"] = cur_lr

        seg_correct = seg_total = 0
        loss_sum, n_step, n_img = 0.0, 0, 0
        n_nopos = n_zero = 0

        for batch_id, batch in enumerate(loader):
            image, masks, cls = batch
            mask1 = masks[0]
            image = image.to(device)
            mask1 = mask1.to(device)

            optimizer.zero_grad()

            feat = model(image)
            if isinstance(feat, (list, tuple)):
                feat = feat[0]
            pred_mask = feat.squeeze(1) if feat.dim() == 4 else feat
            if pred_mask.shape[-2:] != mask1.shape[-2:]:
                pred_mask = F.interpolate(pred_mask.unsqueeze(1), size=mask1.shape[-2:],
                                          mode="bilinear", align_corners=True).squeeze(1)

            has_pos = bool(int((mask1 == 1).sum()) > 0)
            if not has_pos:
                n_nopos += 1

            loss = total_loss(pred_mask, mask1, scope=loss_scope, lambda_dice=lambda_dice,
                              dice_mode=dice_mode)
            # —— 外挂②：FedProx 近端项 (μ/2)·Σ‖θ − θ_g‖²，加在 batch 损失上 ——
            if prox_mu > 0.0 and prox_pairs:
                prox = None
                for p, tgt in prox_pairs:
                    t = (p - tgt.detach()).square().sum()
                    prox = t if prox is None else prox + t
                loss = loss + (prox_mu / 2.0) * prox
            if float(loss.detach()) == 0.0:
                n_zero += 1
            loss.backward()
            # —— grad_accum：SCAFFOLD 用。在梯度修正**之前**累积数据梯度，
            #    c_i^+ = Σgrad/K 才是 c 的原始定义（客户端平均梯度）。
            #    Adam 下不能用 (θ_g−θ_i)/(K·η) 位移估计：Adam 每步位移 ≈ η（归一化
            #    方向）而非 η·梯度，估计出的 c_i 量级失控（GPU 实测 RMS≈487 vs
            #    梯度≈1e-2），第 2 轮起修正项淹没数据梯度导致发散。
            if grad_accum is not None:
                with torch.no_grad():
                    for k, p in model.named_parameters():
                        if p.grad is None:
                            continue
                        a = grad_accum.get(k)
                        grad_accum[k] = (p.grad.detach().clone().float() if a is None
                                         else a + p.grad.detach().float())
            # —— 外挂③：SCAFFOLD/FedDyn 的梯度修正（step 前改 p.grad）——
            if grad_hook is not None:
                grad_hook(model)
            optimizer.step()

            with torch.no_grad():
                binary = (pred_mask > 0.5).float()
                seg_correct += int((binary == (mask1 > 0.5)).sum())
                seg_total += int(mask1.numel())

            loss_sum += float(loss.detach())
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
            print("[%s] epoch %d 完成：%d 步 / %d 张，最后一个 lr=%.2e"
                  % (tag or "local", int(epoch_offset) + e, n_step, n_img, cur_lr), flush=True)

    return {"history": hist, "n_steps": sum(h["steps"] for h in hist),
            "n_img": len(dataset) * int(epochs),
            "last_loss": hist[-1]["loss"] if hist else None,
            "n_nopos_batch": sum(h["n_nopos_batch"] for h in hist),
            "n_zero_loss": sum(h["n_zero_loss"] for h in hist)}


# =====================================================================
# 二、方法工具：每客户端状态、掩膜、梯度钩子、聚合
# =====================================================================

def zero_like_state(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """与 state 同键的零张量（仅浮点键；整型 buffer 置 None 并跳过）。"""
    return {k: (torch.zeros_like(v, dtype=torch.float32) if v.is_floating_point() else None)
            for k, v in state.items()}


def topk_mask(state: Dict[str, torch.Tensor], rho: float) -> Dict[str, torch.Tensor]:
    """参数级幅度掩膜：每个浮点张量保留 |w| 最大的 rho 比例（bool 张量）。"""
    m: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if not v.is_floating_point() or v.numel() <= 1:
            m[k] = torch.ones_like(v, dtype=torch.bool)
            continue
        flat = v.detach().flatten().abs().float()
        k_n = max(1, min(flat.numel(), int(round(float(rho) * flat.numel()))))
        thr = torch.topk(flat, k_n).values[-1]
        m[k] = (v.detach().abs() >= thr)
    return m


def make_scaffold_hook(c_i: Dict[str, torch.Tensor], c_g: Dict[str, torch.Tensor],
                       device: str, beta: float = 1.0) -> Callable[[nn.Module], None]:
    """SCAFFOLD 控制变量修正：grad ← grad + β(c − c_i)。

    c / c_i 存 CPU（27M 参数 × 6 份 ≈ 650 MB，放 GPU 挤显存）；device 副本
    每客户端每轮首次遇到某键时搬一次并缓存（不逐 step 走 PCIe）。

    β 阻尼（2026-12-23）：GPU 实测修正项 (c−c_i) RMS≈2e-3，与数据梯度
    （c_i 即其均值，RMS≈1.5e-3）同量级。SGD 下零均值控制变量会自然抵消；
    Adam 的逐步归一化把同量级持续偏置变成步进方向的系统性扭曲，第 2 轮起
    发散（逐轮 IoU 0.27→0.13→…→0.0008）。β<1 把修正压回梯度的一小部分，
    恢复 Adam 步进的梯度主导性；论文协议声明中注明 β 值。
    """
    _dc_i: Dict[str, torch.Tensor] = {}
    _dc_g: Dict[str, torch.Tensor] = {}

    def hook(model: nn.Module) -> None:
        for k, p in model.named_parameters():
            if p.grad is None:
                continue
            gi = c_i.get(k)
            gc = c_g.get(k)
            if gi is None or gc is None:
                continue
            if k not in _dc_i:
                _dc_i[k] = gi.to(device)
                _dc_g[k] = gc.to(device)
            p.grad.add_((_dc_g[k] - _dc_i[k]) * beta)

    return hook


def make_feddyn_hook(h_i: Dict[str, torch.Tensor], alpha: float,
                     device: str, theta_t: Dict[str, torch.Tensor]
                     ) -> Callable[[nn.Module], None]:
    """FedDyn 动态正则（2026-12-23 对照原论文/官方实现修正）：
    grad ← grad − h_i + α(θ − θ_t)，θ_t 为本轮下发的全局模型。

    旧实现 `grad += (h_i − θ)` 有三处错（α=0.1 与 0.01 结果几乎相同即其后果）：
      1. h_i 符号写反（应为 −h_i）；
      2. 缺 α(θ − θ_t) 二次锚定项；
      3. 多出 −θ 项——把参数量级（RMS≈0.02-0.05，梯度≈1.5e-3 的 10-30 倍）
         直接注入梯度，与 α 无关地摧毁模型。
    """
    _dh: Dict[str, torch.Tensor] = {}
    _dt: Dict[str, torch.Tensor] = {}

    def hook(model: nn.Module) -> None:
        for k, p in model.named_parameters():
            if p.grad is None:
                continue
            h = h_i.get(k)
            t = theta_t.get(k)
            if h is None or t is None:
                continue
            if k not in _dh:
                _dh[k] = h.to(device)
                _dt[k] = t.to(device)
            p.grad.add_(alpha * (p.detach() - _dt[k]) - _dh[k])

    return hook


def agg_scaffold_c(scaffold_c, scaffold_cs, names) -> None:
    """服务端控制变量更新：c ← c + mean_i(c_i^+ − c_i)（均匀平均，与样本数无关）。"""
    with torch.no_grad():
        for k, cg_t in scaffold_c.items():
            if cg_t is None:
                continue
            acc = None
            for nm in names:
                d = scaffold_cs[nm][k] - cg_t
                acc = d.clone() if acc is None else acc + d
            if acc is not None:
                scaffold_c[k] = cg_t + acc / float(len(names))


def agg_feddyn(states, names, feddyn_hs, alpha, baseline, wts) -> Dict[str, torch.Tensor]:
    """FedDyn 服务端（原论文口径，2026-12-23 修正）：θ_g = 加权 mean(θ_i)。

    h_i 不进服务端聚合（旧实现 θ_g −= mean(h_i) 为杜撰）；聚合后逐客户端
    更新 h_i ← h_i − α(θ_i − θ_t)，θ_t = 本轮下发的全局（baseline）。
    驻点一致性：θ* 处 h_i → ∇F_i(θ*)，θ* 满足 mean_i ∇F_i(θ*) = 0。
    """
    tot_w = float(sum(wts)) or 1.0
    new_state: Dict[str, torch.Tensor] = {}
    for k, v0 in states[0].items():
        if not v0.is_floating_point():
            continue
        acc = None
        for nm, st_i, w in zip(names, states, wts):
            t = st_i[k].float() * (float(w) / tot_w)
            acc = t if acc is None else acc + t
        new_state[k] = acc.to(v0.dtype)
    for k, v in states[0].items():
        if k not in new_state:
            new_state[k] = v.detach().clone()
    with torch.no_grad():
        for nm, st_i in zip(names, states):
            for k, h_t in feddyn_hs[nm].items():
                if h_t is None:
                    continue
                b = baseline.get(k)
                s = st_i.get(k)
                if b is None or s is None:
                    continue
                feddyn_hs[nm][k] = h_t - alpha * (s.float() - b.float())
    return new_state


def fl_per_round_eval(server, domains: Dict[str, dict], cfg: dict) -> Dict[str, object]:
    """逐轮公共指标评估（sigmoid>0.5，与 summary.eval 完全同口径）：
    每域 iou_fg / img_f1 + 均值。只读 cfg 的评估参数，不写任何主实验文件。"""
    bs = int(C.get(cfg, "eval.batch_size", 4))
    nw = int(C.get(cfg, "recipe.num_workers", 0))
    lt = bool(C.get(cfg, "eval.logit_threshold"))
    wim = bool(C.get(cfg, "eval.with_img_metrics", True))
    per: Dict[str, dict] = {}
    ious: List[float] = []
    f1s: List[float] = []
    for name, d in domains.items():
        try:
            m = server.score(d["test"], batch_size=bs, num_workers=nw,
                             logit_threshold=lt, with_img_metrics=wim)
        except Exception as e:                              # noqa: BLE001
            print("[fl] !! 逐轮评估 %s 失败（%s），该域本轮缺失" % (name, e), flush=True)
            continue
        per[name] = {"iou_fg": m.get("iou_fg"), "img_f1": m.get("img_f1")}
        if m.get("iou_fg") == m.get("iou_fg"):
            ious.append(float(m["iou_fg"]))
        if m.get("img_f1") == m.get("img_f1"):
            f1s.append(float(m["img_f1"]))
    return {"per_domain": per,
            "iou_mean": (sum(ious) / len(ious)) if ious else None,
            "img_f1_mean": (sum(f1s) / len(f1s)) if f1s else None}


def agg_fedmask(states, names, client_masks, baseline, wts, rho) -> Dict[str, torch.Tensor]:
    """FedMask 掩膜聚合：软掩膜 = Σ n_i·m_i/Σ n_i 取 top-ρ 得 m_agg；
    m_agg 内按"掩膜覆盖"加权平均，m_agg 外沿用全局旧值。"""
    tot = float(sum(wts)) or 1.0
    wnorm = [float(w) / tot for w in wts]
    soft: Dict[str, torch.Tensor] = {}
    for nm, w in zip(names, wnorm):
        for k, m_i in client_masks[nm].items():
            t = m_i.float() * w
            soft[k] = t if k not in soft else soft[k] + t
    base_state = {k: v.detach().clone() for k, v in baseline.items()}
    with torch.no_grad():
        for k, s in soft.items():
            k_n = max(1, min(s.numel(), int(round(rho * s.numel()))))
            thr = torch.topk(s.flatten(), k_n).values[-1]
            m_agg = (s.flatten() >= thr).reshape(s.shape)
            num = den = None
            for nm, w, st_i in zip(names, wnorm, states):
                m_i = client_masks[nm][k].float()
                t = st_i[k].float() * m_i * w
                num = t if num is None else num + t
                d = m_i * w
                den = d if den is None else den + d
            agg = torch.where(m_agg, num / den.clamp_min(1e-12), base_state[k].float())
            base_state[k] = agg.to(base_state[k].dtype)
    return base_state


# =====================================================================
# 三、run_federated_fl：run_federated_fedavg 的方法感知版（独立骨架）
# =====================================================================

def run_federated_fl(cfg: dict, args, server, domains: Dict[str, dict], out_dir: str,
                     method: str = "none", prox_mu: float = 0.01,
                     feddyn_alpha0: float = 0.1, feddyn_gamma: float = 1.0,
                     fedmask_rho: float = 0.2, scaffold_beta: float = 1.0,
                     per_round_eval: bool = True) -> dict:
    """整模型上传协议 + 外部方法对照。骨架与 fed_train.run_federated_fedavg 一致：
    同预算/同数据/同预训练权重/同 resume 机制，只改本地更新与聚合；
    另写 summary_fl.json（方法与通信汇总）与 curve.json（逐轮公共指标），
    均不碰主实验的汇总格式。"""
    rounds = int(C.get(cfg, "federated.rounds"))
    local_epochs = int(C.get(cfg, "federated.local_epochs"))
    every = max(1, int(C.get(cfg, "federated.upload_every", 1)))
    if every != 1:
        raise SystemExit("[fl] 外部方法对照只支持 upload_every=1（收到 %d）" % every)
    bs = int(C.get(cfg, "federated.batch_size"))
    nw = int(C.get(cfg, "recipe.num_workers", 0))
    strategy = list(C.get(cfg, "recipe.lr_strategy"))
    wmode = str(C.get(cfg, "federated.fedavg_weight", "data") or "data").lower()
    seed = int(args.seed if getattr(args, "seed", None) is not None
               else C.get(cfg, "federated.seed", 42))
    decay_step, decay_how = E.resolve_decay_step(cfg, max(1, rounds) * local_epochs)
    _ldice = float(C.get(cfg, "recipe.lambda_dice", 0.0) or 0.0)
    _dmode = str(C.get(cfg, "recipe.dice_mode", "pooled"))

    import fed_train as FT  # merge_prev_rounds（只读函数，不改动主流程）

    U.hr("联邦训练（外部方法对照：fedavg 协议 + %s）" % method)
    print("[fl] %d 轮 × %d epoch × %d 客户端｜整模型 %.2f MB/份｜权重=%s｜μ=%s α0=%s γ=%s ρ=%s β_sc=%s"
          % (rounds, local_epochs, len(domains), server.full_bytes() / 1048576.0, wmode,
             prox_mu, feddyn_alpha0, feddyn_gamma, fedmask_rho, scaffold_beta), flush=True)
    print("[fl] 学习率：%s" % decay_how)
    U.set_seed(seed)

    full_bytes = server.full_bytes()
    scaffold_cs: Dict[str, Dict[str, torch.Tensor]] = {}
    scaffold_c: Dict[str, torch.Tensor] = {}
    feddyn_hs: Dict[str, Dict[str, torch.Tensor]] = {}
    if method == "scaffold":
        scaffold_c = zero_like_state(server.state)
        for name in domains:
            scaffold_cs[name] = zero_like_state(server.state)
    elif method == "feddyn":
        for name in domains:
            feddyn_hs[name] = zero_like_state(server.state)
    method_state_path = os.path.join(out_dir, "fedmethod_state.pt")
    if method in ("scaffold", "feddyn") and getattr(args, "resume", False) \
            and os.path.isfile(method_state_path):
        blob = torch.load(method_state_path, map_location="cpu")
        if blob.get("method") == method:
            scaffold_c = blob.get("scaffold_c", scaffold_c)
            scaffold_cs = blob.get("scaffold_cs", scaffold_cs)
            feddyn_hs = blob.get("feddyn_hs", feddyn_hs)
            print("[fl] 方法状态已恢复：%s（α=%s）" % (method, feddyn_alpha0), flush=True)

    log: Dict[str, object] = {
        "rounds": [], "cmap": "fl: full model (%s)" % method,
        "surface_elems": int(sum(v.numel() for v in server.state.values())),
        "full_bytes": full_bytes,
        "config": {"protocol": "fedavg", "fed_baseline": method,
                   "fedprox_mu": prox_mu, "feddyn_alpha": feddyn_alpha0,
                   "scaffold_beta": scaffold_beta,
                   "feddyn_gamma": feddyn_gamma, "fedmask_rho": fedmask_rho,
                   "rounds": rounds, "local_epochs": local_epochs, "weight": wmode,
                   "batch_size": bs, "lambda_dice": _ldice, "dice_mode": _dmode,
                   "decay_step": decay_step, "seed": seed}}
    prog_path = os.path.join(out_dir, "fed_progress.json")
    fl_path = os.path.join(out_dir, "summary_fl.json")
    curve_path = os.path.join(out_dir, "curve.json")
    start_rd, g_epoch, n_total_bytes = 1, 0, 0
    if getattr(args, "resume", False):
        prog = U.load_json(prog_path, {}) or {}
        start_rd = int(prog.get("round", 0)) + 1
        g_epoch = int(prog.get("g_epoch", 0))
        n_total_bytes = int(prog.get("upload_bytes_total", 0))
        if start_rd > rounds:
            print("[fl] %d 轮已全部跑完，不重复训练。" % rounds, flush=True)
            return U.load_json(fl_path, {}) or {"rounds": [], "comm": {}}
        log["rounds"] = FT.merge_prev_rounds(U.load_json(fl_path, {}) or {}, start_rd)
    # 逐轮曲线：resume 时保留 start_rd 之前的记录（与 fed_progress 对齐）
    curve: List[dict] = []
    if per_round_eval and getattr(args, "resume", False):
        curve = [c for c in (U.load_json(curve_path, []) or [])
                 if int(c.get("round", 0)) < start_rd]

    up_note = {"fedprox": "整模型+近端项", "scaffold": "整模型+控制变量（2×上行）",
               "feddyn": "整模型+动态正则", "fedmask": "掩膜 ρ=%.2f + 掩膜内权重" % fedmask_rho}

    for rd in range(start_rd, rounds + 1):
        t_rd = time.time()
        U.hr("第 %d/%d 轮（%s）" % (rd, rounds, method), ch="-")
        baseline = {k: v.clone() for k, v in server.state.items()}
        states: List[Dict[str, torch.Tensor]] = []
        names: List[str] = []
        sizes: List[int] = []
        client_masks: Dict[str, Dict[str, torch.Tensor]] = {}
        for name, d in domains.items():
            _prox_mu, _prox_state, _hook = 0.0, None, None
            _dev = str(server.device)
            _ga: Dict[str, torch.Tensor] = {}       # SCAFFOLD 的梯度累积（device 上）
            if method == "fedprox":
                _prox_mu, _prox_state = prox_mu, baseline
            elif method == "scaffold":
                _hook = make_scaffold_hook(scaffold_cs[name], scaffold_c, _dev,
                                           beta=scaffold_beta)
            elif method == "feddyn":
                _hook = make_feddyn_hook(feddyn_hs[name], feddyn_alpha0, _dev,
                                         theta_t=baseline)
            rec = fl_local_train(server.model, d["train"], baseline_state=baseline,
                                 epochs=local_epochs, lr_strategy=strategy,
                                 decay_step=decay_step, batch_size=bs, num_workers=nw,
                                 device=str(server.device),
                                 loss_scope=str(C.get(cfg, "recipe.loss_scope", "batch")),
                                 lambda_dice=_ldice, dice_mode=_dmode,
                                 epoch_offset=g_epoch,
                                 verbose=not getattr(args, "quiet_local", False),
                                 tag=name, log_every=1,
                                 prox_mu=_prox_mu, prox_state=_prox_state, grad_hook=_hook,
                                 grad_accum=(_ga if method == "scaffold" else None))
            st = E.state_from_model(server.model)
            if method == "fedmask":
                _m = topk_mask(st, fedmask_rho)
                for k, v in st.items():
                    mk = _m.get(k)
                    if mk is not None and mk.dtype == torch.bool:
                        st[k] = torch.where(mk.to(v.device), v, baseline[k].to(v.device))
                client_masks[name] = {k: t.to("cpu") for k, t in _m.items()}
            states.append(st)
            names.append(name)
            sizes.append(int(len(d["train"])))
            if method == "scaffold":
                # c_i^+ = c_i − c + mean-grad（K 步数据梯度的均值，修正前累积）。
                # 这是 c 的原始定义（客户端本地目标平均梯度）；SGD 下与位移公式
                # (θ_g−θ_i)/(K·η) 数学等价，Adam 下后者量级失控（见 fl_local_train 注释）。
                _K = max(1, int(rec.get("n_steps") or 1))
                with torch.no_grad():
                    for k, ci_t in scaffold_cs[name].items():
                        ga = _ga.get(k)
                        if ci_t is None or ga is None:
                            continue
                        scaffold_cs[name][k] = (ci_t - scaffold_c[k]
                                                + ga.detach().to("cpu") / _K)
                _ga.clear()
            server.load_state(baseline)     # 下一个客户端从同一基线出发

        wts = [1.0] * len(states) if wmode == "uniform" else [float(s) for s in sizes]
        tot_w = float(sum(wts)) or 1.0
        if method == "fedmask":
            server.load_state(agg_fedmask(states, names, client_masks, baseline,
                                          wts, fedmask_rho))
            up_mul = fedmask_rho + 1.0 / 32.0
        elif method == "scaffold":
            server.load_state(average_states(states, wts))
            agg_scaffold_c(scaffold_c, scaffold_cs, names)
            up_mul = 2.0
        elif method == "feddyn":
            server.load_state(agg_feddyn(states, names, feddyn_hs, feddyn_alpha0,
                                         baseline, wts))
            up_mul = 1.0
        else:  # fedprox / none
            server.commit_fedavg(states, wts)
            up_mul = 1.0

        round_bytes = full_bytes * len(states) * up_mul
        n_total_bytes += round_bytes
        g_epoch += local_epochs
        print("[fl-%s] 第 %d 轮聚合 %d 份 %s：%s｜上行 %.2f MB｜%.1f 秒"
              % (method, rd, len(states), up_note.get(method, "整模型"),
                 "、".join("%s %.1f%%" % (n, 100.0 * float(w) / tot_w)
                          for n, w in zip(names, wts)),
                 round_bytes / 1048576.0, time.time() - t_rd), flush=True)
        log["rounds"].append({
            "round": rd, "sync": True, "g_epoch": g_epoch,
            "n_accepted": len(states), "n_clients": len(states),
            "payload_mb": round_bytes / 1048576.0,
            "weights": {n: round(float(w) / tot_w, 5) for n, w in zip(names, wts)},
            "sec": round(time.time() - t_rd, 1)})
        try:
            server.save(os.path.join(out_dir, "global.pth"),
                        {"stage": "fl", "method": method,
                         "tag": getattr(args, "tag", ""), "round": rd,
                         "rounds": rounds, "g_epoch": g_epoch})
            if method in ("scaffold", "feddyn"):
                torch.save({"method": method, "scaffold_c": scaffold_c,
                            "scaffold_cs": scaffold_cs, "feddyn_hs": feddyn_hs},
                            method_state_path)
            U.dump_json(prog_path, {"round": rd, "rounds": rounds, "g_epoch": g_epoch,
                                    "n_accepted": len(states),
                                    "upload_bytes_total": n_total_bytes})
        except OSError as e:
            print("[fl] !! 第 %d 轮存档失败（%s），继续训练" % (rd, e), flush=True)

        # —— 逐轮公共指标（sigmoid>0.5，与 summary.eval 同口径）——
        if per_round_eval:
            _nan = float("nan")
            ev = fl_per_round_eval(server, domains, cfg)
            curve.append({"round": rd, **ev})
            U.dump_json(curve_path, curve)
            print("[fl-%s] 第 %d 轮 eval：IoU@0.5 %.4f｜F1@0.5 %.4f"
                  % (method, rd,
                     float(ev["iou_mean"]) if ev["iou_mean"] is not None else _nan,
                     float(ev["img_f1_mean"]) if ev["img_f1_mean"] is not None else _nan),
                  flush=True)

    log["comm"] = {"upload_bytes_total": n_total_bytes,
                   "uplink": "fl/%s: %s" % (method, up_note.get(method, "整模型"))}
    # 独立汇总：summary_fl.json（与主实验 summary.json 分开）
    U.dump_json(fl_path, {"method": method, "hyper": {
        "fedprox_mu": prox_mu, "feddyn_alpha": feddyn_alpha0,
        "scaffold_beta": scaffold_beta,
        "feddyn_gamma": feddyn_gamma, "fedmask_rho": fedmask_rho},
        "rounds": log["rounds"], "comm": log["comm"],
        "full_bytes": full_bytes, "n_clients": len(domains), "rounds_total": rounds,
        "curve_final": curve[-1] if curve else None})
    print("[fl] 全流程上行 %.2f MB｜方法汇总：%s"
          % (n_total_bytes / 1048576.0, fl_path), flush=True)
    return log
