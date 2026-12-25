"""方案 A：每轮在线重标准入门槛 τ（"模型变了，门槛跟着变"）。

固定 τ 为什么会失配
------------------
τ 的定义是 `mult × max|噪声 gain|`，而**噪声 gain 是模型状态的函数**：
模型越训越饱和，同一份 fp16 量化误差 + 通道扰动造成的打分变化就越大。
与此同时真载荷的边际增益在衰减（越接近该域的局部最优，能涨的越少）。
一侧涨、一侧落 —— 固定 τ 就从"挡住噪声"慢慢变成"挡住真客户"。

2026-11-30 的固定 τ 实测（8 轮，τ=0.001492）：
  NIST16  2.65 → 1.26 → 2.00×（边际递减）
  columbia 0.46 → 0.46 → 0.64 → 0.79×（一路爬升，被门槛压着）
  DSO      0.41 → 0.45 → 0.49 → 0.75×（同上）
两个方向同时存在，说明"一个常数门槛"在 8 轮之后已经对谁都不合适。

在线标定怎么做（与 `fed_tools/calib_tau.py` 同一配方，只是搬到每一轮）
--------------------------------------------------------------------
1. 用**本轮真实载荷**当模板（同一批通道、同一量级、同一 dtype），生成 K 份零信息对照：
     perm  —— 值不变、通道归属打乱（`delta.permute_payload`）
     gauss —— 同 std 高斯（`delta.gaussian_payload`）
2. 在**该载荷自己的 admit 分片**上量 gain。真载荷与对照同图同批，
   图集偏差是共模的，会被差值抵消；跨域用同一个门槛时取全局 max。
3. `τ_rd = max(floor, mult × max|gain_null|)`，mult 默认 1.25（与标定口径一致）。

为什么必须用真载荷当模板
------------------------
噪声底的量级与载荷的"幅值形状"强相关（fp16 量化误差 ∝ 权重增量幅度）。
随手造的高斯噪声幅值不对，量出来的噪声底就不可比。用真载荷打散，
才能保证"对照与真载荷只差在有没有方向"这一件事上。

代价
----
每轮多 `draws × 客户端数` 次 admit 分片前向。admit 只有 15~90 张图，
相对本地训练可忽略（60 轮 × 5 客户端 × 8 份 = 2400 次前向）。
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np

from . import delta as D


def online_tau(admitter, items: List[Tuple[str, dict, dict]], base_scores: Dict[str, float],
               make_score_fn: Callable[[dict], Callable[[], float]],
               draws: int = 8, mult: float = 1.25, seed: int = 0,
               floor: float = 0.0, fallback: float = 0.0,
               verbose: bool = True) -> dict:
    """量出本轮的噪声底，返回本轮的 τ。

    参数
    ----
    admitter   : `DeltaAdmitter`，本函数只借用它的 snapshot/apply/restore/校验。
    items      : [(客户端名, 该客户端 domain dict, 本轮真实载荷)]，顺序与准入表一致。
    base_scores: 逐客户端基线分（= 真载荷 gain 的参照，必须与真载荷同一份）。
    make_score_fn: `dd -> () -> float`，给某个 admit 分片造打分函数。
    draws      : 每份真载荷配几份对照（perm/gauss 各半）。太少 → max 估低 → 误收。
    mult       : τ = mult × max|噪声 gain|，与 calib_tau 保持一致。
    floor      : τ 下限。噪声底塌到 0 时（模型完全饱和）防止"什么都能过"。

    返回
    ----
    dict: tau / noise_max / n_draws / per_dom / worst（噪声最大的那份）/ fallback_used
    """
    draws = max(2, int(draws))
    k_perm = draws // 2
    k_gauss = draws - k_perm

    per_dom: Dict[str, float] = {}
    gains: List[float] = []
    worst = {"client": "", "kind": "", "gain": 0.0}

    for i, (name, dd, payload) in enumerate(items):
        base = base_scores.get(name, float("nan"))
        if base != base:                      # 没有基线分就没法量差值
            continue
        admitter.score_fn = make_score_fn(dd)
        dom_gains = []
        for k in range(k_perm + k_gauss):
            if k < k_perm:
                ctl, kind = D.permute_payload(payload, seed=seed + 104729 * i + k), "perm"
            else:
                ctl, kind = D.gaussian_payload(payload, seed=seed + 130363 * i + k), "gauss"
            rec = admitter.evaluate("%s/%s%d" % (name, kind, k), ctl, base)
            if not rec["ok"] or not np.isfinite(rec["gain"]):
                # 对照载荷本身没通过校验/回滚不干净 → 这份不能进 max，但必须吼一声：
                # 静默跳过会把噪声底估低，等于偷偷下调 τ。
                if verbose:
                    print("[重标] !! %s/%s%d 对照无效：%s" % (name, kind, k, rec.get("reason", "")),
                          flush=True)
                continue
            dom_gains.append(float(rec["gain"]))
            if abs(rec["gain"]) > abs(worst["gain"]):
                worst = {"client": name, "kind": kind, "gain": float(rec["gain"])}

        gains.extend(dom_gains)
        if dom_gains:
            per_dom[name] = float(np.max(np.abs(dom_gains)))

    if not gains:
        if verbose:
            print("[重标] !! 本轮没有量到任何对照增益，退回 τ=%.6f（与上一轮相同）" % fallback,
                  flush=True)
        return {"tau": float(fallback), "noise_max": float("nan"), "n_draws": 0,
                "per_dom": {}, "worst": worst, "fallback_used": True}

    noise = float(np.max(np.abs(gains)))
    tau = max(float(floor), float(mult) * noise)
    if verbose:
        print("[重标] 本轮噪声底 max|gain| = %.6f（%d 份对照，最强来自 %s/%s %.6f）→ τ = %.6f"
              % (noise, len(gains), worst["client"], worst["kind"], worst["gain"], tau), flush=True)
        print("[重标] 逐域噪声：%s"
              % "，".join("%s %.6f" % (k, v) for k, v in per_dom.items()), flush=True)
    return {"tau": float(tau), "noise_max": noise, "n_draws": len(gains),
            "per_dom": per_dom, "worst": worst, "fallback_used": False}
