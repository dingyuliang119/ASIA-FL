"""双阈值准入：增益不够的载荷直接扔，且"试完一定回滚"。

为什么不能"收下再看效果"
------------------------
服务端在**可信**的前提下才有资格做筛选。做法是：把载荷试注入到当前全局模型上，
在**准入集**（客户端本地切出来的 admit 分片，不参与最终报告）上量一下打分，
变化为正才收。关键是**先试后判、判完必回滚**——否则先收的那份会影响后一份的
判定，结果就与客户端顺序有关了。

两档门槛
--------
① 绝对门槛 `tau_abs`：`gain ≥ tau_abs` 才收。τ 就是"噪声底"，用
   `python fed_tools/calib_tau.py` 量出来，别拍脑袋写 0。
② 相对门槛 `rho_rel`：`gain ≥ rho_rel × best_gain`。`best_gain` 取历史最大增益，
   用来挡住"这一轮大家都只涨 1e-6"时的集体误收。
   副作用：强者会挤掉弱者（阈值随 best 单调不减），论文里要写明。

判据为什么用 bce 而不是 mIoU
---------------------------
mIoU 是**阈值型**指标：参数级注入让 logits 只动 1e-3 量级，二值化结果常常一个
像素都不变，mIoU 严格不变 → 所有载荷 gain=0 → 全被拒。bce 是连续的，能感知
"方向对了但还没跨过 0.5"。想换指标就把 `admit_metric` 改掉，但请自己确认它有
足够的灵敏度。
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from . import delta as D


class DeltaAdmitter:
    def __init__(self, model: torch.nn.Module, score_fn: Callable[[], float],
                 alpha: float = 0.5, tau_abs: float = 0.0, rho_rel: float = 0.0,
                 strict: bool = True, cmap=None, verbose: bool = True,
                 gate: bool = True):
        self.model = model
        self.score_fn = score_fn
        self.alpha = float(alpha)
        self.tau_abs = float(tau_abs)
        self.rho_rel = float(rho_rel)
        self.strict = bool(strict)
        self.cmap = cmap
        self.verbose = bool(verbose)
        # gate=False = "全收对照"：仍然逐份试注入并记录 gain（日志/记录不变），
        # 但决定 accepted 时跳过门槛。用来隔离"筛选"本身的贡献。
        self.gate = bool(gate)
        self.best_gain = -float("inf")

    # ------------------------------------------------------------------ 试注入
    def evaluate(self, name: str, payload: dict, score_base: float) -> dict:
        """试注入 → 打分 → **无论如何都回滚**。返回一条记录。"""
        rec = {"client": name, "ok": False, "gain": float("nan"), "score_base": float(score_base),
               "score_after": float("nan"), "problems": [], "residual": float("nan"),
               "reason": "", "accepted": False,
               "n_bytes": int(payload.get("meta", {}).get("n_bytes", 0))}

        problems = D.check_payload(payload, self.model, self.cmap)
        if problems:
            rec["problems"] = problems
            rec["reason"] = "载荷校验失败：%s" % problems[0]
            return rec

        snap = D.snapshot(self.model, payload)
        try:
            D.apply_payload(self.model, payload, alpha=self.alpha)
            after = float(self.score_fn())
            rec["score_after"] = after
            rec["gain"] = after - float(score_base)
            rec["ok"] = True
        finally:
            rec["residual"] = D.restore(self.model, snap)

        if self.strict and rec["residual"] > 1e-9:
            rec["ok"] = False
            rec["reason"] = "回滚残差 %.3e（不是 0，说明注入越界或含 NaN）" % rec["residual"]
        return rec

    # ------------------------------------------------------------------ 判定
    def decide(self, records: List[dict]) -> List[dict]:
        """对一批记录统一判定（与客户端顺序无关）。

        `best_gain` 跨轮单调不减：`self.best_gain = max(历史, 本轮最大)`。
        """
        ok = [r for r in records if r["ok"] and np.isfinite(r["gain"])]
        if not ok:
            for r in records:
                if not r["reason"]:
                    r["reason"] = "无可判定增益"
            return records

        if not self.gate:
            # 全收对照：不看 gain 正负/大小，只要载荷校验通过就接受。
            # 注意 best_gain 也不更新：这条路径没有"门槛"可言。
            for r in ok:
                r["thresh"] = float(self.tau_abs)
                r["accepted"] = True
                r["reason"] = "admit_gate=off（全收对照：gain 照记，不设门槛）"
            for r in records:
                if r not in ok and not r["reason"]:
                    r["reason"] = "增益无效（NaN/未通过校验）"
            if self.verbose:
                n_acc = sum(1 for r in records if r["accepted"])
                print("[准入] admit_gate=off（全收对照）→ 通过 %d/%d，不做增益筛选"
                      % (n_acc, len(records)), flush=True)
            return records

        cur_max = max(r["gain"] for r in ok)
        self.best_gain = max(self.best_gain, cur_max)
        ref = self.best_gain if np.isfinite(self.best_gain) else cur_max
        thresh = max(self.tau_abs, (self.rho_rel * ref) if self.rho_rel > 0 else -float("inf"))

        for r in ok:
            r["thresh"] = float(thresh)
            if r["gain"] >= thresh:
                r["accepted"] = True
                r["reason"] = "gain %.6f ≥ 门槛 %.6f" % (r["gain"], thresh)
            else:
                r["reason"] = "gain %.6f < 门槛 %.6f" % (r["gain"], thresh)
        for r in records:
            if r not in ok and not r["reason"]:
                r["reason"] = "增益无效（NaN/未通过校验）"

        if self.verbose:
            n_acc = sum(1 for r in records if r["accepted"])
            print("[准入] 门槛 %.6f（τ=%.6f, ρ=%.2f × best=%.6f）→ 收 %d/%d"
                  % (thresh, self.tau_abs, self.rho_rel, ref, n_acc, len(records)), flush=True)

        # 刀口告警：τ 是"最坏那一份噪声"定的，所以总有真客户恰好压在门槛上。
        # 这种"能进"是这一轮的运气，换个 seed 重跑就未必——参与方名单会悄悄变，
        # 前后两次实验对不上号。必须点出来，否则只能靠事后对比表格才发现。
        knife = [r for r in ok if r["accepted"] and thresh > 0 and r["gain"] / thresh < 1.2]
        if knife and self.verbose:
            print("[准入] !! 余量不足 1.2× 却通过了：%s —— 这一轮能进，重跑一次未必还能进，"
                  "参与方名单会变。要稳定通过就提 gain（--local-epochs 2），别下调 τ。"
                  % "、".join("%s %.2f×" % (r["client"], r["gain"] / thresh) for r in knife),
                  flush=True)
        return records


def admit_table(records: List[dict], rights=None, metric: str = "bce_bal") -> List[str]:
    """把准入记录渲染成表格。

    两个展示口径，别混
    ------------------
    内部 `score_base/score_after` 一律是**取负后的损失**（越大越好），`gain = after − base`。
    对损失类判据直接打印这三列会得到 `-0.684241 → -0.682943, gain +0.001298`：
    数字看着变小了、gain 却是正的，读表的人第一反应就是"符号写反"。
    所以这里把负号还原：显示真实 bce（越低越好）＋ Δloss＝**损失下降量**（正数＝变好），
    三个数在同一个语汇里，`Δloss` 与 `gain` 完全等值（因为 score = −loss）。
    """
    from .utils import f, table
    from .losses import is_loss_metric

    loss_like = is_loss_metric(metric)
    rows = []
    for r in records:
        if np.isfinite(r.get("thresh", float("nan"))) and r["thresh"] > 0:
            mr = r["gain"] / r["thresh"]
            # "刀"只标在**通过了**的行上：被拒的行本来就没进门，再标刀只是噪声。
            margin = "%.2f×%s" % (mr, "刀" if (r["accepted"] and mr < 1.2) else "")
        else:
            margin = "-"
        sb, sa = r["score_base"], r["score_after"]
        if loss_like:
            # score = −loss → 取反即得原始 bce；gain 本身就是"损失下降量"，不用再翻。
            sb, sa = -sb, -sa
            hdr_gain, hdr_b, hdr_a = "Δloss↓", "基线bce", "注入后bce"
        else:
            hdr_gain, hdr_b, hdr_a = "Δ分↑", "基线分", "注入后分"
        rows.append([r["client"], f(r["gain"], 6), f(sb, 6), f(sa, 6),
                     f(r["n_bytes"] / 1048576.0, 2) + " MB", margin,
                     "收" if r["accepted"] else "拒", "收" if r["accepted"] else r["reason"][:30]])
    hdr = ["客户端", hdr_gain, hdr_b, hdr_a, "上行量", "gain/门槛", "结果", "依据"]
    return table(hdr, rows, rights=rights or [False, True, True, True, True, True, False, False])
