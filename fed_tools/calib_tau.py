#!/usr/bin/env python
"""标定准入阈值 admit_tau：把"真增益"和"噪声底"量出来，给一个能抄进 yaml 的数。

为什么必须量
------------
`gain` = 注入后在 admit 分片上的打分 − 基线打分。它永远不是 0：bce 换一批像素就抖，
ΔW 本身也带 fp16 量化误差。τ 定低了噪声被收进来，定高了真有改善的业务线被拒。

做法
----
1. 每个业务线按线上配置训一轮 → 拿到真 ΔW → 注入 → 量 gain（真增益）；
2. 同一批通道位置、同一量级，但**内容零信息**的两种对照载荷：
     perm  —— 值不变、通道归属打乱（`delta.permute_payload`）
     gauss —— 同 std 高斯（`delta.gaussian_payload`）
   它们的 gain 分布 = 噪声底；
3. 建议 `tau = 1.25 × max|噪声 gain|`，并给出接受率（真客户过几个 / 噪声误收几个）。

真增益与噪声分不开时**明确拒答**——随便写个 1e-5 等于把准入关掉，日志上也看不出来。

用法
----
    python fed_tools/calib_tau.py --tag smoke --smoke      # 与 smoke 训练完全同工况
    python fed_tools/calib_tau.py --tag main               # 正式参数（先跑完 --stage pretrain）
    python fed_tools/calib_tau.py --tag main --seed 7      # 换种子复标，看 τ 的不确定度

⚠️ 标定的三个前提，缺一样这份 τ 就不能用：
1. 工况与训练一致（`--smoke` 要么两边都加，要么都不加）；
2. 用**这次正式训练**的 `runs_fed/<tag>/pretrain.pth`（τ 是模型状态的函数：模型越钝，
   随机扰动造成的 gain 越大）；
3. `data.limit: 0`。注意 Columbia/COVERAGE/DSO 这类业务线**全量**只有 100~160 张，
   按 admit_frac=0.15 就只分得出 15~24 张——这不是配置错。此时别纠结 τ 的绝对值：
   真载荷与对照共用同一批 admit 图，图集偏差是共模的，会被 gain 的差抵消，
   判据看 `real_min / noise_max` 比值；要压极值估计误差就加 `--null-draws`。
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed import config as C
from fed import data as Da
from fed import delta as D
from fed import engine as E
from fed import origapi
from fed.losses import score_from_metrics
from fed.server import Server
from fed.utils import dump_json, f, hr, set_seed, table


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="fed_config.yaml")
    ap.add_argument("--tag", default="smoke")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--domains", default="")
    ap.add_argument("--local-epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None,
                    help="admit 打分的 batch（默认 eval.batch_size）。纯前向无梯度，"
                         "显存允许时提到 16~32 可线性缩短标定时间")
    ap.add_argument("--workers", type=int, default=None, help="admit 打分 dataloader 进程数")
    ap.add_argument("--null-draws", type=int, default=5,
                    help="每种对照载荷抽几份。τ 取的是 max|gain|，份数越少 max 越低估 → τ 偏小，"
                         "误收变多；正式标定用 5（共 10 份对照）")
    ap.add_argument("--seed", type=int, default=None,
                    help="换种子复标一次，两个 τ 的差距才是它的不确定度（默认 federated.seed）")
    ap.add_argument("--smoke", action="store_true",
                    help="套用 fed_train 的 --smoke 预设（标定与训练必须同工况）")
    args = ap.parse_args(argv)

    cfg = C.load_config(C.resolve(args.config))
    if args.smoke:
        # 标定必须与训练**同工况**：img_size / limit / local_epochs / rounds 任何一项不同，
        # 标出来的 gain 与联邦轮次里看到的 gain 就不是同一个分布，τ 会系统性偏大或偏小。
        from fed_train import SMOKE
        for k, v in SMOKE.items():
            C.set_(cfg, k, v)
        print("[calib] 已套用 --smoke 预设（与 fed_train --smoke 同工况）")
    if args.img_size:
        C.set_(cfg, "model.img_size", args.img_size)
    if args.limit is not None:
        C.set_(cfg, "data.limit", args.limit)
    if args.domains:
        C.set_(cfg, "data.domains", [x.strip() for x in args.domains.split(",") if x.strip()])
    seed = int(args.seed if args.seed is not None else C.get(cfg, "federated.seed", 42))
    # 提前求值：`--local-epochs` 是命令行覆盖，不走 cfg。打印和 calib.json 都必须用
    # 这个"实际会用到的值"，否则工况行显示 1、实际跑 2，事后对不上号。
    local_epochs = int(args.local_epochs or C.get(cfg, "federated.local_epochs"))

    print("[calib] 工况：img_size=%s  data.limit=%s  local_epochs=%s  rounds=%s  域=%s"
          % (C.get(cfg, "model.img_size"), C.get(cfg, "data.limit"),
             local_epochs, C.get(cfg, "federated.rounds"),
             ",".join(C.get(cfg, "data.domains") or [])))

    device = origapi.pick_device(args.device)
    origapi.use_device(device)
    # 本地训练本身不设种子，dataloader 的 shuffle / 增强会跟着全局种子走。
    # 不固定的话，"换 --seed 复标"就没法区分是载荷变了还是采样的批次变了。
    set_seed(seed)
    print("[calib] 种子 %d（换 --seed 复标可估 τ 的不确定度）" % seed)
    img = int(C.get(cfg, "model.img_size"))
    root = C.resolve(C.get(cfg, "project.run_root"))
    out_dir = os.path.join(root, args.tag)
    os.makedirs(out_dir, exist_ok=True)

    ck = args.ckpt or os.path.join(out_dir, "pretrain.pth")
    server = Server(cfg, device=str(device), args=origapi.build_args(crop_size=[img, img]))
    if os.path.isfile(ck):
        server.load(ck)
        print("[calib] 权重 %s" % ck)
    else:
        print("[calib] !! 没找到 %s，用随机权重（只能验证脚本能跑，数字没意义）" % ck)

    domains = Da.build_domains(cfg, img, limit=int(C.get(cfg, "data.limit", 0) or 0), verbose=False)
    if not domains:
        raise SystemExit("没有可用业务线")

    # admit 集是 gain 的唯一来源。它小不等于配置错——Columbia 全量才 160 张、
    # COVERAGE/DSO 各 100 张，按 admit_frac=0.15 就只能分出 15~24 张。
    # 要区分"被 data.limit 截断"与"数据集本来就小"，两者的处置完全不同。
    n_admit = {n: len(d["split"]["admit"]) for n, d in domains.items()}
    n_total = {n: len(d["pairs"]) for n, d in domains.items()}
    lim = int(C.get(cfg, "data.limit", 0) or 0)
    truncated = lim > 0 and any(k <= lim for k in n_total.values())
    print("[calib] admit 集：%s" % "  ".join("%s=%d/%d" % (n, k, n_total[n])
                                             for n, k in n_admit.items()))
    small = [n for n, k in n_admit.items() if k < 50]
    if small:
        if truncated:
            print("[calib] !! data.limit=%d 把数据截断了（%s 的 admit 只有 %s 张）。"
                  "正式标定请设 data.limit: 0" % (lim, small, [n_admit[n] for n in small]))
        else:
            print("[calib] 注意：%s 的 admit < 50 张，这是数据集总量小导致的（不是配置错）。"
                  % small)
            print("[calib]   gain 的图间方差会更大，但真载荷与对照用的是**同一批 admit 图**，"
                  "共模偏差互相抵消，所以")
            print("[calib]   看 real_min / noise_max 的比值比看 τ 的绝对值可靠；"
                  "想压低估计误差就加 --null-draws。")

    cmap = D.build_channel_map(server.model, stages=C.get(cfg, "delta.stages"),
                               include_downsample=bool(C.get(cfg, "delta.include_downsample")),
                               include_prompt=bool(C.get(cfg, "delta.include_prompt")))
    bs = int(args.batch or C.get(cfg, "eval.batch_size", 4))
    nw_train = int(C.get(cfg, "recipe.num_workers", 0))
    nw = int(args.workers) if args.workers is not None else nw_train
    lt = bool(C.get(cfg, "eval.logit_threshold"))
    metric = str(C.get(cfg, "delta.admit_metric", "bce_bal"))
    rho = float(C.get(cfg, "delta.rho"))
    alpha = float(C.get(cfg, "delta.alpha"))

    hr("标定 admit_tau（单位：%s 口径的 gain，越大越好）" % metric)
    print("[calib] 上行面：%s" % cmap.describe())

    base_state = {k: v.clone() for k, v in server.state.items()}
    rows, real, nulls = [], [], []
    # 逐域存档：全局 noise_max 是 50 份对照里的极值，事后一定会问"这个极值来自哪一域"。
    # 只存一个 max 的话，这个问句就没法回答（上一轮就吃过这个亏）。
    per_dom = {}
    for i, (name, d) in enumerate(domains.items()):
        score_base = score_from_metrics(
            server.score(d["admit"], batch_size=bs, num_workers=nw, logit_threshold=lt,
                         with_img_metrics=False), metric)
        E.local_train(server.model, d["train"], baseline_state=base_state,
                      epochs=local_epochs,
                      lr_strategy=list(C.get(cfg, "recipe.lr_strategy")),
                      decay_step=max(1, int(C.get(cfg, "recipe.num_epochs", 40))
                                     // max(1, int(C.get(cfg, "recipe.learning_step", 5)))),
                      batch_size=int(C.get(cfg, "federated.batch_size")),
                      num_workers=nw_train, device=str(device),
                      loss_scope=str(C.get(cfg, "recipe.loss_scope", "batch")),
                      verbose=False, tag=name + "/calib")
        pl = D.build_payload(server.model, base_state, cmap, rho=rho,
                             dtype=str(C.get(cfg, "delta.dtype")),
                             signal=str(C.get(cfg, "delta.signal")), seed=seed + i)
        server.load_state(base_state)

        def _gain(payload) -> float:
            snap = D.snapshot(server.model, payload)
            try:
                D.apply_payload(server.model, payload, alpha=alpha)
                return score_from_metrics(
                    server.score(d["admit"], batch_size=bs, num_workers=nw,
                                 logit_threshold=lt, with_img_metrics=False), metric) - score_base
            finally:
                D.restore(server.model, snap)

        g_real = _gain(pl)
        real.append(g_real)
        ctrls = [D.permute_payload(pl, seed=100 + k) for k in range(args.null_draws)]
        ctrls += [D.gaussian_payload(pl, seed=200 + k) for k in range(args.null_draws)]
        g_null = [_gain(p) for p in ctrls]
        nulls += g_null
        per_dom[name] = {"real": float(g_real),
                         "null_max": float(np.max(np.abs(g_null))),
                         "null_mean": float(np.mean(g_null)),
                         "null": [float(x) for x in g_null]}
        rows.append([name, f(g_real, 6), f(max(abs(x) for x in g_null), 6),
                     f(float(np.mean(g_null)), 6), "%s" % [f(x, 5) for x in g_null],
                     f(pl["meta"]["n_bytes"] / 1048576.0, 2)])

    for line in table(["业务线", "真 gain", "噪声 max|gain|", "噪声均值", "各次对照", "载荷 MB"],
                      rows, rights=[False, True, True, True, False, True]):
        print(line)

    names = list(domains.keys())
    real_arr = np.asarray([x for x in real if np.isfinite(x)])
    null_arr = np.asarray([x for x in nulls if np.isfinite(x)])
    noise = float(np.max(np.abs(null_arr))) if null_arr.size else 0.0
    tau = 1.25 * noise
    weakest = float(np.min(real_arr)) if real_arr.size else float("nan")

    print("\n[calib] 噪声底：%d 份对照，max|gain|=%.6f，std=%.6f"
          % (len(null_arr), noise, float(np.std(null_arr)) if null_arr.size > 1 else 0.0))
    # τ 取的是极值（max），极值估计对样本数和重尾都敏感。这里用"高斯下 n 个样本的
    # 极值期望 ≈ √(2 ln n)·σ"做标尺：远高于它就说明有离群对照，τ 会被那一份抬走。
    sd = float(np.std(null_arr)) if null_arr.size > 1 else 0.0
    if null_arr.size >= 3 and sd > 0:
        absn = np.sort(np.abs(null_arr))[::-1]
        sec = float(absn[1])
        exp = math.sqrt(2.0 * math.log(null_arr.size))
        print("[calib] 稳健性：max/std = %.2fσ（%d 份对照，极值期望 ≈ %.2fσ），第二大 %.2fσ"
              % (noise / sd, null_arr.size, exp, sec / sd))
        if noise / sd > 1.4 * exp:
            print("[calib] !! max 远高于极值期望：对照里有离群/重尾，τ 被单份对照抬走。"
                  "先看那一份是 permute 还是 gauss，别直接照抄 τ。")
        elif sec < 0.6 * noise:
            print("[calib] !! 第二大只有 max 的 %.0f%%：τ 由单独一份对照决定，"
                  "建议 --null-draws 加倍重标（对照不占数据，只多算几次前向）。"
                  % (100.0 * sec / noise))

    # 准入门槛的作用是"把无信息/有害的载荷挡在外面"，不是"把所有真客户端都收下"。
    # 所以判据要看**正增益**那一侧：某个域本地训 1 个 epoch 都没能带来改善（gain≤0），
    # 该域被拒是正确行为，不该因此否定整次标定。
    pos = [g for g in real if np.isfinite(g) and g > 0]
    weakest_pos = float(min(pos)) if pos else float("nan")
    rejected = [nm for nm, g in zip(names, real) if not np.isfinite(g) or g < tau]
    acc = int(np.sum(real_arr >= tau))
    fa = int(np.sum(np.abs(null_arr) >= tau))
    # 刀口检测：τ 是按"最坏的那一份噪声"定的，所以总有真客户恰好压在 τ 附近。
    # 余量薄的域换个 seed / 重标一次就可能被拒——代价只是少一个参与方（不是安全问题），
    # 但参与方名单会悄悄变化、前后两次实验对不上号，必须点出来。
    margin = [(nm, g, g / tau) for nm, g in zip(names, real)
              if np.isfinite(g) and tau > 0 and g >= tau]
    knife = [x for x in margin if x[2] < 1.2]

    if not pos:
        print("[calib] !! 全部业务线的真增益都 ≤ 0（最弱 %.6f）：本地训练没有带来任何改善，"
              "标不了 τ。" % weakest)
        print("[calib]    先跑 `python fed_train.py --stage probe` 看是不是没学到（极性/学习率/掩膜）。")
        print("[calib] -> 不给建议值（此时写任何 τ 都是猜的）")
    else:
        if weakest_pos >= 2.0 * noise:
            print("[calib] 建议写进 fed_config.yaml：delta.admit_tau: %.6f  "
                  "（= 最弱正增益 %.6f 的 %.0f%%）"
                  % (tau, weakest_pos, 100.0 * tau / max(weakest_pos, 1e-12)))
        else:
            print("[calib] !! 最弱正增益 %.6f 只有噪声底 %.6f 的 %.2f 倍：余量薄。"
                  % (weakest_pos, noise, weakest_pos / max(noise, 1e-12)))
            print("[calib]    先用 --local-epochs 2 重标一次（本地步数翻倍会让 ΔW 更有方向性；"
                  "注意：调 α 没用，"
                  "对照载荷保持了同一个 ΔW 的范数，α 会等比放大 gain 和噪声）。")
            print("[calib]    仍不改善就用 τ=%.6f —— 被拒的域本来就是这个数据集撑不起来的，"
                  "拒绝是正确行为。" % tau)
        print("[calib] 该 τ 下：接受 %d/%d 个真客户，误收 %d/%d 份噪声对照"
              % (acc, real_arr.size, fa, null_arr.size))
        if margin:
            print("[calib] 接受侧余量（gain/τ）：%s"
                  % "、".join("%s %.2f×" % (nm, r) for nm, _g, r in margin))
        if knife:
            print("[calib] !! %s 只有 %.2f× 的余量（刀口上）：这一轮能进，重标一次未必还能进。"
                  % ("、".join(nm for nm, _g, _r in knife), min(r for _n, _g, r in knife)))
            print("[calib]    想让它稳定通过，就压 τ 的估计误差：`--null-draws 200` 重标"
                  "（对照不占数据），或把这几域 `--local-epochs 2`。"
                  "别为了保它去手工下调 τ —— 那等于放宽误收。")
        if rejected:
            detail = "、".join("%s(gain %+.6f)" % (nm, g) for nm, g in zip(names, real)
                              if (not np.isfinite(g)) or g < tau)
            print("[calib] 会被拒的业务线：%s" % detail)
            bad = [nm for nm, g in zip(names, real) if np.isfinite(g) and g <= 0]
            if bad:
                print("[calib]   其中 %s 的增益 ≤ 0：本地训练反着帮倒忙，拒掉是对的"
                      "（数据量/步数不足以产生能上行的方向）" % "、".join(bad))
        if fa:
            print("[calib] 想全压掉对照：τ 提到 %.6f（再确认没把真客户一起压掉）"
                  % (1.05 * float(np.max(np.abs(null_arr)))))

    dump_json(os.path.join(out_dir, "calib.json"),
              {"metric": metric, "rho": rho, "alpha": alpha, "real": real, "null": nulls,
               "noise_max": noise, "noise_std": sd, "tau": tau, "rejected": rejected,
               # 把"τ 是怎么估出来的"一起存档：只有 noise_max 的话，事后没法判断
               # 这个 τ 是被一份离群对照抬起来的，还是真有那么厚的尾巴。
               "null_n": int(null_arr.size),
               "max_over_std": (noise / sd) if sd > 0 else None,
               "expected_extreme": (math.sqrt(2.0 * math.log(null_arr.size))
                                    if null_arr.size >= 3 else None),
               "n_accepted": acc,
               "margin": {nm: float(r) for nm, _g, r in margin},
               # 标定工况写进文件：换了一批参数就要重标，事后必须能对上号
               "setup": {"ckpt": ck, "img_size": int(img),
                         "data_limit": C.get(cfg, "data.limit"),
                         "local_epochs": local_epochs,
                         "domains": C.get(cfg, "data.domains"),
                         "n_admit": n_admit, "seed": seed,
                         "null_draws": args.null_draws},
               "tau_suggest": (tau if np.isfinite(weakest_pos) and weakest_pos > 0 else None)})
    print("\n[calib] 明细：%s" % os.path.join(out_dir, "calib.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
