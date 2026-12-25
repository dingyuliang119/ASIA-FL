#!/usr/bin/env python
"""fed_train_fl.py —— 外部联邦学习方法对比的**独立入口**（论文 4.2 节补充）。

与 fed_train.py 的关系（2026-12-22 定）
--------------------------------------
fed_train.py / fed/engine.py **一行未改**。本入口做的事：
  1. 先把对比方法专属参数（--fed-baseline / --fedprox-mu / --feddyn-alpha /
     --feddyn-gamma / --fedmask-rho）从 argv 摘出来（base.parse_args 不认识它们）；
  2. 在**本进程内**把 base.run_federated 替换为 fed.fl_baselines.run_federated_fl
     （monkeypatch 只影响本进程，fed_train.py 文件不变）；
  3. 其余参数解析 / 预训练载入 / 数据装配 / 评估 / summary.json 写盘全部复用
     base.main 的原流程 —— 各臂仍是独立 tag 目录，产物格式与 FEDAVG 臂一致；
  4. 方法级汇总单独写 runs_fed/<tag>/summary_fl.json（不混入主实验的汇总）。

用法
----
    python fed_train_fl.py --stage fed --config fed_config_casia1_unet_quick.yaml \
        --tag u_c1q_fl_fedprox --rounds 10 --fed-protocol fedavg \
        --fed-baseline fedprox --fedprox-mu 0.01

    方法取值：none | fedprox | scaffold | feddyn | fedmask
      none = 纯 FedAvg 复跑（新 tag u_c1q_fl_fedavg，与四臂同源配置，带逐轮曲线）
    超参默认：μ=0.01，α0=0.1，γ=1.0，ρ=0.2（ρ 与 delta.rho 同口径，通信量可比）
    逐轮曲线：默认开启，写 runs_fed/<tag>/curve.json（--no-curve 关闭）

注意
----
  * 必须配 --fed-protocol fedavg（对比方法都定义在整模型上传协议上）；
  * 预训练权重与 FedAvg 臂同一份（run_fl_baselines.sh 有 sha1 校验）；
  * --resume：scaffold/feddyn 的跨轮状态存于 fedmethod_state.pt，自动恢复。
"""

from __future__ import annotations

import argparse
import sys

import fed_train as base
from fed.fl_baselines import run_federated_fl


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--fed-baseline", required=True,
                     choices=["none", "fedprox", "scaffold", "feddyn", "fedmask"],
                     help="none=纯 FedAvg 复跑（与其他四臂同源配置 + 逐轮曲线，"
                          "供收敛曲线图与对比表用，不碰原 u_c1q_fedavg 臂）")
    pre.add_argument("--fedprox-mu", type=float, default=0.01)
    pre.add_argument("--feddyn-alpha", type=float, default=0.1)
    pre.add_argument("--feddyn-gamma", type=float, default=1.0)
    pre.add_argument("--fedmask-rho", type=float, default=0.2)
    pre.add_argument("--scaffold-beta", type=float, default=1.0,
                     help="SCAFFOLD 控制变量阻尼：grad ← grad + β(c − c_i)。"
                          "Adam 下修正项与数据梯度同量级会扭曲步进方向，需 β<1")
    pre.add_argument("--no-curve", dest="no_curve", action="store_true",
                     help="关闭逐轮公共指标评估（curve.json），只训练")
    pre_args, rest = pre.parse_known_args(argv)

    unknown = [a for a in rest if a.startswith("--fed-baseline") or a.startswith("--fedprox")
               or a.startswith("--feddyn") or a.startswith("--fedmask")
               or a.startswith("--scaffold")]
    if unknown:
        print("[fl] !! 未识别的方法参数将被忽略：%s" % unknown, flush=True)

    if "--fed-protocol" not in rest and "-fed-protocol" not in " ".join(rest):
        rest = rest + ["--fed-protocol", "fedavg"]
        print("[fl] 未显式给 --fed-protocol，自动按 fedavg（对比方法定义在整模型协议上）",
              flush=True)

    # 进程内替换 run_federated（fed_train.py 文件本身不改）；
    # 闭包捕获本进程解析出的方法与超参。
    def _run_federated_fl(cfg, args, server, domains, out_dir):
        return run_federated_fl(cfg, args, server, domains, out_dir,
                                method=pre_args.fed_baseline,
                                prox_mu=pre_args.fedprox_mu,
                                feddyn_alpha0=pre_args.feddyn_alpha,
                                feddyn_gamma=pre_args.feddyn_gamma,
                                fedmask_rho=pre_args.fedmask_rho,
                                scaffold_beta=pre_args.scaffold_beta,
                                per_round_eval=not pre_args.no_curve)

    base.run_federated = _run_federated_fl
    return base.main(rest)


if __name__ == "__main__":
    sys.exit(main())
