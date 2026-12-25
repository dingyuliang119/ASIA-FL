#!/usr/bin/env python
"""fed_train.py —— 在 Convnext_our 之上做联邦训练。

用法
----
    python fed_train.py --stage all                     # 预训练 + 联邦 + 评估
    python fed_train.py --stage all --smoke             # 2 分钟链路自检（CPU 也能跑）
    python fed_train.py --stage pretrain                # 只跑服务端预训练
    python fed_train.py --stage fed                     # 只跑联邦轮次（接着已有权重）
    python fed_train.py --stage eval                    # 只评估已有全局权重
    python fed_train.py --stage all --export-official   # 额外导出到
                                                        # checkpoint/Convnext_checkpoint/Convnext.pth
                                                        # 之后 `python test_Convnext_HR.py` 可直接跑

流程（一轮）
-----------
    基线 W ──┬─ 客户端1 本地训 E 轮 → ΔW₁ ─┐
             ├─ 客户端2 本地训 E 轮 → ΔW₂ ─┤ 各自在**干净基线**上试注入 + 打分
             └─ ...                        ┘ → 双阈值准入 → W ← W + α·ΣΔW_accepted

    注意两个"分开"：① 客户端训练都从同一份基线出发（不上传整模型，所以不会互相覆盖）；
    ② 判定用 admit 分片、报告用 test 分片（不用测试集选模型）。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
from typing import Dict, List, Optional

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fed import config as C
from fed import data as Da
from fed import delta as D
from fed import engine as E
from fed import origapi
from fed import utils as U
from fed.admit import DeltaAdmitter, admit_table
from fed.losses import is_loss_metric, score_from_metrics
from fed.recal import online_tau
from fed.server import Server

SMOKE = {
    "model.img_size": 96,
    "data.limit": 24,
    "data.min_test": 6,
    "server_pretrain.epochs": 1,
    "server_pretrain.max_per_epoch": 24,
    "federated.rounds": 2,
    "federated.local_epochs": 1,
    "federated.batch_size": 4,
    "recipe.batch_size": 4,
    "eval.batch_size": 4,
    "eval.official": False,
}


# --------------------------------------------------------------------- 参数
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ConvNeXt 联邦训练（ΔW 稀疏通道 + 双阈值准入）")
    ap.add_argument("--config", default="fed_config.yaml")
    ap.add_argument("--stage", default="all",
                    choices=["all", "pretrain", "fed", "eval", "probe", "local"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true", help="小尺寸/小数据，跑通链路用")
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="每个业务线最多取多少张")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--local-epochs", type=int, default=None)
    ap.add_argument("--upload-every", type=int, default=None, help="每 E 轮上行一次")
    ap.add_argument("--rho", type=float, default=None, help="上行通道比例")
    ap.add_argument("--alpha", type=float, default=None, help="注入步长")
    ap.add_argument("--admit-tau", default=None,
                    help="准入绝对门槛；写 auto = 自动读 runs_fed/<tag>/calib.json 的 tau"
                         "（推荐：换预训练/换 local_epochs 后必须重标）")
    ap.add_argument("--admit-rho", type=float, default=None, help="准入相对门槛")
    ap.add_argument("--agg", default=None, choices=["sum", "mean"],
                    help="本轮多份载荷怎么合并：sum = W+α·ΣΔW（旧行为，k 份就是 k 倍"
                         "单份步长，k 每轮变 → 隐含学习率在 1~2× 之间跳）｜"
                         "mean = 按通道计数平均 W+α·(ΣΔW)/n_c（步长与 k 无关，"
                         "提交的效果≈单份被验证的效果）。不写 = 读配置（缺省 sum）")
    ap.add_argument("--commit-clip", type=float, default=None,
                    help="per-tensor trust region：‖Δ̄‖₂ ≤ clip·‖W_base‖₂，超了整张量等比缩"
                         "（只缩不放、不改方向）。0 = 关（默认）。它管单轮改动上限，与 --agg 互补")
    ap.add_argument("--fed-protocol", default=None, choices=["delta", "fedavg"],
                    help="协议：delta（默认，ΔW 稀疏通道 + 准入注入，本文方法）｜"
                         "fedavg（标准 FedAvg 对照：客户端上传整模型，服务端按样本量加权平均；"
                         "不看 delta.*、不标 τ，只沿用 federated.* 与训练超参）")
    ap.add_argument("--fedavg-weight", default=None, choices=["data", "uniform"],
                    help="FedAvg 基线的客户端权重：data=按各域 train 样本数加权（标准 FedAvg）｜"
                         "uniform=等权（默认跟随配置，缺省 data）")
    ap.add_argument("--admit-gate", default=None, choices=["on", "off"],
                    help="准入筛选开关：on（默认）= 双阈值筛选；off = 全收对照"
                         "（gain 照算照记但不设门槛，用来隔离『筛选』本身的贡献）")
    ap.add_argument("--lambda-dice", type=float, default=None,
                    help="区域重叠项 dice 的权重，写 recipe.lambda_dice。**从本轮起"
                         "预训练与联邦本地训练都会读它**（此前只接了预训练，联邦写 0.5 也无效）。"
                         "0 = 旧行为；建议 0.3~1.0 配 dice_mode: image")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--deterministic", action="store_true",
                    help="关掉 cuDNN 非确定性卷积：同一份权重重测得分可复现"
                         "（打分噪声底会降到 0，速度略降）")
    ap.add_argument("--clients", default="", help="只跑这些业务线，逗号分隔")
    ap.add_argument("--ckpt", default="", help="全局权重路径（默认 runs_fed/<tag>/global.pth）")
    ap.add_argument("--no-pretrain-load", action="store_true", help="不载预训练权重（随机初始化）")
    ap.add_argument("--export-official", action="store_true",
                    help="导出到 checkpoint/Convnext_checkpoint/Convnext.pth（原测试脚本读这里）")
    ap.add_argument("--no-upper", action="store_true", help="不跑本地上限参照（省时间）")
    ap.add_argument("--save-local", action="store_true",
                    help="把本地独训模型存盘（local_<域>.pth）——R2『local-only』行的评估素材；"
                         "--stage local 恒存盘，fed/all 阶段加了才存")
    ap.add_argument("--resume", action="store_true",
                    help="--stage fed 时续训：载入已有的 global.pth（默认**不**载，"
                         "一律从 pretrain.pth 起跑，避免上一次的半成品被静默继承）")
    ap.add_argument("--quiet-local", action="store_true", help="不打每个 batch 的本地训练日志")
    # 预训练这两个开关不改配置就能覆盖：6 个 epoch 对 6890 张的 CASIA2 明显不够，
    # 而"验证集已修好 → bce_bal 重新有意义"这件事要配合足够轮数才能体现。
    ap.add_argument("--pretrain-epochs", type=int, default=None,
                    help="覆盖 server_pretrain.epochs（默认取配置，现为 6）")
    ap.add_argument("--pretrain-select-by", default=None,
                    choices=["bce_bal", "bce", "miou", "f1", "img_f1", "acc",
                             "soft_dice", "img_auc_soft", "iou_fg", "iou_fg_t",
                             "iou_fg_best", "iou_fg_best_t", "tr_iou_fg", "tr_kappa"],
                    help="覆盖 server_pretrain.select_by（默认 bce_bal）。"
                         "iou_fg_t_best / iou_fg_best_t = 扫阈值后的 IoU 上限（需 sweep_thr）。"
                         "tr_* = 训练集固定探针上的拟合度（需 --pretrain-train-probe>0），"
                         "阶段 1 验收口径用它选模")
    ap.add_argument("--pretrain-samples-per-epoch", type=int, default=None,
                    help="一个 epoch 抽多少样本（默认 0 = 按数据集大小 = 原 train.py 口径）。"
                         "注意原脚本的 train_num=160000 是没被使用的死字段："
                         "`Finetune_TrainData.__len__` 返回的是 alllist.txt 行数。"
                         "填 160000 会把 1 epoch 放大成 6667 step，与原来差 278 倍")
    ap.add_argument("--pretrain-train-probe", type=int, default=None,
                    help="每个 epoch 额外量一遍训练集固定子集（张数；0=关）。"
                         "用来区分「连训练集都没拟合」和「拟合了但泛化不了」——"
                         "history 里其它指标全来自验证集，读不出这个区别")
    ap.add_argument("--pretrain-batch-size", type=int, default=None,
                    help="覆盖 server_pretrain.batch_size（同时同步 recipe.batch_size）。"
                         "提分辨率后会先撞显存：bs 是唯一必须跟着 img_size 改的量，"
                         "给它一个开关，OOM 时降档不用改 yaml（改 yaml 会让 config_sha1 变、"
                         "两个 run 的配方对不上）")
    ap.add_argument("--head-edge", default=None, choices=["on", "off"],
                    help="head=unet 时在 /4 接一条轻量门控分支：g=sigmoid(conv1x1(p))，"
                         "p←g*p+(1-g)*f1（同级编码器特征），仅 dec_dim+1 = 129 参数。"
                         "默认跟随配置 model.head_edge；本开关用于在同一份 yaml 上做单变量 A/B"
                         "（改 yaml 会改 config_sha1，两个 run 的配方就对不上了）")
    ap.add_argument("--head-mid", type=int, default=None,
                    help="解码头**输出层**的中间宽度（默认跟随 model.head_mid，缺省 0）。"
                         "0 = 原来的单层 1×1（refine=x2 时只有 65 个参数，占解码头 0.009%%，"
                         "扫阈值 IoU 会从 0.35 跳到 0.85，说明判决面几乎不承担学习）；"
                         "32 = cin→32 的 3×3 + GELU + 32→1 的 3×3（18,753 参数，感受野 5×5）。"
                         "在同一份 yaml 上做单变量 A/B，改 yaml 会让 config_sha1 变")
    ap.add_argument("--head-edge-g0", type=float, default=None,
                    help="门控起始值 g0（0~1，默认跟随配置 model.head_edge_g0，缺省 0.5）。"
                         "0.5 = 起点 p'=0.5p+0.5f1，第 0 步就偏离 head_edge=off 的 baseline；"
                         "0.95 = 起点 p'≈p，与 baseline 数值重合，差异才可归因于门控学习。"
                         "代价是门控梯度按 g0(1-g0) 缩小（0.5→0.25, 0.95→0.0475），"
                         "太接近 1 会推不动它")
    ap.add_argument("--pretrain-lr-schedule", default=None, choices=["faithful", "spread"],
                    help="faithful（默认）= 原仓库语义 lr_decay_step=800//5=160，"
                         "与本次 epoch 数无关；spread = 5 档铺满本次训练（短预算下才能退火）")
    ap.add_argument("--pretrain-lambda-dice", type=float, default=None,
                    help="预训练损失里的 dice 权重（默认 0 = 逐位复刻原 train.py，它把 dice 注释掉了）。"
                         "原代码是没有区域重叠项的平衡 BCE，训练出来的概率在 0.5 处系统性超报，"
                         "这也正是 IoU 上不去的直接原因之一；给 0.5 会直接优化重叠度。"
                         "写完 recipe.lambda_dice 后**联邦本地训练也会读它**，与 --lambda-dice 等价")
    ap.add_argument("--pretrain-no-authentic", action="store_true",
                    help="预训练只喂篡改图、不混 Authentic/ 真图（消融用）。"
                         "5 条业务线本身 neg 为空，所以这个开关只动 pretrain")
    ap.add_argument("--pretrain-split", default=None,
                    choices=["stride", "group", "insample"],
                    help="预训练 train/val 切分方式。stride=按图等距切（默认，论文口径；"
                         "同一原图的多个篡改变体会跨到验证集，val 分数偏高）；"
                         "group=按原图分组切（验证集的原图不出现在训练集，canary 用这个）；"
                         "insample=验证集就是训练集子集（**仅用于与原 train.py 对口径**，"
                         "原脚本训练集=测试集，能力对照必须同口径比）")
    ap.add_argument("--pretrain-val-frac", type=float, default=None,
                    help="验证集占预训练源的比例（默认 0.05）。group + 0.005 可在 CASIA2 上"
                         "同时做到'源图不相交'与'训练集同 stride 5%% 同量'")
    ap.add_argument("--pretrain-subset-frac", type=float, default=None,
                    help="阶段 2：只用一部分训练数据（模拟联邦里客户端本地的数据量）。"
                         "按源图组整组抽，验证集保持不变；1.0 = 全量（默认）")
    ap.add_argument("--grid-ratio", type=float, default=None,
                    help="输出头网格比例，覆写 model.grid_ratio（仅 legacy 头有效）。"
                         "0.25 = 修复版（256→64、512→128）；0.1875 = 写死 48×48 的历史口径，"
                         "用于逐位复现 casia1_v1_fit / v6 / v7 那批旧 run。"
                         "网格 A/B 用它，比复制一份 yaml 更安全（config_sha1 不变）")
    ap.add_argument("--pretrain-init", default=None,
                    help="预训练前加载的权重文件。默认不加载（= 与原 train.py 首次运行同起点）。"
                         "checkpoint/Convnext_checkpoint/Convnext.pth 是历史训练产物，"
                         "加载它等于从旧结果续训，只在刻意复现该行为时使用")
    return ap.parse_args(argv)


def build_cfg(args) -> dict:
    cfg = C.load_config(C.resolve(args.config))
    if args.smoke:
        for k, v in SMOKE.items():
            C.set_(cfg, k, v)
    for key, val in (("model.img_size", args.img_size), ("data.limit", args.limit),
                     ("federated.rounds", args.rounds),
                     ("federated.local_epochs", args.local_epochs),
                     ("federated.upload_every", args.upload_every),
                     ("delta.rho", args.rho), ("delta.alpha", args.alpha),
                     ("delta.admit_tau", args.admit_tau),
                     ("delta.admit_rho", args.admit_rho),
                     ("delta.agg", args.agg),
                     ("delta.commit_clip", args.commit_clip),
                     ("delta.admit_gate", args.admit_gate),
                     ("federated.protocol", args.fed_protocol),
                     ("federated.fedavg_weight", args.fedavg_weight),
                     ("recipe.lambda_dice", args.lambda_dice),
                     ("recipe.seed", args.seed), ("federated.seed", args.seed),
                     ("server_pretrain.epochs", args.pretrain_epochs),
                     ("server_pretrain.select_by", args.pretrain_select_by)):
        if val is not None:
            C.set_(cfg, key, val)
    if args.clients:
        C.set_(cfg, "data.domains", [x.strip() for x in args.clients.split(",") if x.strip()])
    # 输出网格：cfg 里改了还不够 —— `origapi.build_model()` 读的是 `C.grid_ratio()`
    # 这份**运行时**值（load_config 时才同步），只 set_ 不 set_grid_ratio 会静默用旧值。
    _gv = getattr(args, "grid_ratio", None)
    if _gv is not None:
        C.set_(cfg, "model.grid_ratio", float(_gv))
        C.set_grid_ratio(float(_gv))
        print("[config] --grid-ratio %.4f → 输出网格 256→%d, 512→%d"
              % (float(_gv), round(256 * float(_gv)), round(512 * float(_gv))), flush=True)
    # 解码头 /4 门控分支：同 grid_ratio，`build_model()` 读的是 C.head_cfg() 这份运行时值，
    # 只改 cfg 不调 set_head_cfg 会静默用旧结构建网（而且不报错，权重键还会对不上）。
    _he = getattr(args, "head_edge", None)
    if _he is not None:
        _on = str(_he).lower() == "on"
        C.set_(cfg, "model.head_edge", _on)
        C.set_head_cfg(edge=_on)
        print("[config] --head-edge %s → /4 门控分支%s"
              % (_he, "开（129 参数）" if _on else "关"), flush=True)
    _hm2 = getattr(args, "head_mid", None)
    if _hm2 is not None:
        if int(_hm2) < 0:
            raise SystemExit("--head-mid 不能为负，收到 %r" % (_hm2,))
        C.set_(cfg, "model.head_mid", int(_hm2))
        C.set_head_cfg(head_mid=int(_hm2))
        _hc2 = C.head_cfg()
        # 输出层的输入通道跟着 refine 走：off=dec_dim、x2=64、x4=32。
        # 写死成 64 的话，off/x4 两条分支报出来的增量就是错的。
        _cin2 = (int(_hc2["dec_dim"]) if _hc2["refine"] == "off"
                 else 64 if _hc2["refine"] == "x2" else 32)
        _n0_2 = _cin2 + 1                                    # 单层 1×1 的参数
        _n1_2 = (_cin2 * int(_hm2) * 9 + int(_hm2)) + (int(_hm2) * 9 + 1)
        print("[config] --head-mid %d → 输出层%s（cin=%d）"
              % (int(_hm2), ("保持单层 1×1，%d 参数" % _n0_2) if int(_hm2) <= 0
                 else ("换成两层 3×3：cin→%d→1，%d 参数，比原来 +%d"
                       % (int(_hm2), _n1_2, _n1_2 - _n0_2)), _cin2),
              flush=True)
        if _hc2["kind"] != "unet":
            print("[config] 注意：head=%s 时 head_mid 不生效（legacy 头走 Fusion_block）"
                  % _hc2["kind"], flush=True)
    _g0 = getattr(args, "head_edge_g0", None)
    if _g0 is not None:
        if not (0.0 < float(_g0) < 1.0):
            raise SystemExit("--head-edge-g0 必须在 (0,1) 开区间，收到 %r" % (_g0,))
        C.set_(cfg, "model.head_edge_g0", float(_g0))
        C.set_head_cfg(edge_g0=float(_g0))
        print("[config] --head-edge-g0 %.3f → 门控起始 p'=%.3fp+%.3ff1%s"
              % (float(_g0), float(_g0), 1.0 - float(_g0),
                 "" if bool(C.head_cfg().get("edge")) else "（注意：head_edge 没开，本项不生效）"),
              flush=True)
    # tr_* 选模依赖训练探针；探针为 0 时 history 里根本没有 tr_iou_fg，排序键全是 NaN，
    # _score_tuple 会把 NaN 兜成 -1e18 → 每轮都是"最优"，最后静默存下第 1 轮。
    _sb = str(C.get(cfg, "server_pretrain.select_by", "bce_bal") or "bce_bal").lower()
    _pk = getattr(args, "pretrain_train_probe", None)
    _pk = int(_pk) if _pk is not None else int(C.get(cfg, "server_pretrain.train_probe", 0) or 0)
    if _sb.startswith("tr_") and _pk <= 0:
        raise SystemExit(
            "[config] select_by=%s 需要训练探针：请加 `--pretrain-train-probe 240`"
            "（或把 server_pretrain.train_probe 设成 >0），否则选模每天都会落到第 1 轮。" % _sb)
    if getattr(args, "pretrain_no_authentic", False):
        C.set_(cfg, "server_pretrain.include_authentic", False)
    if getattr(args, "pretrain_split", None):
        C.set_(cfg, "server_pretrain.val_split", args.pretrain_split)
    if getattr(args, "pretrain_val_frac", None):
        C.set_(cfg, "server_pretrain.val_frac", float(args.pretrain_val_frac))
    if getattr(args, "pretrain_subset_frac", None) is not None:
        C.set_(cfg, "server_pretrain.subset_frac", float(args.pretrain_subset_frac))
    if getattr(args, "pretrain_train_probe", None) is not None:
        C.set_(cfg, "server_pretrain.train_probe", int(args.pretrain_train_probe))
    if getattr(args, "pretrain_samples_per_epoch", None):
        C.set_(cfg, "server_pretrain.samples_per_epoch",
               int(args.pretrain_samples_per_epoch))
    if getattr(args, "pretrain_lr_schedule", None):
        C.set_(cfg, "recipe.lr_schedule", args.pretrain_lr_schedule)
    if getattr(args, "pretrain_lambda_dice", None) is not None:
        if args.lambda_dice is not None and abs(float(args.lambda_dice) - float(args.pretrain_lambda_dice)) > 1e-12:
            print("[config] !! --lambda-dice=%.4g 与 --pretrain-lambda-dice=%.4g 都给了且不同，"
                  "以 --pretrain-lambda-dice 为准（两者写的是同一个 recipe.lambda_dice）"
                  % (args.lambda_dice, args.pretrain_lambda_dice), flush=True)
        C.set_(cfg, "recipe.lambda_dice", float(args.pretrain_lambda_dice))
    # bs 只在 pretrain 里被读 server_pretrain.batch_size；recipe.batch_size 用于
    # origapi.build_args(train_bs=...)，两个不改一起就会出现"预训练 bs 8、logging 说 24"。
    if getattr(args, "pretrain_batch_size", None):
        _bs = int(args.pretrain_batch_size)
        if _bs <= 0:
            raise SystemExit("[config] --pretrain-batch-size 必须 >0（收到 %d）" % _bs)
        C.set_(cfg, "server_pretrain.batch_size", _bs)
        C.set_(cfg, "recipe.batch_size", _bs)
    # --------------------------------------------------------------- 启动横幅
    # 把"这一轮到底按什么在跑"钉在日志开头。起因（2026-12-14）：一行 [pretrain] 里
    # 同时出现 select_by=bce_bal、训练集 IoU 恒为 —、没有 [@阈值→IoU]，三项全是
    # fed/config.py 的 DEFAULTS —— 说明配置整份没被读进来。但日志里没有任何一行
    # 能直接证实这件事，只能靠"认出默认值"反推，而且很容易被误读成
    # "选模键为什么不是 iou_fg_t"这种参数问题。
    _cfp = C.resolve(args.config)
    _ok_c = os.path.isfile(_cfp)
    _sp = C.get(cfg, "server_pretrain", {}) or {}
    _srcs = [s for s in (_sp.get("sources") or []) if isinstance(s, dict)]
    _sn = "+".join(str(s.get("root", s.get("kind", "?"))) for s in _srcs) or "!! 空"
    print("[config] 配置文件 %s（%s）"
          % (_cfp, "已读入" if _ok_c else
             "!! 不存在 → 全部走内置默认值，下方的值都不是你配的"), flush=True)
    print("[config] 预训练源 %s（%d 个） | epochs=%s batch=%s"
          % (_sn, len(_srcs), _sp.get("epochs"), _sp.get("batch_size")), flush=True)
    print("[config] 选模 select_by=%s | train_probe=%s | sweep_thr=%s | "
          "val_split=%s val_frac=%s"
          % (_sp.get("select_by"), _sp.get("train_probe"), _sp.get("sweep_thr"),
             _sp.get("val_split"), _sp.get("val_frac")), flush=True)
    return cfg


def run_dir(cfg: dict, args) -> str:
    root = C.resolve(C.get(cfg, "project.run_root"))
    tag = args.tag or ("smoke" if args.smoke else time.strftime("fed_%m%d_%H%M"))
    d = os.path.join(root, tag)
    U.ensure_dir(d)
    return d


# --------------------------------------------------------------------- 评估
def eval_domains(server: Server, domains: Dict[str, dict], cfg: dict, tag: str = "") -> Dict[str, dict]:
    bs = int(C.get(cfg, "eval.batch_size", 4))
    nw = int(C.get(cfg, "recipe.num_workers", 0))
    lt = bool(C.get(cfg, "eval.logit_threshold"))
    wim = bool(C.get(cfg, "eval.with_img_metrics", True))
    out = {}
    for name, d in domains.items():
        m = server.score(d["test"], batch_size=bs, num_workers=nw,
                         logit_threshold=lt, with_img_metrics=wim)
        out[name] = m
        # 字段顺序刻意是「IoU_fg 在前、mIoU2类 在后」，并且各自带口径标注：
        # 旧行以 `mIoU` 打头（= 前景/背景两类的均值），背景占九成时它主要由背景决定，
        # 全预测背景也有 0.45 —— 在 R3 的逐轮日志里被读成"定位有一半准"过。
        # 真正能当定位能力读的是 iou_fg；mIoU2类 只留作和原脚本口径对照。
        _gt = m.get("gt_frac")
        _pf = m.get("pred_frac")
        _cov = ("%.2fx" % (_pf / _gt)) if (_gt and _pf == _pf and _gt > 0) else "—"
        print("[eval%s] %-10s IoU_fg %.4f | mIoU2类 %.4f(含背景) | F1_fg %.4f | imgF1 %.4f "
              "| AUC %.4f | cov %-5s | acc %.4f(全背景 %.4f) | bce_bal %.4f | bce %.4f"
              % (tag, name, m.get("iou_fg", float("nan")), m["miou"],
                 m.get("f1_fg", float("nan")),
                 m.get("img_f1", float("nan")), m.get("img_auc", float("nan")), _cov,
                 m["acc"], m.get("acc_null", float("nan")),
                 m.get("bce_bal", float("nan")), m["bce"]),
              flush=True)
        if m.get("degenerate"):
            print("        └─ !! 预测退化：pred_frac=%.6f（几乎全 0 或全 1）。此处的 mIoU/F1/AUC "
                  "是恒等式的产物而非检测能力，只可参考 bce / img_auc_soft。"
                  % float(m.get("pred_frac", 0.0)), flush=True)
        elif m.get("mismatch"):
            print("        └─ !! 覆盖度失配：pred_frac %.4f vs gt_frac %.4f（%.1f×）。"
                  "acc/mIoU 会看着还行，但 IoU_fg 基本为 0，说明是校准偏了而不是检出能力。"
                  % (float(m.get("pred_frac", 0.0)), float(m.get("gt_frac", 0.0)),
                     float(m.get("cover_ratio", float("nan")))), flush=True)
    return out


def avg_over(dom: Dict[str, dict]) -> Dict[str, float]:
    keys = ("acc", "iou_fg", "miou", "f1", "img_f1", "img_auc", "img_auc_soft",
            "bce_bal", "bce")
    out = {}
    for k in keys:
        vals = [m[k] for m in dom.values() if k in m and m[k] == m[k]]
        out[k] = float(sum(vals) / len(vals)) if vals else float("nan")
    return out


def table_of(title: str, after: Dict[str, dict], zero: Optional[Dict[str, dict]] = None,
             upper: Optional[Dict[str, dict]] = None):
    """三张表并排：零样本 / 注入后 / 本地上限。

    ⚠️ 列顺序必须和表头一致：先零样本（如果有），再注入后，最后上界。
    """
    U.hr(title)
    groups = []
    if zero is not None:
        groups.append(("零样本", zero))
    groups.append(("注入后", after))
    if upper is not None:
        groups.append(("本地上限", upper))

    head = ["业务线"]
    for label, _ in groups:
        # 「IoU_fg」才是定位能力；「mIoU2类」是前景/背景两类均值，含背景，
        # 在稀疏掩膜上给不出"什么都没学到"的坏消息（全预测背景约 0.45）。
        # 两列并排放，读表的人不必再靠回忆去分辨哪一个才是成绩。
        head += ["%s IoU_fg" % label, "%s mIoU2类" % label, "%s imgF1" % label,
                 "%s AUC" % label]

    rows = []
    for name in after:
        r = [name]
        for _, src in groups:
            m = src.get(name, {})
            r += [U.f(m.get("iou_fg")), U.f(m.get("miou")),
                  U.f(m.get("img_f1")), U.f(m.get("img_auc"))]
        rows.append(r)
    for line in U.table(head, rows, rights=[False] + [True] * (len(head) - 1)):
        print(line)

    b = avg_over(after)
    txt = "平均：注入后 IoU_fg %.4f / mIoU2类 %.4f / imgF1 %.4f / AUC %.4f" % (
        b["iou_fg"], b["miou"], b["img_f1"], b["img_auc"])
    if zero is not None:
        a = avg_over(zero)
        txt += "；零样本 %.4f / %.4f / %.4f / %.4f" % (
            a["iou_fg"], a["miou"], a["img_f1"], a["img_auc"])
    if upper is not None:
        c = avg_over(upper)
        txt += "；本地上限 %.4f / %.4f / %.4f / %.4f" % (
            c["iou_fg"], c["miou"], c["img_f1"], c["img_auc"])
    print(txt, flush=True)


# --------------------------------------------------------------------- 预训练
def _explain_load_error(exc, model, path: str) -> str:
    """把 `load_state_dict` 那坨几百个键的报错压成 5 行能对号入座的结论。

    原始报错会把上百个 missing/unexpected 键整条打出来，终端一屏装不下，复制时
    只剩头尾 —— 于是"缺哪个键"这种唯一有用的信息反而丢了。这里只保留：
    各有多少个、前 3 个例子、以及"这个形状最常见是哪一种参数配错"。
    """
    txt = str(exc)
    miss = re.findall(r'"([^"]+)"', txt.split("Unexpected key(s)")[0])
    unexp = re.findall(r'"([^"]+)"', txt.split("Unexpected key(s)")[1]) \
        if "Unexpected key(s)" in txt else []
    size = [l.strip() for l in txt.splitlines() if "size mismatch" in l]
    hc = C.head_cfg()
    out = ["[pretrain] !! 权重与当前网络对不上：%s" % path,
           "  当前网络：head=%s dec_dim=%d refine=%s edge=%s head_mid=%d（%d 个键）"
           % (hc["kind"], hc["dec_dim"], hc["refine"], hc["edge"], hc["head_mid"],
              len(model.state_dict())),
           "  文件：缺 %d 键 / 多 %d 键 / 形状不符 %d 处" % (len(miss), len(unexp), len(size))]
    if miss:
        out.append("      缺：%s%s" % ("、".join(miss[:3]), " …" if len(miss) > 3 else ""))
    if unexp:
        out.append("      多：%s%s" % ("、".join(unexp[:3]), " …" if len(unexp) > 3 else ""))
    for s in size[:2]:
        out.append("      %s" % s[:160])

    hint = []
    if any(k.startswith("head_unet.head.0") or k.startswith("head_unet.head.2") for k in miss) \
            or any(k in ("head_unet.head.weight", "head_unet.head.bias") for k in unexp):
        hint.append("输出层宽度不匹配：文件是 head_mid=0 的单层 1×1，"
                    "要么去掉 --head-mid，要么换成 convnext_t_in1k_mid32.pth")
    if any(k.startswith("head_unet.edge_gate") for k in miss):
        hint.append("门控分支不匹配：文件是 edge=off 建的，"
                    "要么去掉 --head-edge，要么换成 convnext_t_in1k_edge.pth")
    if any(k.split(".")[0] in ("d_layer3", "fusion_block", "cls_conv", "decoder", "p_layer2")
           for k in unexp):
        hint.append("这是旧的 legacy 整模型（HamDecoder 头，70.96M），不是 ImageNet 初始化文件")
    if len(miss) > 100 and any(k.startswith(("decoder.", "p_layer2.")) for k in miss):
        hint.append("配置可能没读进来：head 退回了 legacy（看开头的 [config] 几行）")
    if size:
        hint.append("形状不符多半是 dec_dim / refine 与生成该文件时不一致（init 文件是 128 / x2 建的）")
    for h in hint:
        out.append("  提示：%s" % h)
    out.append("  可用 `python fed_tools/ckpt_compat.py %s` 单独对账" % path)
    return "\n".join(out)


def run_pretrain(cfg: dict, args, server: Server, img: int, out_dir: str) -> dict:
    U.hr("服务端预训练（可信数据，客户端不可见）")
    ds, info = Da.build_pretrain(cfg, img)
    epochs = int(C.get(cfg, "server_pretrain.epochs"))
    bs = int(C.get(cfg, "server_pretrain.batch_size"))
    strategy = list(C.get(cfg, "recipe.lr_strategy"))
    # 学习率阶梯：默认按原仓库语义（lr_decay_step 是常量 800//5=160，不随本次 epoch 数变化）。
    #
    # 这里曾被改成「5 档铺满本次训练」= epochs // 5，是错的：原 utils/config.py 里
    # `pscc_args.lr_decay_step = pscc_args.num_epochs // pscc_args.learning_step = 800//5 = 160`
    # 是**在 import 时算死的一个常数**，跟你实际跑多少 epoch 无关。所以原 train.py
    # 跑 40/60/175 个 epoch 时，前 160 个 epoch 的学习率**恒为 2e-4**；而按 epochs//5
    # 铺开时，60 epoch 跑到第 41 个 epoch 只剩 2.5e-5（低 8 倍）——同样 epoch 数下
    # 有效学习量少一个量级，表现出来就是"不收敛"。详见 `engine.resolve_decay_step`。
    decay_step, decay_how = E.resolve_decay_step(cfg, epochs)
    print("[pretrain] 学习率：%s" % decay_how)
    # 光有"口径"不够：`lr_strategy` 是 yaml 里的数，`decay_step` 是语义，两者相乘才是
    # 这次真正跑出来的东西。合成一行直接说"首档 lr / 本次会降到第几档 / 末轮是多少"，
    # 就不必再从 recipe 反推（u_probe_base60 那两个 run 的 lr 到 ep49 只剩 1.25e-6 这件事，
    # 当时是跑完才从 history 里看出来的）。
    _lrs = [E.ladder_lr(i, strategy, decay_step) for i in range(max(1, int(epochs)))]
    # 用 %.2e 而不是 %.1e：1.25e-5 会被 %.1e 四舍五入成 "1.3e-05"，读日志的人会以为
    # 配置写的是 1.3e-5，从而在复现时对不上。
    _hits = sorted({("%.2e" % v) for v in _lrs}, key=lambda s: -float(s))
    print("[pretrain] 阶梯：%s × 每档 %d epoch → 本次 %d 轮实际用到 %s（首轮 %.2e，末轮 %.2e）"
          % (["%.2e" % v for v in strategy], decay_step, int(epochs),
             "/".join(_hits), _lrs[0], _lrs[-1]))
    if float(_lrs[-1]) < 0.5 * float(strategy[0]):
        print("[pretrain] !! 末轮 lr 已低于首档的 50%：本次跑的是**退火后的半程**，"
              "与'同 epoch 数但 lr 全程不降'的 run 不可直接比。要比就把 lr_schedule 设 faithful。")

    # 初始权重：原 train.py 会**静默**加载 checkpoint/Convnext_checkpoint/Convnext.pth
    # （try/except，失败只打印一行 "weight-loading fails"），fed 默认不加载。
    # 这一条差异足以让人把"从零训"误当成"收敛慢"，所以要么显式加载，要么显式声明没加载。
    _init = getattr(args, "pretrain_init", None)
    _init_used = ""
    _init_sha = ""
    _off_dir = C.resolve(C.get(cfg, "project.official_ckpt_dir",
                               "checkpoint/Convnext_checkpoint"))
    _off = os.path.join(_off_dir, "%s.pth" % C.get(cfg, "project.official_ckpt_name", "Convnext"))
    if _init and str(_init).lower() not in ("none", "no", "-"):
        _p = C.resolve(_init)
        if not os.path.isfile(_p):
            raise SystemExit("[pretrain] --pretrain-init 指向的文件不存在：%s" % _p)
        # --pretrain-init 是**只读的输入**：本流程任何一步都不许写它。两道保护：
        # ① 先拒绝"初始化文件 = 本 run 的输出文件"这种配置（会在训练结束时被覆盖）；
        # ② 记下 sha1，跑完再核一次，把"我们写坏了"和"传错了文件"分成两件事。
        for _out in ("pretrain.pth", "pretrain_best.pth", "global.pth"):
            if os.path.abspath(_p) == os.path.abspath(os.path.join(out_dir, _out)):
                raise SystemExit("[pretrain] --pretrain-init 指向了本 run 的输出文件 %s；"
                                 "初始化权重必须放在别处，否则结束时会被覆盖" % _out)
        try:
            _st = origapi.load_checkpoint(server.model, _p)
        except RuntimeError as exc:
            raise SystemExit(_explain_load_error(exc, server.model, _p))
        print("[pretrain] 初始权重：%s（%d 个张量）" % (_p, len(_st)))
        _init_used = _p
        try:
            with open(_p, "rb") as _f:
                _init_sha = hashlib.sha1(_f.read()).hexdigest()
            print("[pretrain] 初始化文件 sha1=%s（只读输入，跑完会再核一次）" % _init_sha[:12])
        except OSError:
            _init_sha = ""
    elif os.path.isfile(_off):
        print("[pretrain] 注意：%s 存在 —— 它原 train.py 在验证集最好时存下的**训练产物**，"
              "不是预置权重。" % _off)
        print("           原脚本启动会加载它（= 从上次结果续训）；本次**未**加载，从随机初始化起步，"
              "与\"第一次跑 train.py\"同起点。要刻意续训才加 --pretrain-init。")
    _lr_pts = ", ".join("ep%d:%.1e" % (i, E.ladder_lr(i, strategy, decay_step))
                        for i in (0, 1, 12, 24, 41, 48, 59) if i < epochs)
    print("[pretrain] 阶梯示例：%s" % _lr_pts)

    hist = server.pretrain(ds, val_ds=info.get("val"), val_tampered=info.get("val_tampered"),
                           epochs=epochs, batch_size=bs,
                           sampler=info["sampler"], decay_step=decay_step,
                           lr_strategy=strategy,
                           loss_scope=str(C.get(cfg, "recipe.loss_scope", "batch")),
                           num_workers=int(C.get(cfg, "recipe.num_workers", 0)),
                           select_by=str(C.get(cfg, "server_pretrain.select_by", "bce_bal")),
                           save_path=os.path.join(out_dir, "pretrain_best.pth"),
                           save_every=int(C.get(cfg, "server_pretrain.save_every", 10)))
    ck = server.save(os.path.join(out_dir, "pretrain.pth"),
                     meta={"stage": "pretrain", "epochs": epochs, "sources": info["sources"]})
    print("[pretrain] 权重：%s" % ck)
    # 复核初始化文件没被动过：它是只读输入，任何一步写它都是 bug（或路径配错）。
    if _init_sha:
        try:
            with open(_init_used, "rb") as _f:
                _now = hashlib.sha1(_f.read()).hexdigest()
            print("[pretrain] 初始化文件%s（sha1 %s%s）"
                  % ("**未被改动**" if _now == _init_sha else "!! 被改动过",
                     _init_sha[:12], "" if _now == _init_sha else " → " + _now[:12]))
        except OSError as exc:
            print("[pretrain] !! 无法复核初始化文件：%s" % exc)
    n_val_t = len(info["val_tampered"]) if info.get("val_tampered") is not None else 0
    # ---------------------------------------------------------------- 配方落盘
    # 只记 .py 指纹是不够的：casia2_probe10 跑完后，光看 summary 无法确定
    # lambda_dice / lr_schedule / dice_mode / 用的是哪个 yaml，只能从指标反推
    # （有 tr_* → train_probe 生效；key=[iou_fg_t,…] → select_by 生效）。
    # 代码指纹锁住了，配方没锁住，"same recipe" 就只是个说法。
    _cfg_path, _cfg_sha = "", ""
    try:
        _cfg_path = C.resolve(getattr(args, "config", "") or "")
        import hashlib as _hl
        with open(_cfg_path, "rb") as _f:
            _cfg_sha = _hl.sha1(_f.read()).hexdigest()
    except Exception:
        pass
    recipe = {
        "config": _cfg_path,
        "config_sha1": _cfg_sha,
        "lr_strategy": list(strategy),
        "lr_schedule": str(C.get(cfg, "recipe.lr_schedule", "faithful")),
        "lr_decay_step": int(decay_step),
        "lr_note": decay_how,
        "batch_size": int(bs),
        "samples_per_epoch": int(C.get(cfg, "server_pretrain.samples_per_epoch", 0) or 0),
        "loss_scope": str(C.get(cfg, "recipe.loss_scope", "batch")),
        "use_ham": bool(C.get(cfg, "model.use_ham", True)),
        # 解码头选型（legacy = 旧头 43M；unet = ConvNeXt→U-Net 头 ~0.8M）
        "head": str(C.get(cfg, "model.head", "legacy") or "legacy").lower(),
        "dec_dim": int(C.get(cfg, "model.dec_dim", 128) or 128),
        "head_refine": str(C.get(cfg, "model.head_refine", "x2") or "x2").lower(),
        # /4 处的轻量门控分支（dec_dim→1 的 1×1 + sigmoid，混 p 与 f1，129 参数）
        "head_edge": bool(C.get(cfg, "model.head_edge", False)),
        # 门控起始值（只有 head_edge 打开才生效）；写进 recipe 是为了让两个 run 的
        # config_sha1 之外还有一处可读的差异记录 —— 否则事后翻 summary 只看到
        # head_edge: true，不知道是"从等权混合起步"还是"从 baseline 起步"。
        "head_edge_g0": float(C.get(cfg, "model.head_edge_g0", 0.5) or 0.5),
        # 输出层中间宽度（0 = 单层 1×1）。必须记：head_mid 一变，解码头参数量与
        # `head_unet.head.*` 的键都变，`--pretrain-init` 的初始化文件也得跟着重新生成。
        "head_mid": int(C.get(cfg, "model.head_mid", 0) or 0),
        # 输出网格比例（0.25 = 修复版 256→64；0.1875 = 写死 48 的历史口径；head=unet 时无效）
        "grid_ratio": float(C.get(cfg, "model.grid_ratio", 0.25) or 0.25),
        "lambda_dice": float(C.get(cfg, "recipe.lambda_dice", 0.0) or 0.0),
        "dice_mode": str(C.get(cfg, "recipe.dice_mode", "pooled")),
        "select_by": str(C.get(cfg, "server_pretrain.select_by", "bce_bal")),
        "train_probe": int(C.get(cfg, "server_pretrain.train_probe", 0) or 0),
        "include_authentic": bool(C.get(cfg, "server_pretrain.include_authentic", True)),
        "val_split": str(C.get(cfg, "server_pretrain.val_split", "stride")),
        "val_frac": float(C.get(cfg, "server_pretrain.val_frac", 0.05) or 0.05),
        "subset_frac": float(C.get(cfg, "server_pretrain.subset_frac", 1.0) or 1.0),
        "seed": int(C.get(cfg, "recipe.seed", 0) or 0),
    }
    return {"history": hist, "sources": info["sources"], "ckpt": ck,
            "val_tampered_only": bool(n_val_t), "n_val_tampered": int(n_val_t),
            "n_params": server.n_params(), "full_bytes": server.full_bytes(),
            "init_weights": _init_used, "epochs": epochs, "recipe": recipe}


# --------------------------------------------------------------------- 联邦
def merge_prev_rounds(prev_fed, start_rd: int) -> List[dict]:
    """`--resume` 时把 summary.json 里 start_rd 之前的轮次记录接回来。

    为什么单独抽成函数：`summary["federated"] = run_federated(...)` 是整体覆盖，
    续跑那次只产出 start_rd..rounds。2026-11-30 的正式实验因此丢了第 1~4 轮的
    准入记录（`summary.json` 里只剩 5~8 轮），参与矩阵只能画出一半 —— 而这类
    "记录缺失"在日志上看不出任何异常，只能靠 `len(rounds)` 对不对来发现。
    """
    out = []
    for r in (prev_fed or {}).get("rounds") or []:
        try:
            rd = int(r.get("round", 0))
        except (TypeError, ValueError):
            continue
        if rd < int(start_rd):
            out.append(r)
    out.sort(key=lambda x: int(x.get("round", 0)))
    return out


def run_federated_fedavg(cfg: dict, args, server: Server, domains: Dict[str, dict],
                         out_dir: str) -> dict:
    """标准 FedAvg 对照：客户端上传**整模型**，服务端按样本数加权平均（无准入）。

    为什么必须有这一条：`delta` 协议（ΔW 稀疏通道 + 准入注入）是本文方法，
    没有 FedAvg 就没有"改了什么"的对照。本函数不看 `delta.*` / τ，只沿用
    `federated.*` 与训练超参（local_epochs / lr_strategy / batch / lambda_dice），
    因此与 A 臂的差别只剩"本地更新怎么合"。

    上传量按整模型计（每轮 `full_bytes × 客户端数`），与 delta 的 `payload_mb`
    记在同一口径下，`save_ratio` 因此为 1.0（真实对照，不是折算）。
    """
    rounds = int(C.get(cfg, "federated.rounds"))
    local_epochs = int(C.get(cfg, "federated.local_epochs"))
    every = max(1, int(C.get(cfg, "federated.upload_every", 1)))
    if every != 1:
        raise SystemExit("[fedavg] 标准 FedAvg 只支持 upload_every=1（收到 %d）" % every)
    bs = int(C.get(cfg, "federated.batch_size"))
    nw = int(C.get(cfg, "recipe.num_workers", 0))
    strategy = list(C.get(cfg, "recipe.lr_strategy"))
    wmode = str(C.get(cfg, "federated.fedavg_weight", "data") or "data").lower()
    if wmode not in ("data", "uniform"):
        print("[fedavg] !! fedavg_weight=%r 不认识，按 data 处理" % wmode, flush=True)
        wmode = "data"
    seed = int(args.seed if getattr(args, "seed", None) is not None
               else C.get(cfg, "federated.seed", 42))
    decay_step, decay_how = E.resolve_decay_step(cfg, max(1, rounds) * local_epochs)
    _ldice = float(C.get(cfg, "recipe.lambda_dice", 0.0) or 0.0)
    _dmode = str(C.get(cfg, "recipe.dice_mode", "pooled"))

    U.hr("联邦训练（标准 FedAvg 对照：整模型上传 + 加权平均，无准入、无 Δ 注入）")
    print("[fedavg] 学习率：%s" % decay_how)
    print("[fedavg] %d 轮 × %d epoch × %d 客户端｜整模型 %.2f MB/份｜权重=%s｜本地损失：bce_bal%s"
          % (rounds, local_epochs, len(domains), server.full_bytes() / 1048576.0, wmode,
             (" + %.2f×dice(%s)" % (_ldice, _dmode)) if _ldice else ""), flush=True)
    U.set_seed(seed)

    full_bytes = server.full_bytes()
    total_elems = int(sum(v.numel() for v in server.state.values()))
    log: Dict[str, object] = {
        "rounds": [], "cmap": "fedavg: full model (all tensors)",
        "surface_elems": total_elems, "full_bytes": full_bytes,
        "config": {"protocol": "fedavg", "rounds": rounds, "local_epochs": local_epochs,
                   "upload_every": every, "weight": wmode, "batch_size": bs,
                   "lambda_dice": _ldice, "dice_mode": _dmode,
                   "metric": "fedavg", "agg": "fedavg",
                   "decay_step": decay_step, "seed": seed}}
    prog_path = os.path.join(out_dir, "fed_progress.json")
    start_rd, g_epoch, n_total_bytes = 1, 0, 0
    if getattr(args, "resume", False):
        prog = U.load_json(prog_path, {}) or {}
        start_rd = int(prog.get("round", 0)) + 1
        g_epoch = int(prog.get("g_epoch", 0))
        n_total_bytes = int(prog.get("upload_bytes_total", 0))
        if start_rd > rounds:
            prev = (U.load_json(os.path.join(out_dir, "summary.json"), {}) or {}).get("federated")
            print("[fedavg] fed_progress.json 显示 %d 轮已全部跑完，不重复训练。" % rounds,
                  flush=True)
            return prev or {"rounds": [], "comm": {}}
        log["rounds"] = merge_prev_rounds(
            (U.load_json(os.path.join(out_dir, "summary.json"), {}) or {}).get("federated"),
            start_rd)

    for rd in range(start_rd, rounds + 1):
        t_rd = time.time()
        U.hr("第 %d/%d 轮（FedAvg）" % (rd, rounds), ch="-")
        baseline = {k: v.clone() for k, v in server.state.items()}
        states: List[Dict[str, torch.Tensor]] = []
        names: List[str] = []
        sizes: List[int] = []
        for name, d in domains.items():
            E.local_train(server.model, d["train"], baseline_state=baseline,
                          epochs=local_epochs, lr_strategy=strategy, decay_step=decay_step,
                          batch_size=bs, num_workers=nw, device=str(server.device),
                          loss_scope=str(C.get(cfg, "recipe.loss_scope", "batch")),
                          lambda_dice=_ldice, dice_mode=_dmode,
                          epoch_offset=g_epoch, verbose=not getattr(args, "quiet_local", False),
                          tag=name, log_every=1)
            states.append(E.state_from_model(server.model))
            names.append(name)
            sizes.append(int(len(d["train"])))
            server.load_state(baseline)     # 下一个客户端从同一基线出发
        wts = [1.0] * len(states) if wmode == "uniform" else [float(s) for s in sizes]
        tot_w = float(sum(wts)) or 1.0
        server.commit_fedavg(states, wts)
        round_bytes = full_bytes * len(states)
        n_total_bytes += round_bytes
        g_epoch += local_epochs
        print("[fedavg] 第 %d 轮聚合 %d 份整模型：%s｜上行 %.2f MB｜%.1f 秒"
              % (rd, len(states),
                 "、".join("%s %.1f%%" % (n, 100.0 * w / tot_w)
                          for n, w in zip(names, wts)),
                 round_bytes / 1048576.0, time.time() - t_rd), flush=True)
        log["rounds"].append({
            "round": rd, "sync": True, "g_epoch": g_epoch,
            "n_accepted": len(states), "n_clients": len(states),
            "payload_mb": round_bytes / 1048576.0,
            "weights": {n: round(w / tot_w, 5) for n, w in zip(names, wts)},
            "sec": round(time.time() - t_rd, 1),
            "records": [{"client": n, "ok": True, "gain": float("nan"), "accepted": True,
                         "n_bytes": full_bytes, "reason": "FedAvg：整模型上传后加权平均",
                         "weight": round(w / tot_w, 5)}
                        for n, w in zip(names, wts)]})
        try:
            server.save(os.path.join(out_dir, "global.pth"),
                        {"stage": "fedavg", "tag": getattr(args, "tag", ""), "round": rd,
                         "rounds": rounds, "g_epoch": g_epoch})
            U.dump_json(prog_path, {"round": rd, "rounds": rounds, "g_epoch": g_epoch,
                                    "n_accepted": len(states),
                                    "upload_bytes_total": n_total_bytes,
                                    "fedavg_bytes_total": n_total_bytes})
        except OSError as e:
            print("[fedavg] !! 第 %d 轮存档失败（%s），继续训练" % (rd, e), flush=True)

    log["comm"] = {"upload_bytes_total": n_total_bytes,
                   "fedavg_bytes_total": n_total_bytes, "save_ratio": 1.0,
                   "uplink": "FedAvg: full model (%d B/份)" % full_bytes}
    log["clients"] = {}
    print("[fedavg] 全流程上行 %.2f MB（整模型口径；对照 delta 协议的 payload_mb）"
          % (n_total_bytes / 1048576.0), flush=True)
    return log


def run_federated(cfg: dict, args, server: Server, domains: Dict[str, dict], out_dir: str) -> dict:
    protocol = str(C.get(cfg, "federated.protocol", "delta") or "delta").lower()
    if protocol == "fedavg":
        return run_federated_fedavg(cfg, args, server, domains, out_dir)
    if protocol not in ("delta", ""):
        print("[fed] !! federated.protocol=%r 不认识，按 delta 处理" % protocol, flush=True)
    U.hr("联邦训练（ΔW 稀疏通道上行 + 服务端注入 + 双阈值准入）")
    rounds = int(C.get(cfg, "federated.rounds"))
    local_epochs = int(C.get(cfg, "federated.local_epochs"))
    every = max(1, int(C.get(cfg, "federated.upload_every", 1)))
    bs = int(C.get(cfg, "federated.batch_size"))
    nw = int(C.get(cfg, "recipe.num_workers", 0))
    strategy = list(C.get(cfg, "recipe.lr_strategy"))
    rho = float(C.get(cfg, "delta.rho"))
    alpha = float(C.get(cfg, "delta.alpha"))
    tau = float(C.get(cfg, "delta.admit_tau", 0.0))
    # 方案 A（online）：每轮用当前全局模型把 τ 重标一遍；方案 B（fixed）：用 yaml 里的常数。
    tau_mode = str(C.get(cfg, "delta.admit_tau_mode", "fixed")).lower()
    tau_mult = float(C.get(cfg, "delta.admit_tau_mult", 1.25))
    tau_draws = int(C.get(cfg, "delta.admit_tau_draws", 8))
    # 重标的开销 = draws × admit 全扫一遍 / 当轮训练量。按本数据集实测：
    # 训练 2123 图/轮、admit 455 图，draws=8 → 3640 图 = 1.71× 当轮训练量。
    # 每轮都重标会让总时长变 2.7 倍，所以按"τ 是慢变量"摊到每 N 轮一次。
    tau_every = max(1, int(C.get(cfg, "delta.admit_tau_every", 1)))
    tau_floor = float(C.get(cfg, "delta.admit_tau_floor", 0.0))
    if tau_mode not in ("fixed", "online"):
        print("[准入] !! admit_tau_mode=%r 不认识，按 fixed 处理" % tau_mode)
        tau_mode = "fixed"
    rho_rel = float(C.get(cfg, "delta.admit_rho", 0.0))
    metric = str(C.get(cfg, "delta.admit_metric", "bce_bal"))
    lt = bool(C.get(cfg, "eval.logit_threshold"))
    # 末轮把 5 个客户端的本地权重各存一份（284 MB × 5 ≈ 1.4 GB，只写一次）。
    # 这是"本地模型 vs 服务端模型"对比图唯一的权重来源：本地模型在内存里活不过本轮
    # （轮末 load_state(baseline) 就覆盖了），不落盘事后无法复现。
    save_clients = bool(C.get(cfg, "federated.save_clients", False))
    save_clients_every = max(0, int(C.get(cfg, "federated.save_clients_every", 0)))
    saved_clients: Dict[str, str] = {}
    seed = int(args.seed if args.seed is not None else C.get(cfg, "federated.seed", 42))
    # 与预训练同一套口径（默认 faithful = 原仓库常数 160，短跑全程 2e-4）
    decay_step, decay_how = E.resolve_decay_step(
        cfg, max(1, int(rounds / every)) * int(local_epochs))
    print("[联邦] 学习率：%s" % decay_how)
    U.set_seed(seed)

    cmap = D.build_channel_map(
        server.model, stages=C.get(cfg, "delta.stages"),
        include_downsample=bool(C.get(cfg, "delta.include_downsample")),
        include_prompt=bool(C.get(cfg, "delta.include_prompt")))
    full_bytes = server.full_bytes()
    dtype_bytes = 2 if str(C.get(cfg, "delta.dtype")).lower() in ("fp16", "bf16") else 4
    est_mb = cmap.surface_elems * rho * dtype_bytes / 1048576.0
    print("[delta] 上行面：%s" % cmap.describe())
    print("[delta] 上行面 %.2f MB(fp32)；ρ=%.2f、%s → 单客户端约 %.2f MB（整模型 %.2f MB 的 %.1f%%）"
          % (cmap.surface_elems * 4 / 1048576.0, rho, str(C.get(cfg, "delta.dtype")),
             est_mb, full_bytes / 1048576.0, 100.0 * est_mb / (full_bytes / 1048576.0)))
    # 融合与本地损失的两个开关：都必须**在日志里显式出现**，否则事后分不清一行
    # 跑的是不是旧口径（sum 与 mean 的差别是 k 倍步长，肉眼看不出）。
    _agg = str(C.get(cfg, "delta.agg", "sum") or "sum").lower()
    _clip = float(C.get(cfg, "delta.commit_clip", 0.0) or 0.0)
    if _agg not in ("sum", "mean"):
        print("[fed] !! delta.agg=%r 不认识，按 sum 处理" % _agg)
        _agg = "sum"
    _ldice = float(C.get(cfg, "recipe.lambda_dice", 0.0) or 0.0)
    _dmode = str(C.get(cfg, "recipe.dice_mode", "pooled"))
    # 准入开关（off = 全收对照）：必须进了日志，否则事后分不清某行有没有筛选。
    _gate_on = str(C.get(cfg, "delta.admit_gate", "on") or "on").lower() not in (
        "off", "0", "false", "no")
    print("[fed] 融合：agg=%s%s｜本地损失：bce_bal%s｜准入=%s"
          % (_agg, ("，commit_clip=%.3f" % _clip) if _clip > 0 else "",
             (" + %.2f×dice(%s)" % (_ldice, _dmode)) if _ldice else "",
             "on（双阈值）" if _gate_on else "off（全收对照，不做筛选）"), flush=True)

    if rounds % every != 0:
        print("[federated] !! rounds=%d 不是 upload_every=%d 的整数倍，最后一轮本地训练不会上行"
              % (rounds, every))

    log = {"rounds": [], "cmap": cmap.describe(), "surface_elems": cmap.surface_elems,
           "full_bytes": full_bytes,
           "config": {"rounds": rounds, "local_epochs": local_epochs, "upload_every": every,
                      "rho": rho, "alpha": alpha, "tau": tau, "rho_rel": rho_rel,
                      "agg": _agg, "commit_clip": _clip, "admit_gate": ("on" if _gate_on else "off"),
                   "lambda_dice": _ldice, "dice_mode": _dmode,
                   "protocol": "delta",
                   "tau_mode": tau_mode, "tau_mult": tau_mult, "tau_draws": tau_draws,
                      "tau_every": tau_every, "tau_floor": tau_floor,
                      "metric": metric, "decay_step": decay_step}}
    admitter = DeltaAdmitter(server.model, score_fn=None, alpha=alpha, tau_abs=tau,
                             rho_rel=rho_rel, strict=bool(C.get(cfg, "delta.strict", True)),
                             cmap=cmap, verbose=True, gate=_gate_on)
    print("[准入] 门槛模式：%s"
          % ("online（用当前全局模型重标：τ = %.2f × max|噪声 gain|，每份载荷 %d 份对照，"
             "每 %d 轮一次，首轮兜底 τ=%.6f）"
             % (tau_mult, tau_draws, tau_every, tau) if tau_mode == "online"
             else "fixed（τ=%.6f 固定，不随模型状态变化）" % tau), flush=True)
    # 长跑前把工况摊开：方案 A 的代价是"每轮多一轮本地训练量"，跑 60 轮就是 60 倍，
    # 这里先把总数打出来，免得跑了三天才发现轮次和 epoch 搞反了。
    n_cli = len(domains)
    print("[plan] 本地训练：%d 轮 × %d epoch × %d 客户端 = %d 个客户端-epoch；"
          "单客户端累计 %d epoch｜上界参照：每域 %d epoch"
          % (rounds, local_epochs, n_cli, rounds * local_epochs * n_cli,
             rounds * local_epochs, rounds * local_epochs), flush=True)
    if tau_mode == "online" and rho_rel > 0:
        print("[准入] !! online 重标与 admit_rho>0 同时开：门槛 = max(本轮 τ, ρ×历史最佳增益)，"
              "后者会让强者挤掉弱者，通常只留一个。", flush=True)

    def _score_fn_for(dd):
        """某个 admit 分片上的打分函数。真载荷与在线重标的对照载荷**必须共用**这一个，
        否则量出来的 gain 不可比（换了批大小/阈值就等于换了把尺子）。"""
        return lambda: server.score_value(dd["admit"], metric, batch_size=bs, num_workers=nw,
                                          logit_threshold=lt, with_img_metrics=False)

    # 每客户端一份"本地状态"，跨轮累积；同步轮才重建并上行
    carry: Dict[str, Dict[str, torch.Tensor]] = {}
    g_epoch = 0
    n_total_bytes = 0
    n_fedavg_bytes = 0

    # 逐轮落盘：8 轮跑几小时的活儿，只在最后 save 一次的话，中途被 OOM/断连杀掉
    # 就全丢了（这一轮就实际发生过，进程显示"已杀死"，一个 ckpt 都没留下）。
    # 每个同步轮末写 global.pth + fed_progress.json，`--resume` 从下一轮接着跑。
    prog_path = os.path.join(out_dir, "fed_progress.json")
    start_rd = 1
    if getattr(args, "resume", False):
        prog = U.load_json(prog_path, {}) or {}
        start_rd = int(prog.get("round", 0)) + 1
        g_epoch = int(prog.get("g_epoch", 0))
        n_total_bytes = int(prog.get("upload_bytes_total", 0))
        n_fedavg_bytes = int(prog.get("fedavg_bytes_total", 0))
        if start_rd > 1:
            print("[fed] --resume：从第 %d 轮接着跑（已完成 %d 轮，g_epoch=%d）"
                  % (start_rd, start_rd - 1, g_epoch), flush=True)
        if start_rd > rounds:
            prev = (U.load_json(os.path.join(out_dir, "summary.json"), {}) or {}).get("federated")
            print("[fed] fed_progress.json 显示 %d 轮已全部跑完，本次不重复训练。"
                  "要重跑请换 --tag，或删掉 %s" % (rounds, prog_path), flush=True)
            return prev or {"rounds": [], "comm": {}}
        # ⚠️ 续跑必须把已完成轮次的记录**接回来**。`summary["federated"] = run_federated(...)`
        # 是整体覆盖，而这次只装 start_rd..rounds；不接的话前几轮的准入记录会被
        # 静默抹掉（2026-11-30 这次就丢了 1~4 轮，参与矩阵只剩一半，无法事后补）。
        log["rounds"] = merge_prev_rounds(
            (U.load_json(os.path.join(out_dir, "summary.json"), {}) or {}).get("federated"),
            start_rd)
        if log["rounds"]:
            print("[fed] 已接回前 %d 轮记录（第 %s 轮）：%s"
                  % (len(log["rounds"]),
                     "、".join(str(r.get("round")) for r in log["rounds"]),
                     "参与人数 " + "、".join(str(r.get("n_accepted")) for r in log["rounds"])),
                  flush=True)

    # 方案 A 的"上一次 τ"：续跑时从接回来的最后一轮继承，别退回标定基准
    # （否则 `--resume` 之后的第一轮会突然用一个已经过时的门槛判一次）。
    last_tau = tau
    if tau_mode == "online" and log.get("rounds"):
        last_tau = float(log["rounds"][-1].get("tau_round") or tau)

    for rd in range(start_rd, rounds + 1):
        sync = (rd % every == 0)
        t_rd = time.time()
        U.hr("第 %d/%d 轮%s" % (rd, rounds, "" if sync else "（不上行，本地继续积累）"), ch="-")
        baseline = {k: v.clone() for k, v in server.state.items()}

        # ⚠️ 基线分必须**逐客户端各算一份**：gain = 注入后(本域 admit) − 基线(本域 admit)。
        # 若只算第一个域再复用，gain 就变成"两个域 admit 难度之差"，
        # 谁的数据容易谁永远过门——这是最隐蔽的失效方式，日志还很好看。
        base_scores: Dict[str, float] = {}
        if sync:
            for nm, dd in domains.items():
                base_scores[nm] = server.score_value(dd["admit"], metric, batch_size=bs,
                                                     num_workers=nw, logit_threshold=lt,
                                                     with_img_metrics=False)
            # 展示层还原成损失（bce 越低越好），别把 `-bce` 直接抛给读日志的人。
            _sgn = -1.0 if is_loss_metric(metric) else 1.0
            _tag = "基线%s（越低越好）" % metric if is_loss_metric(metric) else "基线分（越高越好）"
            print("[准入] 各业务线%s：%s"
                  % (_tag, "，".join("%s %.6f" % (k, _sgn * v) for k, v in base_scores.items())),
                  flush=True)

        records: List[dict] = []
        payloads: List[dict] = []
        round_bytes = 0

        for name, d in domains.items():
            score_base = base_scores.get(name, float("nan"))
            start = carry.get(name, baseline)
            E.local_train(server.model, d["train"], baseline_state=start,
                          epochs=local_epochs, lr_strategy=strategy, decay_step=decay_step,
                          batch_size=bs, num_workers=nw, device=str(server.device),
                          loss_scope=str(C.get(cfg, "recipe.loss_scope", "batch")),
                          lambda_dice=_ldice, dice_mode=_dmode,
                          epoch_offset=g_epoch, verbose=not args.quiet_local,
                          tag=name, log_every=1)
            # `carry` 只在 upload_every > 1 时才有意义（攒着等下一次同步）。
            # upload_every == 1 时每轮都同步、轮末就把 carry 整个重置成新全局，
            # 所以这里存的 5 份完整权重**一次都不会被读到**——却要付
            # 5 × 270 MB 的主机内存拷贝，且轮末重建时旧的那份还活着，
            # 峰值是 2 倍（≈2.7 GB）。这一步是"每客户端一次全模型拷 CPU"，
            # 在 8~16 GB 的机器上足以把进程顶到 OOM 被 SIGKILL。
            if not sync:
                carry[name] = E.state_from_model(server.model)   # 本地攒着，不同步轮不上行
                continue

            # 本地模型落盘（只在末轮 / 每隔 save_clients_every 轮）。
            # 必须放在 build_payload 之前：此时 model 里就是"该客户端本地上传前"的权重，
            # 也正是 viz_heatmap 要画的"本地模型"。save 只读不改模型，不影响后面的 ΔW。
            if save_clients and (rd == rounds
                                 or (save_clients_every > 0 and rd % save_clients_every == 0)):
                try:
                    server.refresh_state()           # model 被 local_train 就地改过，state 已过期
                    cp = os.path.join(out_dir, "client_%s_r%03d.pth" % (name, rd))
                    origapi.save_checkpoint(server.state, cp, dp_path=None)  # 客户端不需要 DP 副本
                    U.dump_json(cp.replace(".pth", "_meta.json"),
                                {"stage": "local", "tag": args.tag, "round": rd,
                                 "rounds": rounds, "client": name,
                                 "local_epochs": local_epochs, "g_epoch": g_epoch})
                    saved_clients[name] = cp
                    print("[save] 本地模型 %-9s → %s（第 %d 轮，%d epoch）"
                          % (name, os.path.basename(cp), rd, local_epochs), flush=True)
                except OSError as e:
                    print("[save] !! 本地模型 %s 落盘失败（%s），跳过" % (name, e), flush=True)

            payload = D.build_payload(server.model, baseline, cmap, rho=rho,
                                      dtype=str(C.get(cfg, "delta.dtype")),
                                      signal=str(C.get(cfg, "delta.signal")), seed=seed + rd)
            server.load_state(baseline)            # 下一个客户端也从同一份基线出发

            admitter.score_fn = _score_fn_for(d)
            rec = admitter.evaluate(name, payload, score_base)
            records.append(rec)
            payloads.append(payload)
            round_bytes += int(payload["meta"]["n_bytes"])

        if not sync:
            g_epoch += local_epochs
            log["rounds"].append({"round": rd, "sync": False, "g_epoch": g_epoch})
            continue

        # ---------------------------------------------------------- 方案 A：本轮重标 τ
        # 必须在**所有真载荷都量完、且模型已回到本轮基线**之后做：对照载荷要和真载荷
        # 站在同一个模型状态、同一批 admit 图上，差值才只是"有没有方向"。
        tau_round = tau
        recal = {}
        _recal_now = (tau_mode == "online"
                      and (rd == start_rd or (tau_every > 1 and rd % tau_every == 0)
                           or tau_every <= 1))
        if _recal_now:
            server.load_state(baseline)          # 循环里最后一个客户端也 load 过，这里再显式钉一次
            recal = online_tau(
                admitter, [(nm, domains[nm], pl) for nm, pl in zip(domains.keys(), payloads)],
                base_scores, _score_fn_for, draws=tau_draws, mult=tau_mult,
                seed=seed + 7919 * rd, floor=tau_floor, fallback=tau, verbose=True)
            tau_round = float(recal["tau"])
            admitter.tau_abs = tau_round
            last_tau = tau_round
            if recal.get("noise_max") == recal.get("noise_max"):
                print("[准入] 本轮门槛 %.6f（标定基准 %.6f 的 %.2f×）"
                      % (tau_round, tau, tau_round / tau if tau else float("nan")), flush=True)
                if tau and not (0.2 <= tau_round / tau <= 5.0):
                    print("[准入] !! 本轮 τ 偏离标定基准 %.2f×，说明模型状态已与标定期显著不同。"
                          "这是方案 A 要处理的正常现象，但如果连续多轮都在同一侧，"
                          "说明模型在崩或数据分布变了，去查 admit 分片的 base bce。"
                          % (tau_round / tau), flush=True)
        elif tau_mode == "online":
            tau_round = float(last_tau)
            admitter.tau_abs = tau_round
            print("[准入] 本轮沿用 τ=%.6f（每 %d 轮重标一次，下一次在第 %d 轮）"
                  % (tau_round, tau_every,
                     (rd // tau_every + 1) * tau_every if tau_every > 1 else rd + 1), flush=True)

        admitter.decide(records)
        for line in admit_table(records, metric=metric):
            print(line)
        rejected = [r["client"] for r in records if not r["accepted"]]
        # 方案 B（固定 τ）下唯一要如实记录的事：**这一轮到底谁参与了**。
        # 参与方名单会随轮次收缩，只看"收 2/5"看不出收缩的方向和速度，
        # 所以单独打一行带倍率的名单，事后 grep 就能画曲线。
        def _ratio(r):
            th = r.get("thresh") or tau
            g = r.get("gain")
            return (g / th) if (th and g == g) else float("nan")

        _acc = [r for r in records if r["accepted"]]
        print("[准入] 参与本轮 %d/%d：%s%s"
              % (len(_acc), len(records),
                 "、".join("%s %.2f×" % (r["client"], _ratio(r)) for r in _acc) or "（无）",
                 ("｜未参与：" + "、".join("%s %.2f×" % (r["client"], _ratio(r))
                                       for r in records if not r["accepted"])) if rejected else ""),
              flush=True)
        if rejected:
            print("[准入] 被拒：%s。准入判的是「这份载荷有没有让全局变好」，"
                  "不保证对每个业务线都无害。若某条业务线注入后自己的指标反而降，那是负迁移，"
                  "调小 alpha 或给它单独留一份本地模型。" % "、".join(rejected), flush=True)

        acc_pl = [pl for r, pl in zip(records, payloads) if r["accepted"]]
        n_fedavg_bytes += full_bytes * len(records)
        n_total_bytes += round_bytes

        if acc_pl:
            info = server.commit(baseline, acc_pl, alpha)
            if _agg == "mean":
                print("[fed] 注入：%d 份载荷 / %d 个通道值（唯一通道 %d，其中被 ≥2 份同时改的 %d）"
                      "→ 按通道计数平均后 × α=%.3f"
                      % (info["n_applied"], info["n_vals"], info["n_vals_union"],
                         info["n_touched_ge2"], alpha), flush=True)
            else:
                print("[fed] 注入：%d 份载荷 / %d 个通道值 → 新全局权重（agg=sum，步长 = α·k）"
                      % (info["n_applied"], info["n_vals"]), flush=True)
            if info.get("n_clipped"):
                print("[fed] commit_clip=%.3f 生效：%d 个张量被等比缩小（本轮最大 ‖Δ‖/‖W‖=%.3f）"
                      % (_clip, info["n_clipped"], info.get("max_rel", float("nan"))), flush=True)
            if info.get("n_zero_skip"):
                print("[fed] commit_clip：%d 个零基线张量（全 0 的 bias）无相对尺度，跳过裁剪"
                      % info["n_zero_skip"], flush=True)
        else:
            server.load_state(baseline)
            info = {"n_vals": 0, "n_vals_union": 0, "n_touched_ge2": 0, "n_clipped": 0}
            print("[fed] 本轮没有载荷通过准入，全局权重保持不变")

        print("[delta] 本轮上行 %.2f MB；FedAvg 整模型口径 %.2f MB（省 %.1f×）"
              % (round_bytes / 1048576.0, full_bytes * len(records) / 1048576.0,
                 (full_bytes * len(records)) / max(1, round_bytes)))

        # 同步后所有客户端从新全局权重重新出发（本地状态不跨同步轮继承）。
        # upload_every == 1 时下一轮本来就是同步轮、`carry` 一定读不到，
        # 这 5 份 clone 纯属白占显存（5 × 270 MB）。
        if every > 1:
            carry = {n: {k: v.clone() for k, v in server.state.items()} for n in domains}
        else:
            carry = {}
        g_epoch += local_epochs
        n_acc = sum(1 for r in records if r["accepted"])
        log["rounds"].append({
            "round": rd, "sync": True, "g_epoch": g_epoch,
            "score_base": base_scores,          # 逐客户端基线分（同一域内可比）
            "n_accepted": n_acc, "n_clients": len(records),
            "payload_mb": round_bytes / 1048576.0,
            "agg": _agg, "n_vals_union": int(info.get("n_vals_union", 0)),
            "n_touched_ge2": int(info.get("n_touched_ge2", 0)),
            "n_clipped": int(info.get("n_clipped", 0)),
            "n_zero_skip": int(info.get("n_zero_skip", 0)),
            # 方案 A 的现场证据：本轮用的门槛、噪声底、以及与标定基准的比值
            "tau_round": float(tau_round),
            "tau_noise_max": float(recal.get("noise_max", float("nan"))),
            "tau_ratio": (tau_round / tau) if tau else float("nan"),
            "tau_per_dom": recal.get("per_dom") or {},
            "sec": round(time.time() - t_rd, 1),
            "records": [{k: v for k, v in r.items() if k != "payload"} for r in records],
        })

        # 逐轮存档：权重 + 进度。被信号杀掉后 `--resume` 能从下一轮接着跑，
        # 不用把已经跑完的几轮重做一遍（重做还会因为 seed+rd 变化给出不同的数字）。
        try:
            server.save(os.path.join(out_dir, "global.pth"),
                        {"stage": "fed", "tag": args.tag, "round": rd, "rounds": rounds,
                         "g_epoch": g_epoch, "n_accepted": n_acc})
            U.dump_json(prog_path, {"round": rd, "rounds": rounds, "g_epoch": g_epoch,
                                    "n_accepted": n_acc,
                                    "upload_bytes_total": n_total_bytes,
                                    "fedavg_bytes_total": n_fedavg_bytes})
        except OSError as e:
            print("[fed] !! 第 %d 轮存档失败（%s），继续训练" % (rd, e), flush=True)

        # 逐轮报内存：这台机器已经三次被内核 OOM killer 杀掉（dmesg 里 anon-rss
        # 4.9~6.6 GB）。RSS 若每轮都在涨就是泄漏，持平就说明只是峰值问题；
        # 逼近物理内存时提前告警，至少能在被杀之前把这一轮的 ckpt 落好。
        ms = U.mem_status()
        if ms:
            rss_gb, total_gb = ms
            frac = (rss_gb / total_gb) if total_gb else 0.0
            log["rounds"][-1]["rss_gb"] = round(rss_gb, 2)
            print("[mem] 进程 RSS %.2f GB / 物理内存 %.1f GB（%.0f%%）"
                  % (rss_gb, total_gb, 100 * frac), flush=True)
            if frac >= 0.8:
                print("[mem] !! 已用掉八成物理内存，下一轮很可能被 OOM 杀掉。"
                      "先把 federated.batch_size 降到 4、或加 swap 再继续。", flush=True)

        # 逐轮报时：60 轮的长跑必须能当场判断"今晚能不能跑完"。
        # 用已完成轮次（含 --resume 接回来的）的均值外推，不拿单轮最快值糊弄。
        _secs = [r["sec"] for r in log["rounds"] if r.get("sec")]
        if _secs:
            _avg = sum(_secs) / float(len(_secs))
            _eta = _avg * max(0, rounds - rd)
            print("[time] 本轮 %.1f 分钟｜前 %d 轮均值 %.1f 分钟｜累计 %.1f 小时｜"
                  "按此速度还要 %.1f 小时（约 %s 结束）"
                  % (log["rounds"][-1]["sec"] / 60.0, len(_secs), _avg / 60.0,
                     sum(_secs) / 3600.0, _eta / 3600.0,
                     time.strftime("%m-%d %H:%M", time.localtime(time.time() + _eta))), flush=True)

    log["comm"] = {"upload_bytes_total": n_total_bytes,
                   "fedavg_bytes_total": n_fedavg_bytes,
                   "save_ratio": (n_fedavg_bytes / max(1, n_total_bytes)),
                   "uplink": "ΔW sparse channels (%s)" % cmap.label}
    # 落盘位置写进 summary：可视化工具按 tag 找 client_*.pth，文件名解析失败时还有这条兜底。
    log["clients"] = {k: os.path.basename(v) for k, v in saved_clients.items()}
    print("[delta] 全流程上行 %.2f MB vs FedAvg %.2f MB（%.1f×）"
          % (n_total_bytes / 1048576.0, n_fedavg_bytes / 1048576.0,
             n_fedavg_bytes / max(1, n_total_bytes)))
    return log


# --------------------------------------------------------------------- 上界参照
def run_local_upper_bound(cfg: dict, args, server: Server, domains: Dict[str, dict],
                          base_state: Dict[str, torch.Tensor],
                          save_dir: str = "", out_json: str = "") -> Dict[str, dict]:
    """只用本地数据从预训练权重继续训（同等本地步数），作为"上限"参照。

    这张表回答一个关键问题：如果某条业务线的 mIoU 低，是**联邦没帮上忙**，
    还是**这条业务线自己也就这样**。两个数挨着看才有意义。

    save_dir 非空时把每个域的本地独训模型存为 `<save_dir>/local_<域>.pth`
    （server.save 口径，xdom_table 可直接 --ckpt 加载）——这就是论文 R2
    『local-only (no aggregation)』行的评估素材：每格 = 该域本地模型 × 该域测试集。
    out_json 非空时把 test 分片成绩写进该 json（--stage local 用，不碰 summary.json）。
    """
    U.hr("本地上限参照（只用本地数据，不上行）")
    rounds = int(C.get(cfg, "federated.rounds"))
    every = max(1, int(C.get(cfg, "federated.upload_every", 1)))
    total_epochs = max(1, int(rounds / every)) * int(C.get(cfg, "federated.local_epochs"))
    decay_step, _how = E.resolve_decay_step(cfg, total_epochs)
    print("[本地上限] 学习率：%s" % _how)
    if save_dir:
        print("[本地上限] 模型将存盘到 %s/local_<域>.pth（R2 local-only 素材）" % save_dir)
    out = {}
    saved = {}
    for name, d in domains.items():
        server.load_state(base_state)
        E.local_train(server.model, d["train"], epochs=total_epochs,
                      lr_strategy=list(C.get(cfg, "recipe.lr_strategy")),
                      decay_step=decay_step,
                      batch_size=int(C.get(cfg, "federated.batch_size")),
                      num_workers=int(C.get(cfg, "recipe.num_workers", 0)),
                      device=str(server.device),
                      loss_scope=str(C.get(cfg, "recipe.loss_scope", "batch")),
                      lambda_dice=float(C.get(cfg, "recipe.lambda_dice", 0.0) or 0.0),
                      dice_mode=str(C.get(cfg, "recipe.dice_mode", "pooled")),
                      verbose=False, tag=name + "/upper")
        if save_dir:
            # ⚠ local_train 就地改的是 server.model，而 load_state 把 base_state 以
            # **引用**记在 self.state（见 Server.load_state 的省拷贝注释）——不刷新的
            # 话 server.save 存回去的就是 pretrain 本身（R2 会变成零样本的复读机）。
            server.state = E.state_from_model(server.model)
            p = server.save(os.path.join(save_dir, "local_%s.pth" % name),
                            meta={"stage": "local_only", "domain": name,
                                  "epochs": total_epochs, "decay_step": decay_step,
                                  "init": "pretrain(base_state)",
                                  "lambda_dice": float(C.get(cfg, "recipe.lambda_dice", 0.0) or 0.0),
                                  "saved_at": U.now()})
            saved[name] = p
            print("[本地上限] 已存盘 %s" % p, flush=True)
        out[name] = server.score(d["test"], batch_size=int(C.get(cfg, "eval.batch_size", 4)),
                                 num_workers=int(C.get(cfg, "recipe.num_workers", 0)),
                                 logit_threshold=bool(C.get(cfg, "eval.logit_threshold")),
                                 with_img_metrics=True)
        print("[upper] %-10s（%d epoch 纯本地）IoU_fg %.4f | mIoU2类 %.4f(含背景) "
              "| imgF1 %.4f | AUC %.4f"
              % (name, total_epochs, out[name].get("iou_fg", float("nan")),
                 out[name]["miou"], out[name].get("img_f1", float("nan")),
                 out[name].get("img_auc", float("nan"))), flush=True)
    if out_json:
        U.dump_json(out_json, {
            "local_upper": out,
            "epochs_per_domain": total_epochs,
            "decay_step": decay_step,
            "saved": saved,
            "note": "R2 local-only：每域从 pretrain 纯本地连训同等步数、不上行；"
                    "逐域模型 → 逐域测试集。official/MVSS 口径请用 xdom_table "
                    "--ckpt local_<域>.pth 单域评估后 merge。",
        })
        print("[本地上限] 成绩与存盘清单：%s" % out_json)
    return out


# --------------------------------------------------------------------- 主流程
def resolve_admit_tau(cfg: dict, args, out_dir: str) -> None:
    """`--admit-tau auto`：直接取同一 tag 下 calib_tau.py 的产物，并核对标定工况。

    τ 必须与"被判的那个模型"出自同一次标定：换预训练权重 / 换 local_epochs / 换分辨率
    之后继续用手抄的旧 τ，准入判据就和实际增益区间错位了（mainA 里 τ 在
    0.00023–0.00166 之间漂了 7 倍，就是这个后果）。写错一个数量级时不会报错，
    只会静默全拦或全放。

    单独成函数是为了能在不建模型、不碰数据的前提下被 `check_version.py` 直接调起来
    —— 这段逻辑曾经把 `setup.n_admit`（{域: admit 张数} 的 dict）当成 `local_epochs`
    去做 int()，直到在 GPU 上跑到第 1038 行才炸。
    """
    if args.stage not in ("all", "fed"):
        return
    if str(C.get(cfg, "federated.protocol", "delta") or "delta").lower() != "delta":
        return                      # fedavg 对照没有准入，不存在 τ 可读
    if str(args.admit_tau).strip().lower() != "auto":
        return
    cj = os.path.join(out_dir, "calib.json")
    if not os.path.isfile(cj):
        raise SystemExit("--admit-tau auto 需要 %s，但它不存在。先跑：\n"
                         "  python fed_tools/calib_tau.py --tag %s"
                         % (cj, args.tag or os.path.basename(out_dir)))
    cal = U.load_json(cj, {}) or {}
    tau = cal.get("tau")
    if not isinstance(tau, (int, float)) or not tau > 0:
        raise SystemExit("--admit-tau auto：%s 里的 tau 不可用（%r）" % (cj, tau))
    C.set_(cfg, "delta.admit_tau", float(tau))

    st_up = cal.get("setup") or {}
    print("[init] admit_tau = %.6f（取自 %s；标定 ckpt=%s）"
          % (float(tau), cj, st_up.get("ckpt", "?")))

    # 工况核对：τ 是"模型状态 × 步数 × 分辨率"的函数，任一项变了都要重标。
    # 只打印不阻断 —— 有时就是想故意换个 local_epochs 试试，但必须留下痕迹。
    drift = []
    for key, cur, label in (
            ("local_epochs", int(C.get(cfg, "federated.local_epochs", 1)), "local_epochs"),
            ("img_size", int(C.get(cfg, "model.img_size", 256)), "img_size"),
            ("data_limit", int(C.get(cfg, "data.limit", 0) or 0), "data.limit")):
        was = st_up.get(key)
        if isinstance(was, (int, float)) and int(was) != cur:
            drift.append("%s %d→%d" % (label, int(was), cur))
    if drift:
        print("[init] !! 标定工况与本次不一致（%s），τ 可能失准 —— 用同一份配置重标，"
              "别手工改 τ" % "，".join(drift))

    n_adm = st_up.get("n_admit")            # {域: admit 张数}，不是轮数
    if isinstance(n_adm, dict) and n_adm:
        thin = [k for k, v in n_adm.items() if isinstance(v, (int, float)) and v < 50]
        print("[init] 标定时 admit 子集：%s%s"
              % ("，".join("%s %s 张" % (k, v) for k, v in n_adm.items()),
                 "（%s 偏小，τ 的极值估计噪声大）" % "、".join(thin) if thin else ""))


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = build_cfg(args)
    out_dir = run_dir(cfg, args)
    resolve_admit_tau(cfg, args, out_dir)
    fp_before = origapi.fingerprint()
    device = origapi.pick_device(args.device)
    origapi.use_device(device)
    img = int(C.get(cfg, "model.img_size"))
    seed = int(args.seed if args.seed is not None else C.get(cfg, "federated.seed", 42))
    U.set_seed(seed)
    if args.deterministic:
        # GPU 上同一份权重连测两遍，bce 会差 1e-4 量级（cuDNN 原子加/算法选择）。
        # 准入判据的 τ 要跟这个噪声底比，所以允许把它压到 0 便于标定。
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print("[init] 已开启确定性卷积（cudnn.deterministic=True）")

    U.hr("ConvNeXt 联邦训练")
    print("设备：%s | 图像尺寸：%d | 输出：%s" % (device, img, out_dir))
    if device.type == "cpu":
        print("[提示] 当前是 CPU。全量训练会很慢，先用 --smoke 验链路，正式训练请上 GPU。")

    args_obj = origapi.build_args(crop_size=[img, img],
                                  train_bs=int(C.get(cfg, "recipe.batch_size")),
                                  num_epochs=int(C.get(cfg, "recipe.num_epochs")))
    server = Server(cfg, device=str(device), args=args_obj)

    ck = args.ckpt or os.path.join(out_dir, "global.pth")
    pretrain_ck = os.path.join(out_dir, "pretrain.pth")
    summary = U.load_json(os.path.join(out_dir, "summary.json"), {}) or {}

    loaded = ""
    # `--stage all` 会自己重跑预训练，此时**不能**先加载上一次的 global.pth，
    # 否则等于静默热启动，预训练的数字就不是从随机初始化来的了。
    #
    # `--stage fed` 同理有坑：如果上一次 fed 跑到一半留了 global.pth，按"先 global 后
    # pretrain"的顺序会**静默续训**——τ 是在 pretrain.pth 上标定的，从半成品接着跑，
    # 准入判据与被判的模型就不是同一个状态了。所以 fed 默认只认 pretrain.pth，
    # 真要续训必须显式 --resume。
    if args.stage in ("eval", "probe", "local") and not args.no_pretrain_load:
        cands = (ck, pretrain_ck)
    elif args.stage == "fed" and not args.no_pretrain_load:
        cands = ((ck,) if args.resume else (pretrain_ck,))
        if not args.resume and os.path.isfile(ck):
            print("[init] 发现已有的 %s，本次**不**载入（要续训加 --resume）。"
                  "建议先把它改名/移走，免得跑完分不清是哪次的产物。" % ck)
    else:
        cands = ()
    for cand in cands:
        if os.path.isfile(cand):
            server.load(cand)
            loaded = cand
            print("[init] 载入权重 %s" % loaded)
            break
    if args.stage == "all" and os.path.isfile(ck) and not args.no_pretrain_load:
        print("[init] %s 已存在，但 --stage all 会重新预训练，本次**不**继承它"
              "（要续训请用 --stage fed）" % ck)
    # fed 阶段必须从一份预训练权重起跑：随机初始化下 τ 与 gain 全部没有意义，
    # 而且跑完看不出来。宁可直接停下来。
    if args.stage == "fed" and not loaded and not args.no_pretrain_load:
        raise SystemExit("--stage fed 需要预训练权重，但 %s 不存在。先跑 "
                         "`python fed_train.py --stage pretrain --tag %s`，"
                         "或确认 --tag 写对了（当前输出目录 %s）"
                         % (pretrain_ck, args.tag or "main", out_dir))

    # --stage local：R2『local-only』素材。必须从预训练权重出发（随机初始化下
    # "本地独训能到多少"没有对照意义），产出 local_<域>.pth + local_upper.json，
    # 不写 summary.json —— 绝不碰已完成臂的产物。
    if args.stage == "local" and not loaded and not args.no_pretrain_load:
        raise SystemExit("--stage local 需要预训练权重：用 --ckpt 指到（或复制）pretrain.pth，"
                         "如 --ckpt runs_fed/u_c1q_sd/pretrain.pth（当前输出目录 %s）"
                         % out_dir)

    if args.stage in ("all", "pretrain"):
        summary["pretrain"] = run_pretrain(cfg, args, server, img, out_dir)

    domains: Dict[str, dict] = {}
    if args.stage != "pretrain":
        domains = Da.build_domains(cfg, img, limit=int(C.get(cfg, "data.limit", 0) or 0))
    if not domains and args.stage != "pretrain":
        raise SystemExit("没有任何可用业务线，先跑 `python fed_tools/check_data.py`")

    # --stage local：训完存盘即返回，不进后面的联邦/评估/summary 流程
    if args.stage == "local":
        base_state = {k: v.clone() for k, v in server.state.items()}
        return run_local_upper_bound(cfg, args, server, domains, base_state,
                                     save_dir=out_dir,
                                     out_json=os.path.join(out_dir, "local_upper.json"))

    zero = None
    # `--stage fed` 开始时的模型状态就是"预训练后、注入前"，所以这里算出来的 zero
    # 与 `--stage all` 的 eval_zero 完全同义。分段跑（pretrain → calib → fed）是正式
    # 训练的推荐路径，不能因此丢掉"注入前/注入后"这张对照表。
    if args.stage in ("all", "fed") and domains:
        U.hr("零样本评估（预训练后、注入前）")
        zero = eval_domains(server, domains, cfg, tag="/zero")
        summary["eval_zero"] = zero
    base_state = {k: v.clone() for k, v in server.state.items()}

    if args.stage in ("all", "fed"):
        summary["federated"] = run_federated(cfg, args, server, domains, out_dir)
        p = server.save(os.path.join(out_dir, "global.pth"),
                        meta={"stage": "federated", "rounds": C.get(cfg, "federated.rounds")})
        print("[fed] 全局权重：%s" % p)
    fed_state = {k: v.clone() for k, v in server.state.items()}

    if args.stage == "probe":
        return run_probe(cfg, args, server, domains, out_dir, fp_before, device, img,
                         loaded=loaded)

    if args.stage in ("all", "fed", "eval") and domains:
        U.hr("注入后评估" if args.stage != "eval" else "评估")
        after = eval_domains(server, domains, cfg, tag="")
        summary["eval"] = after
        summary["eval_avg"] = avg_over(after)

        upper = None
        if args.stage in ("all", "fed") and bool(C.get(cfg, "eval.local_upper_bound", True)) \
                and not args.no_upper:
            upper = run_local_upper_bound(cfg, args, server, domains, base_state,
                                          save_dir=(out_dir if args.save_local else ""))
            summary["eval_local_upper"] = upper
            server.load_state(fed_state)        # 上界参照会改模型，跑完恢复联邦结果

        if zero is not None or upper is not None:
            table_of("三张表：零样本 / 注入后 / 本地上限（test 分片）",
                     after, zero, upper)
        else:
            table_of("评估结果（test 分片）", after)

        if bool(C.get(cfg, "eval.official", True)):
            try:
                summary["eval_official"] = eval_official(server, cfg, domains)
            except Exception as e:
                print("[eval] 官方全量测试集评估失败（不影响主结果）：%r" % (e,))

    if args.export_official:
        d = C.resolve(C.get(cfg, "project.official_ckpt_dir"))
        name = str(C.get(cfg, "project.official_ckpt_name", "Convnext"))
        paths = server.export_official(d, name)
        summary["export"] = paths
        print("[export] 已导出到 %s" % paths["state_dict"])
        print("[export] 现在可以直接跑原测试脚本：python test_Convnext_HR.py")

    ok, changed = origapi.watch_ok(fp_before)
    summary["fingerprint"] = {"before": fp_before, "unchanged": ok, "changed": changed}
    summary["run"] = {"tag": os.path.basename(out_dir), "device": str(device),
                      "img_size": img, "finished": U.now(), "loaded_from": loaded}
    old = U.load_json(os.path.join(out_dir, "summary.json"), {}) or {}
    old.update(summary)
    U.dump_json(os.path.join(out_dir, "summary.json"), old)
    U.dump_json(os.path.join(out_dir, "config_used.json"), cfg)

    U.hr("完成")
    print("结果：%s" % os.path.join(out_dir, "summary.json"))
    if ok:
        print("原仓库文件指纹：一致（%d 个文件未被修改）" % len(fp_before))
    else:
        print("原仓库文件指纹：!! 有变化 %s" % changed)
    return 0


def run_probe(cfg, args, server, domains, out_dir, fp_before, device, img,
              loaded: str = "") -> int:
    """分清"没学到"和"没校准"：只训一个客户端，看 mIoU / bce / AUC 各怎么动。

    典型信号：
      mIoU 一直 0，但 bce 在降 → 方向对了，只是 logits 还没跨过 0.5（缺校准/缺训练量）
      mIoU 和 bce 都不动          → 学习率/损失/数据极性有问题
      bce 反而升                 → 极性反了或学习率过大
    """
    U.hr("probe：单客户端本地训练诊断")
    if not loaded:
        print("[probe] !! 没有载入任何权重（随机初始化）。诊断仍能看出「学不学得动」，"
              "但和线上表现无关；想贴近线上请加 --tag <已有 run> 或 --ckpt <权重>。")

    name = next(iter(domains))
    d = domains[name]
    bs = int(C.get(cfg, "eval.batch_size", 4))
    epochs = int(C.get(cfg, "federated.local_epochs"))
    print("客户端：%s（train %d / admit %d / test %d）"
          % (name, len(d["train"]), len(d["admit"]), len(d["test"])))
    before = server.score(d["test"], batch_size=bs,
                          num_workers=int(C.get(cfg, "recipe.num_workers", 0)),
                          with_img_metrics=True)
    print("[probe] 训练前：IoU_fg %.4f | mIoU2类 %.4f(含背景) | bce_bal %.4f | bce %.4f "
          "| AUC(soft) %.4f | acc %.4f | pred_frac %.4f"
          % (before.get("iou_fg", float("nan")), before["miou"], before["bce_bal"],
             before["bce"], before.get("img_auc_soft", float("nan")), before["acc"],
             before["pred_frac"]))
    hist = E.local_train(server.model, d["train"], epochs=max(1, epochs),
                         lr_strategy=list(C.get(cfg, "recipe.lr_strategy")),
                         decay_step=max(1, int(C.get(cfg, "recipe.num_epochs", 40)) // 5),
                         batch_size=int(C.get(cfg, "federated.batch_size")),
                         num_workers=int(C.get(cfg, "recipe.num_workers", 0)),
                         device=str(server.device),
                         loss_scope=str(C.get(cfg, "recipe.loss_scope", "batch")),
                         lambda_dice=float(C.get(cfg, "recipe.lambda_dice", 0.0) or 0.0),
                         dice_mode=str(C.get(cfg, "recipe.dice_mode", "pooled")),
                         verbose=True, tag="probe")
    after = server.score(d["test"], batch_size=bs,
                         num_workers=int(C.get(cfg, "recipe.num_workers", 0)),
                         with_img_metrics=True)
    print("[probe] 训练后：IoU_fg %.4f | mIoU2类 %.4f(含背景) | bce_bal %.4f | bce %.4f "
          "| AUC(soft) %.4f | acc %.4f | pred_frac %.4f"
          % (after.get("iou_fg", float("nan")), after["miou"], after["bce_bal"],
             after["bce"], after.get("img_auc_soft", float("nan")), after["acc"],
             after["pred_frac"]))
    # 判据用 bce_bal（训练同款平衡权重）：未加权 bce 在背景占 90% 时
    # "全预测背景"也能降，会把"退化成全 0"误判成"在学"。
    verdict = "未知"
    if after["bce_bal"] > before["bce_bal"] + 1e-3:
        verdict = "bce_bal 变差：疑似掩膜极性反了或学习率过大"
    elif after["miou"] <= 1e-6 and after["bce_bal"] < before["bce_bal"] - 1e-3:
        verdict = "bce_bal 在降但 mIoU=0：方向对、缺校准（增加训练量或调阈值口径）"
    elif after["miou"] > before["miou"] + 1e-3:
        verdict = "正常在学"
    print("[probe] 判断：%s" % verdict)

    U.dump_json(os.path.join(out_dir, "probe.json"),
                {"client": name, "before": before, "after": after,
                 "history": hist, "verdict": verdict, "finished": U.now()})
    ok, changed = origapi.watch_ok(fp_before)
    print("[probe] 原仓库文件指纹：%s" % ("一致" if ok else "有变化 %s" % changed))
    return 0


def eval_official(server: Server, cfg: dict, domains: Dict[str, dict]) -> Dict[str, dict]:
    """用原仓库的测试集加载器（`data_dir` 布局）跑一遍全量测试集。"""
    root = C.resolve(C.get(cfg, "project.data_root"))
    bs = int(C.get(cfg, "eval.batch_size", 4))
    lt = bool(C.get(cfg, "eval.logit_threshold"))
    out = {}
    args_obj = origapi.build_args(crop_size=[int(C.get(cfg, "model.img_size"))] * 2,
                                  train_bs=bs, num_epochs=int(C.get(cfg, "recipe.num_epochs")))
    U.hr("原仓库全量测试集（IMD_dataloader.eval_dataset_loader_init 口径）")
    for name in domains:
        tag = str(name).strip().lower()
        if tag not in origapi.DOMAIN_TAG:
            continue
        # 原仓库加载器认的是 `fake.txt` / `alllist.txt` + 真实图文件。数据只同步了
        # 目录结构（图不在）时会在这里炸，不能让它把整轮训练带崩——单独兜住并说清原因。
        try:
            loader, label = origapi.official_loader(args_obj, origapi.DOMAIN_TAG[tag],
                                                    root=root, batch_size=1)
            m = _eval_loader(server, loader, lt,
                             max_images=int(C.get(cfg, "eval.official_max", 0) or 0))
        except Exception as e:                      # noqa: BLE001
            print("[official] %-10s 跳过：%s（该目录缺清单或图文件）"
                  % (name, type(e).__name__), flush=True)
            continue
        out[name] = m
        print("[official] %-10s IoU_fg %.4f | mIoU2类 %.4f(含背景) | imgF1 %.4f | AUC %.4f"
              % (label, m.get("iou_fg", float("nan")), m["miou"], m["img_f1"], m["img_auc"]),
              flush=True)
    return out


@torch.no_grad()
def _eval_loader(server: Server, loader, logit_threshold: bool, max_images: int = 0) -> dict:
    """按 Val* 数据集的原样输出（4 元组或 5 元组都吃）做评估。"""
    from fed.metrics import BinaryMeter, _nanmean, per_image_f1_auc
    import torch.nn.functional as F

    meter = BinaryMeter()
    f1s, aucs = [], []
    server.model.eval()
    for i, data in enumerate(loader):
        if max_images and i >= int(max_images):
            break
        image, mask = data[0], data[1]
        image = image.to(server.device)
        mask = mask.to(server.device).float()
        if mask.dim() == 4:
            mask = mask.squeeze(1)
        out = server.model(image)
        if isinstance(out, (list, tuple)):
            out = out[0]
        if out.dim() == 4:
            out = out.squeeze(1)
        if out.shape[-2:] != mask.shape[-2:]:
            out = F.interpolate(out.unsqueeze(1), size=mask.shape[-2:],
                                mode="bilinear", align_corners=True).squeeze(1)
        meter.update(out, mask, logit_threshold=logit_threshold)
        r = per_image_f1_auc(out[0], mask[0], logit_threshold=logit_threshold)
        f1s.append(r["f1"])
        aucs.append(r["auc_bin"])
    m = meter.compute()
    m["img_f1"] = _nanmean(f1s)
    m["img_auc"] = _nanmean(aucs)
    pf = float(m.get("pred_frac", float("nan")))
    m["degenerate"] = bool(pf == pf and (pf < 1e-4 or pf > 1.0 - 1e-4))
    m["n"] = len(f1s)
    return m


if __name__ == "__main__":
    sys.exit(main())
