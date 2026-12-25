"""配置：默认值（尽量照抄 utils/config.py 的数值）+ YAML 覆盖 + 点号取值。"""

from __future__ import annotations

import os
from typing import Any, Dict


DEFAULTS: Dict[str, Any] = {
    "project": {
        "data_root": "data_dir",        # 各业务线父目录（GPU 机上的统一数据根）
        "run_root": "runs_fed",
        # 原 test_Convnext_HR.py 读 checkpoint/Convnext_checkpoint/Convnext.pth，
        # 联邦训练完把全局权重导出到这里，就能直接用原测试脚本复现。
        "official_ckpt_dir": "checkpoint/Convnext_checkpoint",
        "official_ckpt_name": "Convnext",
    },
    "model": {
        "img_size": 256,            # = 原 crop_size
        # 解码器 HamDecoder 里的 NMF "Hamburger" 是否保留。
        #
        # `network/hamburger.py:NMF2D` **没有任何可学习参数**（0 个 Parameter、
        # 0 个 buffer，state_dict 里查不到 `ham.*`），它的 bases 由
        # `rand_init=True` 在**每次前向**用 `torch.rand` 重抽，再做 6 次乘性迭代。
        # 后果：同一权重、同一批图，eval 两次结果都不一样（实测池化 IoU 0.06491/0.06498）。
        # 这不是"训练出来的模块"，是每次前向重新掷骰子的随机低秩投影。
        #
        # 设 false 时 `origapi.build_model()` 把 `HamBurger.ham` 换成 `nn.Identity()`：
        # 骨干、bread/cheese 卷积、全部权重与 state_dict 键**完全不变**（旧 ckpt 仍可加载），
        # 只是去掉这一段随机重构 → 前向变成确定性的。
        "use_ham": True,
        # 输出头融合网格相对输入的比例（2026-12-14 修 `ours_ding.py` 写死 48×48 的坑）。
        #   0.25   → 256 出 64×64、512 出 128×128（修复版，默认）
        #   0.1875 → 256 恰好 48×48，与 v6/v7/R0/casia1_v1_256 那批历史 run 逐位一致（复现用）
        # 只改 forward 的插值尺寸，不新增/改名任何参数 → 旧 ckpt 仍可加载。
        # 注意：`use_ham: true` 时 NMF 的 token 数随网格平方增长（0.25@512 → 16384 个
        # token，比 0.1875@256 的 2304 多 7 倍），显存/时间会明显上升；本仓库正式实验
        # 用 `use_ham: false`，不受影响。
        "grid_ratio": 0.25,
        # 解码头选型（2026-12-14 新增）：
        #   "legacy" —— 旧头原样（HamDecoder + 48 网格 + Fusion_block，头部 43M 参数）。
        #               默认保持 legacy，保证 7 份历史配置不写这条也不会悄悄换结构。
        #   "unet"   —— ConvNeXt 四级特征直接进 U-Net 解码头（全卷积，头部 ~0.8M）。
        #               全模型 71M → ~29M；不使用 grid_ratio / use_ham（两者对它无效）。
        "head": "legacy",
        "dec_dim": 128,             # head=unet 时各级侧连接/融合的通道数
        # head=unet 时 logit 的分辨率：off=/4、x2=/2（推荐）、x4=/1（最贵）
        "head_refine": "x2",
        # head=unet 时在 /4 接一条轻量门控分支（dec_dim→1 的 1×1 + sigmoid，
        # 混 p 与同级编码器特征 f1，129 参数）。默认 false = 与之前的 run 逐位一致。
        "head_edge": False,
        # head_edge 打开时门控的**起始值**（sigmoid 后的 g，不是 logit）。
        # 0.5 = 起点 p'=0.5p+0.5f1（字面的等权混合）；0.95 = p'≈p，起点与
        # head_edge=false 的 baseline 数值重合，A/B 差异才可归因于"门控学到了东西"。
        # 代价：g0 越接近 1 门控自身的梯度越弱（g0(1-g0)：0.5→0.25, 0.95→0.0475）。
        "head_edge_g0": 0.5,
        # head=unet 时**输出层**的中间宽度（0 = 原来的单层 1×1）。
        # 0 时决策层只有 cin+1 = 65 个参数（占解码头 0.009%），实测后果是扫阈值时
        # IoU 从 0.35 跳到 0.85 —— 判决点完全由 up1 的输出分布决定，阈值一动就翻盘。
        # 32 → cin→32 的 3×3 + GELU + 32→1 的 3×3，共 18,753 参数（+18,688）。
        "head_mid": 0,
    },
    "recipe": {                     # 全部来自 utils/config.py / train.py
        "lr_strategy": [2.0e-4, 1.0e-4, 5.0e-5, 2.5e-5, 1.25e-5],
        "learning_step": 5,         # 原 learning_step，决定 lr_decay_step = num_epochs//5
        "num_epochs": 40,           # 本次训练总 epoch 基准（只影响阶梯宽度）
        # faithful = 原仓库语义（decay_step 恒为 800//5=160，与本次 epoch 数无关）
        # spread   = 5 档铺满本次训练（预算短时唯一能真正退火的选项）
        "lr_schedule": "faithful",
        "lr_decay_ref": 800,
        "batch_size": 24,           # 原 train_bs
        "num_workers": 0,           # 原 8；Windows 下多进程易卡，默认 0
        "loss_scope": "batch",      # batch = 逐位复刻 train.py；image = 逐图更稳
        # 区域重叠项。原 train.py 里 dice_loss 定义了但被注释掉，实际只有平衡 BCE →
        # 输出在 0.5 处系统性超报（CASIA2 上 pred_frac 是 gt 的 1.5~2.2 倍），
        # IoU 被 FP 压住。给 0.5 就是直接优化 overlap，属于**偏离原 recipe** 的改动。
        "lambda_dice": 0.0,
        "seed": 40,                 # 原 torch.manual_seed(40)
    },
    "data": {
        # 客户端业务线（AutoSplice 已从实验中移除；KINDS 里仍留声明，加回来只需补一项）
        "domains": ["columbia", "Coverage", "DSO", "NIST16", "IMD2020"],
        "include_authentic": True,      # Authentic/、<stem>_orig 当真图一起训
        "train_frac": 0.7,
        "admit_frac": 0.15,         # 准入集（只给准入用，不进报告，避免选择泄漏）
        "min_test": 20,
        "limit": 0,                 # 每个域最多取多少张（0=全量）
        "seed": 42,
    },
    "server_pretrain": {
        # 可信服务端独有的数据（客户端拿不到）。kind 见 fed/data.py:SOURCES
        "sources": [
            {"root": "CASIA2", "kind": "casia2", "weight": 1.0},
        ],
        "epochs": 6,
        "batch_size": 8,
        "max_per_epoch": 0,         # 每 epoch 采样上限（0=按源规模）
        # 一个 epoch 抽多少样本（0 = 按数据集大小 = **原 train.py 的口径**）。
        # 原因：原脚本用的 `Finetune_TrainData.__len__` 返回的是 alllist.txt 行数，
        # config 里的 train_num=160000 被 `utils/load_tdata.py:479` 覆盖掉后再没使用过。
        # 所以"200 epoch"必须和"数据集大小"绑在一起说；填 160000 会把一个 epoch
        # 放大成 6667 step，同一个词差 278 倍。
        "samples_per_epoch": 0,
        # 每个 epoch 额外量一遍**训练集固定子集**的拟合度（0=关，240=抽 240 张）。
        # 没有这个数就只能拿验证集曲线猜训练状态：canary_t200 那次验证 bce_bal
        # 从 0.63 涨到 1.58（发散），但训练集到底拟合到什么程度，全程没有记录。
        "train_probe": 0,
        "select_by": "bce_bal",     # bce_bal = 训练同款平衡权重，不会被"全预测背景"骗
        # 扫阈值：把"模型能力"（iou_fg_best）和"判决点"（iou_fg@0.5）分开。
        # 平衡 BCE 训出来的模型在 0.5 处天然超报，不开这个会把"判决点错位"误判成"没学会"。
        "sweep_thr": False,
        "val_split": "stride",      # stride=等距切（默认，论文口径）；group=按原图分组
        "val_frac": 0.05,           # 验证集占源的比例。group 下落小它可同时拿到"数据量"和"干净"
    },
    "federated": {
        # delta   = 本文方法（ΔW 稀疏通道上行 + 服务端准入注入）
        # fedavg  = 终稿对照：标准 FedAvg（上传整模型、按样本量加权平均，无准入）
        "protocol": "delta",
        "fedavg_weight": "data",     # FedAvg 权重：data=按各域 train 样本数 | uniform=等权
        "rounds": 8,
        "upload_every": 1,          # 每 E 轮上行一次；同步轮本地训 E×local_epochs，总量不变
        "local_epochs": 1,
        "batch_size": 8,
        "order": "given",           # given | random
        "seed": 42,
    },
    "delta": {                      # 上行面：ConvNeXt stage1/2 的通道级 ΔW
        "stages": [1, 2],
        "include_downsample": True,
        "include_prompt": False,    # prompt 分支默认不上行（消融时开）
        "rho": 0.2,                 # 上行通道比例
        "alpha": 0.5,               # 服务端注入步长 W ← W + α·ΣΔW
        "signal": "delta",          # delta | random | full（random/full 作对照）
        "dtype": "fp16",
        "admit_metric": "bce_bal",  # 判据：平衡 bce 越低越好（与训练目标一致）
        "admit_tau": 0.0,           # 绝对门槛
        "admit_rho": 0.0,           # 相对门槛：gain ≥ rho × best_gain
        "strict": True,             # 回滚残差不为 0 时直接拒
        "agg": "sum",               # 多份载荷怎么合并：sum=α·ΣΔW（旧）| mean=按通道计数平均
        "commit_clip": 0.0,         # >0 = 每张量 trust region：‖Δ̄‖≤clip·‖W‖（只缩不放）
        "admit_gate": "on",         # on=双阈值准入；off=全收对照（gain 照记，不做门槛筛选）
    },
    "eval": {
        "logit_threshold": False,   # True = 复刻原脚本 logits>0.5 口径
        "with_img_metrics": True,   # 逐图 F1/AUC（原 test_Convnext_HR 口径）
        "official": True,           # 额外跑一遍原仓库全量测试集（可比数字）
        "official_max": 0,          # 只跑前 N 张（0=全量；CPU 上调小）
        "local_upper_bound": True,  # 额外训一份"只用本地数据"的上界参照
        "batch_size": 4,
    },
}


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


# 运行时开关：`model.use_ham` 是**建模型**的参数，不属于数据管线，所以不能只在
# cfg 字典里放着等人去读 —— 一旦某个工具忘了读，就会用"有 ham 的模型"去评估
# "无 ham 训练出来的权重"，数字直接是垃圾。这里在**加载配置时**统一落进模块全局，
# `origapi.build_model()` 每次建模型都来问一次，保证「配置写什么，模型就建什么」。
_RUNTIME: Dict[str, Any] = {"use_ham": True, "grid_ratio": 0.25,
                            "head": {"kind": "legacy", "dec_dim": 128, "refine": "x2",
                                     "edge": False, "edge_g0": 0.5, "head_mid": 0}}


def use_ham() -> bool:
    """当前进程该不该保留 NMF Hamburger（默认 True = 原网络原样）。"""
    return bool(_RUNTIME["use_ham"])


def set_use_ham(flag: bool) -> bool:
    """显式覆盖（命令行/自检用）。返回覆盖后的值。"""
    _RUNTIME["use_ham"] = bool(flag)
    return use_ham()


def grid_ratio() -> float:
    """输出网格比例（建模型用；理由同 use_ham：必须按配置建，不能各工具各读各的）。"""
    return float(_RUNTIME["grid_ratio"])


def set_grid_ratio(v: float) -> float:
    _RUNTIME["grid_ratio"] = float(v)
    return grid_ratio()


def head_cfg() -> Dict[str, Any]:
    """解码头选型（建模型用）。返回 kind / dec_dim / refine / edge 的拷贝。"""
    return dict(_RUNTIME["head"])


def set_head_cfg(kind: str | None = None, dec_dim: int | None = None,
                 refine: str | None = None,
                 edge: bool | None = None,
                 edge_g0: float | None = None,
                 head_mid: int | None = None) -> Dict[str, Any]:
    cur = _RUNTIME["head"]
    if kind is not None:
        cur["kind"] = str(kind).lower()
    if dec_dim is not None:
        cur["dec_dim"] = int(dec_dim)
    if refine is not None:
        cur["refine"] = str(refine).lower()
    if edge is not None:
        cur["edge"] = bool(edge)
    if edge_g0 is not None:
        cur["edge_g0"] = float(edge_g0)
    if head_mid is not None:
        cur["head_mid"] = int(head_mid)
    return head_cfg()


def load_config(path: str | None = None) -> Dict[str, Any]:
    cfg = _deep_merge({}, DEFAULTS)
    if path and os.path.isfile(path):
        import yaml
        with open(path, encoding="utf-8") as f:
            _raw = yaml.safe_load(f) or {}
        # 段名写错 / 多一层缩进 / 换行缩进错位，都会让整段变成"没人读的孤儿"。
        # 这类错误 yaml 本身完全合法，所以必须在合并前用原始顶层键逐个对账。
        _unknown = [k for k in _raw if k not in DEFAULTS]
        if _unknown:
            print("[config] !! %s 里有不认识的顶层段 %s —— 这些段**不会被任何代码读取**。"
                  " 已知段：%s" % (path, _unknown, list(DEFAULTS)), flush=True)
        cfg = _deep_merge(cfg, _raw)
    elif path:
        # 路径给了但文件不在（拼错 / cwd 不对 / 相对路径）：
        # 这里以前是静默退回默认值，后果是"整份配置失效却毫无提示"——
        # 表现就是日志里 select_by=bce_bal、训练集 IoU 一直是 —、没有 [@阈值→IoU]。
        print("[config] !! 找不到配置文件 %r —— 本次**全部**使用内置默认值："
              "select_by=bce_bal / train_probe=0 / sweep_thr=False / "
              "epochs=6 / sources=CASIA2（不是 CASIA1）\n"
              "           先跑 `python fed_tools/show_config.py <你的.yaml>` 核对再开训"
              % (path,), flush=True)
    # 顺着配置把结构开关同步进运行时（只在非默认值时提示，默认路径保持安静）
    _gr = float(get(cfg, "model.grid_ratio", 0.25) or 0.25)
    if _gr != grid_ratio():
        set_grid_ratio(_gr)
        print("[config] model.grid_ratio=%.4f → 输出网格 256→%d, 512→%d（%s）"
              % (_gr, round(256 * _gr), round(512 * _gr), path or "<默认配置>"), flush=True)
    _hon = bool(get(cfg, "model.use_ham", True))
    if _hon != use_ham():
        set_use_ham(_hon)
    if not _hon:
        print("[config] model.use_ham=false → 建模型时移除 NMF Hamburger（%s）"
              % (path or "<默认配置>"), flush=True)
    _hm = {"kind": str(get(cfg, "model.head", "legacy") or "legacy").lower(),
           "dec_dim": int(get(cfg, "model.dec_dim", 128) or 128),
           "refine": str(get(cfg, "model.head_refine", "x2") or "x2").lower(),
           "edge": bool(get(cfg, "model.head_edge", False)),
           "edge_g0": float(get(cfg, "model.head_edge_g0", 0.5) or 0.5),
           "head_mid": int(get(cfg, "model.head_mid", 0) or 0)}
    if _hm != head_cfg():
        set_head_cfg(**_hm)
        print("[config] model.head=%s（dec_dim=%d, refine=%s, edge=%s%s, head_mid=%d）"
              "→ 解码头换型（%s）"
              % (_hm["kind"], _hm["dec_dim"], _hm["refine"], _hm["edge"],
                 ("，g0=%.2f" % _hm["edge_g0"]) if _hm["edge"] else "",
                 _hm["head_mid"], path or "<默认配置>"), flush=True)
    return cfg


def get(cfg: Dict[str, Any], key: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def set_(cfg: Dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    cur = cfg
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def resolve(path: str, base: str | None = None) -> str:
    if not path:
        return path
    if os.path.isabs(path):
        return os.path.abspath(path)
    root = base or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.abspath(os.path.join(root, path))


def casefix(path: str) -> str:
    """把大小写不匹配的路径纠正成磁盘上的真实写法。

    Windows 的文件系统不区分大小写，配置里写 `COVERAGE` 也能打开 `Coverage/`；
    但同一份配置搬到 Linux 的 GPU 机上就变成"目录不存在"，而且这个错法很难一眼
    看出来（报的是"一张都没扫到"）。这里逐段纠正，只做"存在性检查 + 列目录"，
    不碰任何数据；路径本来就存在时原样返回。
    """
    if not path:
        return path
    p = os.path.abspath(path)
    if os.path.exists(p):
        return p
    drive, rest = os.path.splitdrive(p)
    cur = (drive + os.sep) if drive else os.sep
    for part in rest.replace("\\", "/").split("/"):
        if not part:
            continue
        cand = os.path.join(cur, part)
        if os.path.exists(cand):
            cur = cand
            continue
        try:
            entries = os.listdir(cur)
        except OSError:
            return p
        low = {e.lower(): e for e in entries}
        e = low.get(part.lower())
        if not e:
            return p
        cur = os.path.join(cur, e)
    return cur


def resolve_any(path: str, base: str | None = None) -> str:
    """先按 `base` 解析，不存在再按项目根解析；都不存在就返回第一候选。

    存在的意义：数据可能分散在两处——业务线在 `data_root` 下，而像
    `data_dir/autosplice` 这种是跟着项目走的。纯拼接会把它拼成
    `<data_root>/data_dir/autosplice`（不存在），然后报"目录不存在"。
    只在第一候选**不存在**时才回落，所以原有写法行为不变。
    两条候选都会做大小写纠正（`COVERAGE` → `Coverage`）。
    """
    first = casefix(resolve(path, base))
    if os.path.exists(first):
        return first
    alt = casefix(resolve(path))
    if os.path.exists(alt):
        return alt
    return first
