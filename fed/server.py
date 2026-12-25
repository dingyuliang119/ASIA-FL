"""服务端：可信聚合端。只做三件事——预训练、打分、把通过的 ΔW 注入全局模型。

和 FedAvg 的根本差别
--------------------
FedAvg 让客户端上传**整模型**（本模型 283.9 MB / 70.96 M 参数），服务端做加权平均，
于是"客户端训得好不好"和"服务端收不收"是同一件事，可信服务端退化成一台求和机。
这里上传的是 **ConvNeXt stage1/2 的稀疏通道 ΔW**（默认 ρ=0.2、fp16，约 1~3 MB），
服务端先用准入筛，再按 `W ← W + α·ΣΔW` 注入 —— 服务端是有判断力的一方。
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from . import config as C
from . import delta as D
from . import engine as E
from . import metrics as M
from . import origapi
from .losses import score_from_metrics
from .utils import dump_json, now

# 逐轮日志的指标图例（只在 ep0 打一次）。写死在这里而不是散在各处，是因为
# **同一个数字换个名字就能把人带偏**：`miou` 含背景、前景小时被背景抬到 0.44，
# 看着像"定位有一半准"；`acc 0.77` 低于"全判背景"的 0.90，才是它真实的位置。
LEGEND = (
    "\n[指标图例] 每行两个数据集，别看串：\n"
    "  · 训练集 IoU  = 固定 150 张训练图探针（增强关）→ 量"
    "\"记住了没有\"，是诊断量\n"
    "  · 留出集 IoU  = group 切分的 test 分片、只算篡改图 → 量"
    "\"能不能用\"，这才是成绩\n"
    "  · 所有 IoU 都是阈值 0.5；[@x→y] = 扫阈值最优（x 是最优阈值）\n"
    "  · cov = 预测面积/真值面积。>1.25 即超报，此时 IoU 的上限≈1/cov\n"
    "    （cov 1.73 → 上限 0.58；盯着 IoU 不如先盯 cov）\n"
    "  · 像素acc 括号里是\"全判背景\"的基线；**低于它说明比什么都不做还差**\n"
    "  · mIoU2类 = (前景IoU + 背景IoU)/2，背景占 90% 时它主要由背景决定，"
    "\n    **不要当定位精度用**，本项仅留作和原脚本口径对照\n"
    "  · 选模键 = 决定存哪一轮的那个量；若是 tr_*，存的是\"背得最熟\"那轮，"
    "不保证泛化最好\n"
)

# select_by 的排序口径：越大越好
# bce_bal = 训练同款平衡权重下的 BCE，对"全预测背景"这种退化不买账，是默认口径。
# 纯 bce 在极端不均衡数据上会奖励"什么都不预测"，只留作与原脚本对照。
_SELECT_KEY = {
    "bce_bal": lambda m: (-_v(m, "bce_bal"), m["miou"]),
    "bce": lambda m: (-m["bce"], m["miou"]),
    "miou": lambda m: (m["miou"], -_v(m, "bce_bal")),
    "f1": lambda m: (m["f1"], -_v(m, "bce_bal")),
    "img_f1": lambda m: (m.get("img_f1", float("nan")), -_v(m, "bce_bal")),
    "acc": lambda m: (m["acc"], -_v(m, "bce_bal")),
    # 前景 IoU 优先：miou 是"背景+前景"两类均值，背景那半在稀疏掩膜上几乎恒高，
    # 会把"什么都没学到"抬成 0.45 上下。iou_fg 才是定位能力本身。
    # _t 后缀 = 只在带掩膜（篡改）图上统计，与"篡改集上测试"的常规口径一致。
    "iou_fg": lambda m: (m.get("iou_fg", float("nan")), -_v(m, "bce_bal")),
    "iou_fg_t": lambda m: (m.get("iou_fg_t", float("nan")), -_v(m, "bce_bal")),
    # 扫阈值后的 IoU 上限：把"判决点错位"从"模型不行"里拆出来。
    # 只用它判"还能不能救"，**不能**当成绩报（阈值是在同一批验证图上挑的）。
    "iou_fg_best": lambda m: (m.get("iou_fg_best", float("nan")), -_v(m, "bce_bal")),
    "iou_fg_best_t": lambda m: (m.get("iou_fg_best_t", float("nan")), -_v(m, "bce_bal")),
    # 训练集固定子集上的拟合度（train_probe>0 时才有 tr_* 这几个键）。
    # 阶段 1 的验收量就是它：iou_fg_t 在 49/69 张的小留出集上 sd≈0.02，选模等于挑噪声，
    # 2026-12-05 的 casia2_full_all 因此把 ep129（tr_iou_fg 0.2863）存成了 pretrain.pth，
    # 而同一份 history 里 ep299 的 tr_iou_fg 是 0.675。用 tr_iou_fg 选模 = 存"拟合最好"那轮，
    # 与阶段 1 的验收口径一致；代价是它**不能**当泛化成绩报（训练集的东西）。
    "tr_iou_fg": lambda m: (m.get("tr_iou_fg", float("nan")), -_v(m, "tr_bce_bal")),
    "tr_kappa": lambda m: (m.get("tr_kappa", float("nan")), -_v(m, "tr_bce_bal")),
    # 与阈值无关的两个口径。bce/bce_bal 在 p<0.5 的退化区会奖励"整体抬升概率"，
    # 因此都可以被一份只改全局 bias 的载荷改善；soft_dice 对"只在真值区抬升"更敏感。
    "soft_dice": lambda m: (m.get("soft_dice", float("nan")), -_v(m, "bce_bal")),
    # 最强的一个：AUC 只看排序，对任何单调变换（含整体平移）完全不变，
    # 因此能真正区分"定位改善"与"输出平移"。代价是需要足够的正负图，评估集要够大。
    "img_auc_soft": lambda m: (m.get("img_auc_soft", float("nan")), -_v(m, "bce_bal")),
}


def _v(m: dict, key: str) -> float:
    """取指标并兜底：缺失/NaN → 极大值（这样 -_v 变成极小，排在最后）。"""
    v = m.get(key)
    if v is None or v != v:
        return 1e18
    return float(v)


def _nan(v) -> float:
    return float("nan") if v is None else float(v)


def _f3(v, w: int = 5) -> str:
    """定宽三位小数，**缺值打 '—' 而不是 nan**。

    日志里 `nan` 会被读成"算坏了"，而它多数时候只表示"这一项本轮没测"
    （没给 val_ds / 没开 sweep / 没开 train_probe）。两者必须能区分开。
    """
    if v is None or v != v:
        return "%*s" % (max(1, w - 1), "—")   # '—' 是 2 列宽，少补一格才对得齐
    return "%.3f" % float(v)


def _fx(v, w: int = 5) -> str:
    """cov 的定宽渲染：正常打 '5.05x'（5 列），缺值打 '—' 并补成同样 5 列。

    为什么必须单独一个函数：`%-5s % "—"` 只按**字符数**补到 5（'—' + 4 空格），
    而 '—' 在多数等宽字体里占 2 列 → 实际显示 6 列，比 '5.05x' 宽 1 列。
    后果是"缺值行"从 cov 这一格往后的所有列整体右移一格，与相邻正常行错开 ——
    日志一旦错位，跨行的数值对比就会读错列（这个坑在 `_f3` 上已经踩过一次）。
    """
    if v is None or v != v:
        return "%*s" % (max(1, w - 1), "—")
    return "%.2fx" % float(v)


def gate_stats(model) -> tuple:
    """/4 门控分支的两个标量，用于判定"门控到底学没学"。

    `edge_gate` 是 1×1 conv：`g = sigmoid(w·p + b)`。只看 `sigmoid(b)` 会误判 ——
    当 weight 学会随 p 变化、而 b 恰好停在 0 时，逐像素 g 可能已经从 0.05 走到 0.95，
    但 `sigmoid(b)` 依然是 0.500，日志读起来像"门控没学"。所以必须同时给：

      g0  = sigmoid(b)       门控的**先验**中心（输入为 0 时 g 的取值）
      |w| = mean(|w|)        gate 对 p 的**敏感度**；≈0 表示 g 与 p 无关，退化常数门

    三种情形据此可分：
      g0≈0.500 且 |w|≈0.00  → 这条分支等于"p 与 f1 固定等权平均"，门控没参与学习；
                              结论只能说"残差混合有用"，不能说"门控有用"
      g0≠0.500 且 |w|≈0.00  → 学成了常数门（软选择 p 或 f1 的一侧）
      |w| 明显 >0            → 真正空间自适应的门控

    返回 (g0, wmean)，未开 head_edge 时返回 (None, None)。
    """
    eg = getattr(getattr(model, "head_unet", None), "edge_gate", None)
    if eg is None:
        return None, None
    with torch.no_grad():
        g0 = float(torch.sigmoid(eg.bias.detach()).mean().item())
        wm = float(eg.weight.detach().abs().mean().item())
    return g0, wm


def _score_tuple(m: dict, select_by: str):
    fn = _SELECT_KEY.get(str(select_by).lower(), _SELECT_KEY["bce_bal"])
    vals = fn(m)
    return tuple((-1e18 if (v != v) else float(v)) for v in vals)


def _make_probe(ds, k: int):
    """从训练集里取固定的前 k 张，做成**关增强**的子集，用于量"训练拟合度"。

    为什么关增强：增强是给优化加噪声的，量拟合度时要把这份噪声摘掉，否则
    同一个子集的 IoU 会随 epoch 抖动，读不出趋势。
    `DomainDataset` 直接按 pairs 重建（能精确控制 aug）；其它组合数据集退化成
    `Subset`，会带上原有增强的噪声——这时只看趋势，不要拿绝对值和别的档比。
    """
    k = max(1, int(k))
    if hasattr(ds, "pairs"):
        from .data import DomainDataset
        sub = list(ds.pairs)[:k]
        return DomainDataset(sub, getattr(ds, "crop", (256, 256)), aug=False,
                             flip=bool(getattr(ds, "flip", False)),
                             seed=int(getattr(ds, "seed", 0)), tag="train-probe")
    from torch.utils.data import Subset
    n = len(ds)
    return Subset(ds, list(range(min(k, n))))


def average_states(states: List[Dict[str, torch.Tensor]],
                   weights: Optional[Sequence[float]] = None) -> Dict[str, torch.Tensor]:
    """FedAvg 聚合：逐张量加权平均，返回**新的**状态字典（不改入参）。

    为什么在这里而不是 delta.py：这是"整模型上传后直接平均"的对照协议，
    和 ΔW 载荷/注入无关。只对浮点张量求加权平均，累加用 fp32（fp16 权重
    多份求和会掉精度，且 fp16 累加在 CPU 上也可能报 dtype 不一致）；
    非浮点张量（num_batches_tracked 等整型 buffer）各客户端一致，取第一份。
    """
    if not states:
        raise ValueError("average_states：客户端状态列表为空")
    n = len(states)
    ws = [1.0] * n if weights is None else [float(w) for w in weights]
    if len(ws) != n:
        raise ValueError("average_states：权重个数 %d 与状态数 %d 不一致" % (len(ws), n))
    if any(w < 0.0 or w != w for w in ws):
        raise ValueError("average_states：权重必须是非负有限数，收到 %r" % (ws,))
    tot = float(sum(ws))
    if tot <= 0.0:
        raise ValueError("average_states：权重之和必须 > 0，收到 %r" % (ws,))
    ws = [w / tot for w in ws]

    keys = list(states[0].keys())
    out: Dict[str, torch.Tensor] = {}
    for k in keys:
        ref = states[0][k]
        for st in states[1:]:
            if k not in st:
                raise ValueError("average_states：客户端状态缺键 %r" % k)
            if tuple(st[k].shape) != tuple(ref.shape):
                raise ValueError("average_states：%s 形状不一致 %s vs %s"
                                 % (k, tuple(st[k].shape), tuple(ref.shape)))
        if ref.is_floating_point():
            acc = None
            for st, w in zip(states, ws):
                term = st[k].detach().to(torch.float32) * float(w)
                acc = term if acc is None else acc + term
            out[k] = acc.to(dtype=ref.dtype)
        else:
            out[k] = ref.detach().clone()
    return out


class Server:
    def __init__(self, cfg: dict, device: str = "cpu", args=None):
        self.cfg = cfg
        self.device = device
        self.args = args or origapi.build_args()
        self.model: nn.Module = origapi.build_model().to(device)
        self.state: Dict[str, torch.Tensor] = E.state_from_model(self.model)
        self.history: List[dict] = []

    # ------------------------------------------------------------ 基础
    def refresh_state(self) -> Dict[str, torch.Tensor]:
        self.state = E.state_from_model(self.model)
        return self.state

    def load_state(self, state: Dict[str, torch.Tensor]) -> None:
        """载入权重并把 `state` **引用**记为当前状态（不再整模型拷一遍）。

        原来这里在 load 之后又调 `state_from_model()`，等于每次载入都把 27M 参数
        **重新拷贝一份到 CPU**——联邦循环里"每客户端训完回滚到基线"每轮要调 5 次，
        一轮就是 5 × 270 MB 的白拷。主机内存只有 8 GB 的机器上，这就是把进程
        推到 OOM 的元凶之一（内核日志里 anon-rss ≈ 5 GB 被杀）。

        调用约定：`state` 里的张量**只读**，调用方不要原地改它（需要改就先 clone）。
        """
        self.model.load_state_dict({k: v for k, v in state.items()})
        self.state = state

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    def full_bytes(self) -> int:
        return D.model_bytes(self.model)

    # ------------------------------------------------------------ 预训练
    def pretrain(self, train_ds, val_ds=None, epochs: int = 6, batch_size: int = 8,
                 sampler=None, decay_step: int = 1, lr_strategy: Sequence[float] = None,
                 loss_scope: str = "batch", num_workers: int = 0,
                 select_by: str = "bce_bal", val_tampered=None,
                 save_path: str = "", save_every: int = 0,
                 verbose: bool = True) -> List[dict]:
        """服务端独有数据上的常规单机训练（就是原 recipe，只是数据集换了）。"""
        strategy = list(lr_strategy or [2e-4])
        self.model.to(self.device)
        opt = torch.optim.Adam([p for p in self.model.parameters() if p.requires_grad],
                               lr=strategy[0])

        best_state, best_key, best_ep = None, None, -1
        # 阈值扫描：只扫选模用的那一份（val_tampered），代价是多算 19 次逐位比较，
        # 相对前向可以忽略。它的用途写在 metrics.py 的模块 docstring 里。
        sweep = bool(C.get(self.cfg, "server_pretrain.sweep_thr", False))
        thr_keys = ("thr_best", "iou_fg_best", "precision_best", "recall_best",
                    "pred_frac_best", "iou_gain_from_thr", "iou_curve")
        # 训练集拟合探针：固定抽一份**训练集内部**的子集，每 epoch 量一次。
        # 为什么必须有：history 里的其它指标全部来自验证集，"验证 IoU 0.18"读不出
        # "模型连训练集都没拟合"还是"拟合了但泛化不了"——这两件事的处方正好相反
        # （前者要加容量/步数，后者要正则/加数据）。canary_t200 就是在这点上判错的：
        # 只有验证曲线，最后只能靠一次全量 dump 反推，而 dump 已经是几十小时后的事。
        train_probe = None
        _tp = int(C.get(self.cfg, "server_pretrain.train_probe", 0) or 0)
        if _tp > 0:
            train_probe = _make_probe(train_ds, _tp)
            if verbose:
                print("[pretrain] 训练集拟合探针：固定 %d 张（增强关），每 epoch 量一次"
                      % len(train_probe), flush=True)
        # 选模键若是训练集指标，先说清代价 —— 否则跑完只会看到"存了第 X 轮"，
        # 没人会注意到 X 是"背得最熟"而不是"泛化最好"的那一轮。
        if verbose and str(select_by).startswith("tr_"):
            print("[pretrain] ⚠ 选模键 %s 是**训练集**指标：存下来的会是\"背得最熟\"那轮。"
                  "跑完请用 `fed_tools/grid_report.py runs_fed/<tag>` 对比 iou_fg_t 的峰值轮，"
                  "两者差得远就把 select_by 改成 iou_fg_t 重跑选模。" % select_by, flush=True)
        for ep in range(int(epochs)):
            rec = E.local_train(self.model, train_ds, baseline_state=None, epochs=1,
                                lr_strategy=strategy, decay_step=int(decay_step),
                                batch_size=batch_size, num_workers=num_workers, device=self.device,
                                loss_scope=loss_scope, epoch_offset=ep, sampler=sampler,
                                verbose=False, tag="pretrain", optimizer=opt,
                                lambda_dice=float(C.get(self.cfg, "recipe.lambda_dice", 0.0) or 0.0),
                                dice_mode=str(C.get(self.cfg, "recipe.dice_mode", "pooled")))
            cur_lr = None
            _h = (rec or {}).get("history") or []
            if _h:
                cur_lr = _h[-1].get("lr")
            m = {"bce": float("nan"), "bce_bal": float("nan"), "miou": float("nan"),
                 "f1": float("nan"), "acc": float("nan")}
            if val_ds is not None and len(val_ds) > 0:
                m = M.evaluate(self.model, val_ds, device=self.device, batch_size=batch_size,
                               num_workers=num_workers,
                               logit_threshold=bool(C.get(self.cfg, "eval.logit_threshold")),
                               with_img_metrics=False)
            # 只留带掩膜那部分再测一遍，得到 *_t。像素指标是池化的，真图只贡献 FP，
            # 混合验证集上的 IoU 会被真图的误报直接稀释（31% 真图 + 10% 误报，
            # 0.90 会掉到 0.51）。*_t 才是和"篡改图上测试"这种常规口径可比的数。
            if val_tampered is not None and len(val_tampered) > 0:
                mt = M.evaluate(self.model, val_tampered, device=self.device,
                                batch_size=batch_size, num_workers=num_workers,
                                logit_threshold=bool(C.get(self.cfg, "eval.logit_threshold")),
                                with_img_metrics=True, sweep_thr=sweep)
                for _k in ("miou", "iou_fg", "precision", "recall", "f1", "img_auc"):
                    if _k in mt:
                        m[_k + "_t"] = mt[_k]
                for _k in thr_keys:
                    if _k in mt:
                        m[_k + "_t"] = mt[_k]
            # 训练集拟合度：单独量。**它会不会参与选模，取决于 select_by**：
            #   · select_by 非 tr_* → 它只是诊断量（"模型能不能记住见过的东西"）；
            #   · select_by = tr_*  → 它直接决定存哪一轮，于是存下来的是"背得最熟"那轮，
            #     不保证泛化最好。旧线就栽在这里：gate.json 记着存的是 ep59（tr_iou_fg 0.22），
            #     而峰值在 ep394（0.86）—— 起点选错，后面整个 FL 都白跑。
            if train_probe is not None:
                mtp = M.evaluate(self.model, train_probe, device=self.device,
                                 batch_size=batch_size, num_workers=num_workers,
                                 with_img_metrics=False)
                for _k in ("bce_bal", "iou_fg", "acc", "acc_null", "kappa",
                           "pred_frac", "gt_frac"):
                    if _k in mtp:
                        m["tr_" + _k] = mtp[_k]
            key = _score_tuple(m, select_by)
            # /4 门控分支的当前状态（只有 head_edge 打开时才有）。
            # 必须记：`--head-edge` 的 A/B 若最后 g0 停在 0.5 且 |w|≈0，说明这条分支
            # 等效于"p 与 f1 固定等权平均"，门控本身没参与学习 —— 那时结论是
            # "残差混合有用"，不是"门控有用"，两者写进论文的说法完全不同。
            _gv, _gw = gate_stats(self.model)
            self.history.append({"epoch": ep, "lr": cur_lr,
                                 "bce": m.get("bce"), "bce_bal": m.get("bce_bal"),
                                 "miou": m.get("miou"), "f1": m.get("f1"), "acc": m.get("acc"),
                                 # acc 单看会骗人：正像素少的域上"全报背景"就有 0.9x。
                                 # acc_null = 同数据集上的空预测准确率，kappa = 扣掉先验后的增益。
                                 # 报数字时 acc 必须带上这两个，否则会和原 train.py 的
                                 # current_score 一样把"退化"读成"还行"。
                                 "acc_null": m.get("acc_null"), "kappa": m.get("kappa"),
                                 "gt_frac": m.get("gt_frac"), "pred_frac": m.get("pred_frac"),
                                 # 前景 IoU / recall / AUC 必须与 miou 一起记。miou 是两个类的
                                 # 均值，全预测背景时仍有 ~0.45，"什么都没学到"会被看成"还行"；
                                 # 纯真图验证集上 iou_fg 更恒为 0，miou 的上限只有 0.5。
                                 # mainA 的 6 个 epoch 就是只盯 miou/bce_bal 才看错的。
                                 "iou_fg": m.get("iou_fg"), "precision": m.get("precision"),
                                 "recall": m.get("recall"), "img_auc": m.get("img_auc"),
                                 # 只在篡改图上测的那一份（不含真图）：
                                 "miou_t": m.get("miou_t"), "iou_fg_t": m.get("iou_fg_t"),
                                 "precision_t": m.get("precision_t"),
                                 "recall_t": m.get("recall_t"),
                                 "img_auc_t": m.get("img_auc_t"),
                                 # 扫阈值那一组：iou_fg_best_t 是能力上限，
                                 # iou_gain_from_thr_t 大就说明 0.5 这个判决点站不住，
                                 # 该改的是阈值而不是继续加 epoch。
                                 "thr_best_t": m.get("thr_best_t"),
                                 "iou_fg_best_t": m.get("iou_fg_best_t"),
                                 "precision_best_t": m.get("precision_best_t"),
                                 "recall_best_t": m.get("recall_best_t"),
                                 "pred_frac_best_t": m.get("pred_frac_best_t"),
                                 "iou_gain_from_thr_t": m.get("iou_gain_from_thr_t"),
                                 "iou_curve_t": m.get("iou_curve_t"),
                                 # 训练集固定子集上的拟合度（train_probe>0 时才有）
                                 "tr_bce_bal": m.get("tr_bce_bal"),
                                 "tr_iou_fg": m.get("tr_iou_fg"),
                                 "tr_acc": m.get("tr_acc"),
                                 "tr_acc_null": m.get("tr_acc_null"),
                                 "tr_kappa": m.get("tr_kappa"),
                                 "tr_pred_frac": m.get("tr_pred_frac"),
                                 "tr_gt_frac": m.get("tr_gt_frac"),
                                 # /4 门控分支的 g0 = sigmoid(b) 与 |w|（None = 该 run 没开 head_edge）
                                 "gate_g": _gv, "gate_w": _gw,
                                 "n_img_nopos": m.get("n_img_nopos"), "key": list(key)})
            if best_key is None or key > best_key:
                best_key, best_ep = key, ep
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            # 最优权重定期落盘：pretrain 只在"全部跑完"时存 pretrain.pth，
            # 中途想诊断（例如 IoU 停在 0.15 想看是不是阈值问题）就没有权重可用。
            if save_path and save_every and (ep + 1) % int(save_every) == 0:
                _st = best_state if best_state is not None else E.state_from_model(self.model)
                origapi.save_checkpoint(_st, save_path)
                print("[pretrain] 当前最优（epoch %d, %s=%.4f）已存：%s"
                      % (best_ep + 1, select_by, _nan(best_key[0] if isinstance(best_key, tuple)
                                                      else best_key), save_path), flush=True)
            if verbose:
                # 一行里同时给出「部署口径 IoU@0.5」和「扫阈值上限」，否则
                # "IoU 0.18" 会被读成"模型学不会"，而它其实常常只是判决点错位。
                _b = m.get("iou_fg_best_t")
                _t = m.get("thr_best_t")
                _gt = m.get("gt_frac")
                _pf = m.get("pred_frac")
                _cov = _fx((_pf / _gt) if (_gt and _pf == _pf and _gt > 0) else None)
                _best = ("[@%.2f→%.3f]" % (_t, _b)) if (_b == _b and _b is not None) else ""
                # 训练集拟合度单独一段：和验证指标并排看，"记不住"和"记太熟"一眼能分。
                _trv = m.get("tr_iou_fg")
                _trgt = m.get("tr_gt_frac")
                _trpf = m.get("tr_pred_frac")
                _trcov = _fx((_trpf / _trgt)
                             if (_trgt and _trpf is not None and _trpf == _trpf
                                 and _trgt > 0) else None)
                if ep == 0:
                    print(LEGEND, flush=True)
                _lr_s = ("lr%.1e" % cur_lr) if cur_lr else "lr —"
                _g_s = (" | 门控 g0=%.3f |w|=%.3f" % (_gv, _gw)) if _gv is not None else ""
                print("[pretrain] ep%-4d %-9s | 训练集 IoU %s cov %s | "
                      "留出集 IoU %s %s cov %s bce_bal %s AUC %s | "
                      "像素acc %s(全背景 %s, κ %s) | mIoU2类 %s(含背景)%s | 选模键 %s%s"
                      % (ep + 1, _lr_s, _f3(_trv), _trcov,
                         _f3(m.get("iou_fg_t")), _best, _cov,
                         _f3(m.get("bce_bal")), _f3(m.get("img_auc_t")),
                         _f3(m.get("acc")), _f3(m.get("acc_null")), _f3(m.get("kappa")),
                         _f3(m.get("miou")), _g_s, select_by,
                         "  ←最优" if best_ep == ep else ""), flush=True)

        if best_state is not None:
            self.load_state(best_state)
        if verbose and best_ep >= 0:
            print("[pretrain] 按 %s 选中第 %d 个 epoch 的权重" % (select_by, best_ep + 1), flush=True)
            _bh = self.history[best_ep] if best_ep < len(self.history) else {}
            _t = _bh.get("thr_best_t")
            if _t is not None and _t == _t:
                print("[pretrain] 最优轮的判决点：sigmoid>0.5 → IoU_fg %.4f；"
                      "sigmoid>%.2f → IoU_fg %.4f（+%.4f）"
                      % (_nan(_bh.get("iou_fg_t")), float(_t),
                         _nan(_bh.get("iou_fg_best_t")),
                         _nan(_bh.get("iou_gain_from_thr_t"))), flush=True)
                # 摆幅过大就是在提醒：0.5 这个阈值不是这份损失训练出来的最优点。
                if (_bh.get("iou_gain_from_thr_t") or 0.0) > 0.03:
                    print("[pretrain] !! 阈值摆幅 >0.03：下游评估/准入要么带上 "
                          "`thr_best`，要么改用与阈值无关的判据（soft_dice / img_auc_soft）。"
                          "继续加 epoch 不会改善这一点。", flush=True)
        return self.history

    # ------------------------------------------------------------ 打分
    def score(self, dataset, batch_size: int = 4, num_workers: int = 0,
              logit_threshold: bool = False, with_img_metrics: bool = True) -> Dict[str, float]:
        return M.evaluate(self.model, dataset, device=self.device, batch_size=batch_size,
                          num_workers=num_workers, logit_threshold=logit_threshold,
                          with_img_metrics=with_img_metrics)

    def score_value(self, dataset, metric: str = "bce", **kw) -> float:
        return score_from_metrics(self.score(dataset, **kw), metric)

    # ------------------------------------------------------------ 注入
    def commit(self, baseline_state: Dict[str, torch.Tensor], payloads: List[dict],
               alpha: float) -> dict:
        """把本轮**已接受**的载荷合并到基线上：W ← W_base + α·agg(ΔW)。

        判定阶段每份载荷都是独立地在干净基线上试的（见 admit），所以这里可以
        合并，结果与客户端顺序无关。

        `delta.agg` 决定怎么合并（默认 sum = 旧行为，逐位不变）：
          sum  —— W += α·ΣΔW；k 份就是 k× 被验证过的步长
          mean —— W += α·(ΣΔW)/n_c，按通道计数平均；步长与 k 不再挂钩
        `delta.commit_clip` > 0 时再套一层 per-tensor trust region（只缩不放）。
        """
        self.load_state(baseline_state)
        mode = str(C.get(self.cfg, "delta.agg", "sum") or "sum").lower()
        clip = float(C.get(self.cfg, "delta.commit_clip", 0.0) or 0.0)
        info = D.apply_payloads(self.model, payloads, alpha=alpha, mode=mode, clip_rel=clip)
        self.refresh_state()
        info["agg"] = mode
        info["clip_rel"] = clip
        return info

    def commit_fedavg(self, client_states: List[Dict[str, torch.Tensor]],
                      weights: Optional[Sequence[float]] = None) -> dict:
        """标准 FedAvg 对照：客户端整模型加权平均后直接加载（无准入、无 Δ 注入）。

        和 `commit` 的区别只在协议：这里每一份客户端权重都是"本地训完的整模型"，
        服务端不做筛选、不按通道裁减，也不存在 α·Δ 的注入步长。
        """
        if not client_states:
            raise ValueError("commit_fedavg：没有客户端状态")
        state = average_states(client_states, weights)
        ws = [1.0] * len(client_states) if weights is None else [float(w) for w in weights]
        tot = float(sum(ws)) or 1.0
        self.load_state(state)
        return {"n_clients": len(client_states),
                "weights": [w / tot for w in ws],
                "agg": "fedavg"}

    # ------------------------------------------------------------ 存取
    def save(self, path: str, meta: Optional[dict] = None) -> str:
        state = self.state or self.refresh_state()
        origapi.save_checkpoint(state, path, dp_path=path.replace(".pth", "_dp.pth"))
        if meta is not None:
            dump_json(path.replace(".pth", "_meta.json"), dict(meta, saved_at=now()))
        return path

    def load(self, path: str) -> None:
        self.state = origapi.load_checkpoint(self.model, path, map_location=self.device)
        self.state = E.state_from_model(self.model)

    def export_official(self, ckpt_dir: str, name: str = "Convnext") -> Dict[str, str]:
        """导出成原 `test_Convnext_HR.py` 期望的位置/格式。

        这样"联邦训练完 → `python test_Convnext_HR.py`"就能直接跑，不需要改
        原测试脚本一行。DataParallel 前缀版也一起写。
        """
        state = self.state or self.refresh_state()
        p = os.path.join(ckpt_dir, "%s.pth" % name)
        origapi.save_checkpoint(state, p, dp_path=os.path.join(ckpt_dir, "%s_dp.pth" % name))
        return {"state_dict": p,
                "dp_state_dict": os.path.join(ckpt_dir, "%s_dp.pth" % name)}
