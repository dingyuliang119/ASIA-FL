"""阈值重标定 + mIoU 重算：只读权重的后处理工具，不训练、不改训练代码。

为什么需要它
------------
注入 ΔW 之后，模型的 `pred_frac`（预测正例占比）会整体上移（8 轮那次 5/5 域
+0.03~0.05）。于是"排序/软重叠在变好、0.5 切点下的 mIoU 却在变差"同时成立：
  - 阈值无关口径（img_auc / soft_dice / bce_bal）↑
  - 阈值型口径（mIoU / acc，切点钉在 0.5）↓
这不是模型退化，是**工作点漂移**。修法不是重训，而是把切点跟着概率分布挪回去。

做法（一次前向出整条曲线）
--------------------------
把每个像素的 sigmoid 概率分箱（默认 1e-4 一档），正/负像素各一套直方图。
任意阈值 t 的 TP/FP/TN/FN 都是直方图的**后缀和**，因此整条 mIoU(t) 曲线
和只算一个点一样贵 —— 扫描 90 个阈值 ≈ 一次评估。

口径（谁选、谁报）
------------------
  - **选阈值**：`admit` 分片（训练不碰；但它参与过准入判定，属"弱泄漏"，
    论文里要写明"阈值在准入集上选、在测试集上报"）。
  - **报结果**：`test` 分片（全程不参与训练与准入）。
  - 另给"全程在 test 上选阈值"的 oracle 行，只用于说明上限，**不能当结果报**。

两个必须处理的模型特性（都不是本工具引入的）
--------------------------------------------
1. **首个前向会改权重**：`network/convnext.py::BayarConv2d.forward` 里的
   `bayarConstraint()` 直接改写 `self.kernel.data`（permute + 按列和归一化），
   是"前向带副作用"。于是加载权重后的**第 1 个 pass 与之后所有 pass 不同**：
   实测同一份权重 mIoU 0.4485 → 0.4685（差 0.02，比要研究的效应还大）。
   → 本工具固定**丢弃 1 个预热 pass**，并把它单独报出来（`冷启动` 列），
     顺便可以判断 `summary.json` 里的数是不是冷启动跑出来的。
2. **解码器带随机性**：`network/hamburger.py` 的 `rand_init=True` 让 NMF 分解
   每次前向重抽基向量 → 同一份权重、同一批图，单次评估也有 σ≈0.002 的抖动。
   → 本工具默认重复 `--repeats 3` 次，报 **均值±标准差**，并用 `Δ/σ` 标注
     这个提升是否盖过噪声（<2σ 的 Δ 不要当结论）。

自检（很重要）
--------------
本工具在 t=0.5 处算出的 mIoU 应落在 `summary.json["eval"]` 的 **3σ 之内**
（同一权重、同一测试集）。超出就说明要么权重不是同一份，要么 summary 那次
是冷启动 pass，要么 `eval.logit_threshold` 口径不同。

用法
----
    python fed_tools/recal_thr.py --tag mainA              # 读 runs_fed/mainA/global.pth
    python fed_tools/recal_thr.py --tag mainA --csv        # 额外导出阈值-指标曲线
    python fed_tools/recal_thr.py --tag mainA --repeats 5  # 噪声底大就多采样
    python fed_tools/recal_thr.py --ckpt 某处/global.pth --summary 某处/summary.json
    python fed_tools/recal_thr.py --tag main --select-split test   # 只做上限诊断

分箱量化误差 ≤1e-4（BINS=10000），对应的 mIoU 偏差 <1e-4，远小于 0.01 量级的效应。
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed import config as C
from fed import data as DATA
from fed import origapi
from fed.server import Server
from fed.utils import dump_json, f, hr, load_json, table

BINS = 10000          # 直方图分箱：分辨率 1e-4。1 万档 / 65k 像素，内存可忽略。
GRID = (0.05, 0.95, 0.01)


# --------------------------------------------------------------------- 直方图
@torch.no_grad()
def collect(model, dataset, device="cpu", batch_size: int = 4, num_workers: int = 0,
            bins: int = BINS, logit_threshold: bool = False):
    """一次前向，把正/负像素的概率分箱累计。

    返回 (pos, neg, n_img)：pos/neg 是长度 bins+1 的计数数组，
    下标 i 表示概率落在 [i/bins, (i+1)/bins)；p==1 落进最后一档。

    ⚠️ 这一次前向会**改写** Bayar 卷积核（见模块 docstring 第 1 条），
    所以第一次调用必须当预热丢弃，不要拿来出数字。
    """
    was_training = model.training
    model.eval()
    model.to(device)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=False, drop_last=False)

    pos = np.zeros(bins + 1, np.int64)
    neg = np.zeros(bins + 1, np.int64)
    n_img = 0
    for x, masks, _cls in loader:
        x = x.to(device)
        gt = masks[0].to(device).float()
        out = model(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        if out.dim() == 4:
            out = out.squeeze(1)
        if out.shape[-2:] != gt.shape[-2:]:
            out = F.interpolate(out.unsqueeze(1), size=gt.shape[-2:],
                                mode="bilinear", align_corners=True).squeeze(1)

        # 与训练/评估完全同一套判定：logit_threshold=True 时是 logits>0.5（原脚本口径），
        # 否则 sigmoid>0.5。直方图必须在同一语义下建，否则 @0.5 对不上 summary。
        prob = out.float() if logit_threshold else torch.sigmoid(out.float())
        idx = (prob.reshape(-1) * bins).clamp_(0, bins).long()
        g = (gt > 0.5).reshape(-1)
        b = idx.cpu().numpy()
        gm = g.cpu().numpy()
        pos += np.bincount(b[gm], minlength=bins + 1)
        neg += np.bincount(b[~gm], minlength=bins + 1)
        n_img += int(out.shape[0])
    if was_training:
        model.train()
    return pos, neg, n_img


def at(pos: np.ndarray, neg: np.ndarray, t: float, bins: int = BINS) -> Dict[str, float]:
    """阈值 t 处的混淆矩阵与常用指标（pred = prob > t）。"""
    k = int(round(float(t) * bins))
    tp = float(pos[k + 1:].sum())
    fp = float(neg[k + 1:].sum())
    npos = float(pos.sum())
    nneg = float(neg.sum())
    fn = npos - tp
    tn = nneg - fp
    eps = 1e-9
    iou_fg = tp / (tp + fp + fn + eps)
    iou_bg = tn / (tn + fn + fp + eps)
    n = max(1.0, npos + nneg)
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    prec0 = tn / (tn + fn + eps)
    rec0 = tn / (tn + fp + eps)
    f1_fg = 2 * prec * rec / (prec + rec + eps)
    f1_bg = 2 * prec0 * rec0 / (prec0 + rec0 + eps)
    return {"miou": 0.5 * (iou_fg + iou_bg), "iou_fg": iou_fg, "iou_bg": iou_bg,
            "acc": (tp + tn) / n, "f1": 0.5 * (f1_fg + f1_bg),
            "precision": prec, "recall": rec,
            "pred_frac": (tp + fp) / n, "gt_frac": npos / n,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def curve(pos, neg, grid, bins: int = BINS) -> Dict[str, np.ndarray]:
    """整条阈值曲线：逐点调 at()，靠后缀和所以很便宜（9 万次求和是毫秒级）。"""
    ts = np.asarray(grid, dtype=np.float64)
    keys = ("miou", "iou_fg", "acc", "f1", "precision", "recall", "pred_frac")
    out = {k: np.zeros(ts.size) for k in keys}
    for i, t in enumerate(ts):
        m = at(pos, neg, t, bins)
        for k in keys:
            out[k][i] = m[k]
    out["t"] = ts
    return out


def pick(cur: Dict[str, np.ndarray], key: str = "miou") -> Tuple[float, float]:
    """取曲线峰值。并列时取**离 0.5 最近**的那个：工作点不要为 0.001 的收益乱跳。"""
    v = np.asarray(cur[key], dtype=np.float64)
    if not np.isfinite(v).any():
        return float("nan"), float("nan")
    best = float(np.nanmax(v))
    idx = np.flatnonzero(np.isclose(v, best, atol=1e-12))
    t = float(np.asarray(cur["t"])[idx[np.argmin(np.abs(np.asarray(cur["t"])[idx] - 0.5))]])
    return t, best


def parse_grid(spec: str) -> np.ndarray:
    """"0.05:0.95:0.01" → 数组；也接受逗号列表。"""
    s = str(spec).strip()
    if ":" in s:
        a, b, st = [float(x) for x in s.split(":")]
        n = int(round((b - a) / st)) + 1
        g = a + st * np.arange(n)
    else:
        g = np.array([float(x) for x in s.replace(" ", "").split(",") if x])
    return np.round(g, 6)


def _ms(vals: List[float]) -> Tuple[float, float]:
    """均值 ± 样本标准差（重复次数=1 时 σ 记 0）。"""
    v = [x for x in vals if x == x]
    if not v:
        return float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), 0.0
    return float(np.mean(v)), float(np.std(v, ddof=1))


# --------------------------------------------------------------------- 主流程
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="阈值重标定 + mIoU 重算（只读）")
    p.add_argument("--config", default="fed_config.yaml")
    p.add_argument("--tag", default="mainA", help="读 runs_fed/<tag>/global.pth 与 summary.json")
    p.add_argument("--ckpt", default="", help="直接指定权重；留空 = runs_fed/<tag>/global.pth")
    p.add_argument("--summary", default="", help="对照用的 summary.json；留空 = runs_fed/<tag>/summary.json")
    p.add_argument("--out", default="", help="thresholds.json 落盘位置；留空 = 与权重同目录")
    p.add_argument("--select-split", default="admit", choices=["admit", "test"],
                   help="在哪个分片上选阈值。admit=可用；test=oracle，只做上限诊断")
    p.add_argument("--grid", default="%g:%g:%g" % GRID, help="阈值网格 a:b:step")
    p.add_argument("--bins", type=int, default=BINS)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3,
                   help="稳态重复次数（解码器 NMF 每次前向重抽基向量，单次评估 σ≈0.002）")
    p.add_argument("--seed", type=int, default=0, help="重复采样的起始种子")
    p.add_argument("--compare", default="",
                   help="对照权重（通常是 runs_fed/<tag>/pretrain.pth）。给了就额外算一张"
                        "\"注入前 vs 注入后\"的稳态对照表，两份都各自预热、各自选 t*")
    p.add_argument("--device", default="")
    p.add_argument("--csv", action="store_true", help="导出阈值-指标曲线 CSV")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def eval_ckpt(server, ck, doms, tag="", **kw) -> dict:
    """在 `ck` 上跑完整流程：预热 → 重复采样选阈值 → 在 test 上报。

    返回 {"per": {域: {...}}, "curves": ..., "hists": ...}。
    两份权重（注入前/注入后）各调一次，得到的数字才是可比的：都预热过、都重复过。
    """
    device = kw["device"]
    grid, bins, reps = kw["grid"], kw["bins"], kw["repeats"]
    lt, nw, bs = kw["lt"], kw["nw"], kw["batch_size"]
    select_split, seed = kw["select_split"], kw["seed"]

    origapi.load_checkpoint(server.model, ck, map_location=device)
    server.refresh_state()

    def _pass(ds):
        return collect(server.model, ds, device=device, bins=bins,
                       batch_size=bs, num_workers=nw, logit_threshold=lt)

    per, curves, hists = {}, {}, {}
    for name, d in doms.items():
        sel_ds = d.get("admit") if select_split == "admit" else d.get("test")
        if not sel_ds or len(sel_ds) == 0:
            continue

        # 预热/冷启动 pass：必须是**进程里的第一个前向**（对每份权重都是"刚 load 完"，
        # 所以对照权重也会各自吃到一次）。实测首个 pass 比稳态低约 0.02。
        pos_tc, neg_tc, n_tst = _pass(d["test"])
        cold50 = at(pos_tc, neg_tc, 0.5, bins)

        pos_s = np.zeros(bins + 1, np.int64)
        neg_s = np.zeros(bins + 1, np.int64)
        store_t: List[Tuple[np.ndarray, np.ndarray]] = []
        for i in range(reps):
            torch.manual_seed(int(seed) + i)     # NMF 每前向重抽基向量，种子决定抽哪组
            ps, ns, n_sel = _pass(sel_ds)
            pt, nt, _ = _pass(d["test"])
            pos_s += ps
            neg_s += ns
            store_t.append((pt, nt))

        cs = curve(pos_s, neg_s, grid, bins)
        t_star, best_sel = pick(cs)
        if not np.isfinite(t_star):
            continue

        m50 = [at(pt, nt, 0.5, bins) for pt, nt in store_t]
        mts = [at(pt, nt, t_star, bins) for pt, nt in store_t]
        v50, s50 = _ms([m["miou"] for m in m50])
        vts, sts = _ms([m["miou"] for m in mts])
        p50, _ = _ms([m["pred_frac"] for m in m50])
        pts, _ = _ms([m["pred_frac"] for m in mts])

        ct = curve(sum(p for p, _ in store_t), sum(n for _, n in store_t), grid, bins)
        t_or, best_or = pick(ct)

        per[name] = {
            "n_select": int(n_sel), "n_test": int(n_tst), "repeats": reps,
            "t_star": round(t_star, 4), "miou_sel_at_t": round(best_sel, 6),
            "miou_test_at_0.5": round(v50, 6), "miou_test_at_0.5_std": round(s50, 6),
            "miou_test_at_t": round(vts, 6), "miou_test_at_t_std": round(sts, 6),
            "delta_miou": round(vts - v50, 6),
            "delta_over_sigma": (round((vts - v50) / max(1e-9, s50), 2) if s50 else None),
            "pred_frac_0.5": round(p50, 6), "pred_frac_t": round(pts, 6),
            "acc_0.5": round(_ms([m["acc"] for m in m50])[0], 6),
            "acc_t": round(_ms([m["acc"] for m in mts])[0], 6),
            "f1_0.5": round(_ms([m["f1"] for m in m50])[0], 6),
            "f1_t": round(_ms([m["f1"] for m in mts])[0], 6),
            "gt_frac": round(m50[0]["gt_frac"], 6),
            "cold_pass_miou_at_0.5": round(cold50["miou"], 6),
            "cold_delta": round(cold50["miou"] - v50, 6),
            "t_oracle_test": round(t_or, 4), "miou_test_oracle": round(best_or, 6),
        }
        curves[name] = {"t": cs["t"].tolist(), "miou_sel": cs["miou"].tolist(),
                        "miou_test": ct["miou"].tolist(), "f1_sel": cs["f1"].tolist(),
                        "acc_sel": cs["acc"].tolist(),
                        "pred_frac_sel": cs["pred_frac"].tolist()}
        hists[name] = store_t
        print("[%s] %-9s 选 %4d / 测 %4d 张｜t*=%.2f｜test mIoU %.4f±%.4f → %.4f±%.4f"
              "（%+.4f，%s）｜冷启动 %.4f（%+.4f）"
              % (tag or "域", name, n_sel, n_tst, t_star, v50, s50, vts, sts, vts - v50,
                 ("%.1fσ" % ((vts - v50) / s50)) if s50 else "σ=0",
                 cold50["miou"], cold50["miou"] - v50), flush=True)
    return {"per": per, "curves": curves, "hists": hists, "ckpt": ck}


def _print_table(per: Dict[str, dict], names: List[str], title: str, reps: int) -> None:
    hr(title)
    rows = []
    for n in names:
        r = per[n]
        rows.append([n, "%d/%d" % (r["n_select"], r["n_test"]), f(r["t_star"], 2),
                     "%.4f±%.4f" % (r["miou_test_at_0.5"], r["miou_test_at_0.5_std"]),
                     "%.4f±%.4f" % (r["miou_test_at_t"], r["miou_test_at_t_std"]),
                     "%+.4f" % r["delta_miou"],
                     ("%.1fσ" % r["delta_over_sigma"]) if r["delta_over_sigma"] else "-",
                     "%+.4f" % r["cold_delta"],
                     "%.3f→%.3f" % (r["pred_frac_0.5"], r["pred_frac_t"]),
                     f(r["gt_frac"], 3), f(r["miou_test_oracle"], 4)])
    print("\n".join(table(
        ["业务线", "选/测", "t*", "mIoU@0.50", "mIoU@t*", "Δ", "Δ/σ", "冷启动Δ",
         "pred_frac", "gt_frac", "oracle"], rows,
        rights=[False, True, True, True, True, True, True, True, True, True, True])))


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = C.load_config(args.config)
    device = origapi.pick_device(args.device or None)
    img = int(C.get(cfg, "model.img_size", 256))
    nw = int(C.get(cfg, "recipe.num_workers", 0) or 0)
    bins = int(args.bins)
    reps = max(1, int(args.repeats))

    # 目录解析必须和 fed_train.run_dir() 一致：先按 project.run_root（默认 runs_fed，
    # 但 smoke/临时配置会把它指到别处），再拼 tag。
    run_dir = os.path.join(C.resolve(C.get(cfg, "project.run_root")), args.tag)
    ck = args.ckpt or os.path.join(run_dir, "global.pth")
    sp = args.summary or os.path.join(run_dir, "summary.json")
    if not os.path.isfile(ck):
        print("[错误] 权重不存在：%s" % ck)
        return 2

    print("[设定] 权重 %s" % ck)
    print("[设定] 设备 %s｜图 %d｜选阈值用 %s 分片｜阈值网格 %s｜重复 %d 次（每份权重各丢 1 个预热 pass）"
          % (device, img, args.select_split, args.grid, reps))
    if args.select_split == "test":
        print("[设定] !! 在 test 上选阈值 = oracle 上限诊断，结果**不能当论文数字**")

    grid = parse_grid(args.grid)
    doms = DATA.build_domains(cfg, img, limit=int(C.get(cfg, "data.limit", 0) or 0),
                              verbose=not args.quiet)
    if not doms:
        print("[错误] 没装配起任何业务线")
        return 2

    args_obj = origapi.build_args(crop_size=[img, img],
                                  train_bs=int(C.get(cfg, "recipe.batch_size")),
                                  num_epochs=int(C.get(cfg, "recipe.num_epochs")))
    server = Server(cfg, device=str(device), args=args_obj)
    lt = bool(C.get(cfg, "eval.logit_threshold"))
    ref = (load_json(sp, {}) or {}).get("eval") or {}
    if ref:
        print("[设定] 对照 %s（用于校验 @0.5 是否与训练时口径一致）" % sp)

    kw = dict(device=device, grid=grid, bins=bins, repeats=reps, lt=lt, nw=nw,
              batch_size=args.batch_size, select_split=args.select_split, seed=int(args.seed))

    res = eval_ckpt(server, ck, doms, tag="注入后", **kw)
    if not res["per"]:
        print("[错误] 没有任何域产出结果")
        return 2
    names = list(res["per"])
    per = res["per"]

    # ---------------------------------------------------------------- 对照：注入前
    res0 = None
    if args.compare:
        if not os.path.isfile(args.compare):
            print("[警告] 对照权重不存在：%s，跳过对照表" % args.compare)
        else:
            print("\n[对照] 另一份权重 %s" % args.compare)
            res0 = eval_ckpt(server, args.compare, doms, tag="注入前", **kw)

    # ---------------------------------------------------------------- 全局单阈值
    # 论文里只有一个工作点更好写：取"各域 mIoU(t) 宏平均"的峰值（不是像素加权，
    # 否则大域把小域的曲线压平，columbia/DSO 的偏好会被吞掉）。
    macro = np.mean([np.asarray(res["curves"][n]["miou_sel"]) for n in names], axis=0)
    t_glob, _ = pick({"t": grid, "miou": macro}, "miou")
    glob_miou, glob_pred = [], []
    for n in names:
        ms = [at(pt, nt, t_glob, bins) for pt, nt in res["hists"][n]]
        glob_miou.append(_ms([m["miou"] for m in ms])[0])
        glob_pred.append(_ms([m["pred_frac"] for m in ms])[0])

    # ---------------------------------------------------------------- 出表
    _print_table(per, names, "阈值重标定结果（选：%s 分片｜报：test 分片，%d 次重复）"
                 % (args.select_split, reps), reps)

    avg0 = float(np.mean([per[n]["miou_test_at_0.5"] for n in names]))
    avgt = float(np.mean([per[n]["miou_test_at_t"] for n in names]))
    avgg = float(np.mean(glob_miou))
    avgo = float(np.mean([per[n]["miou_test_oracle"] for n in names]))
    print("\n[汇总] 平均 mIoU：@0.50 %.4f → 逐域 t* %.4f（%+.4f）｜全局 t=%.2f：%.4f（%+.4f）"
          % (avg0, avgt, avgt - avg0, t_glob, avgg, avgg - avg0))
    print("[汇总] 测试集上逐域挑阈值的 oracle 上限 %.4f（%+.4f）—— 只说明还有多少余量，不能当结果报"
          % (avgo, avgo - avg0))
    print("[汇总] 全局单阈值 %s：%s"
          % (f(t_glob, 2), "、".join("%s %.4f" % (n, m) for n, m in zip(names, glob_miou))))
    _s = float(np.mean([per[n]["miou_test_at_0.5_std"] for n in names]))
    print("[汇总] 噪声底：%d 次重复的 mIoU 标准差均值 %.4f → |Δ| < 2σ(%.4f) 的域不能当\"提升\"写"
          % (reps, _s, 2 * _s))

    # ---------------------------------------------------------------- 注入前后对照
    cmp_rows = []
    if res0 and res0["per"]:
        names0 = [n for n in names if n in res0["per"]]
        hr("注入前 vs 注入后（两边都预热过、都 %d 次重复，可在论文里直接对比）" % reps)
        for n in names0:
            a, b = res0["per"][n], per[n]
            d50 = b["miou_test_at_0.5"] - a["miou_test_at_0.5"]
            sd = max(1e-9, (a["miou_test_at_0.5_std"] ** 2 + b["miou_test_at_0.5_std"] ** 2) ** 0.5)
            dt = b["miou_test_at_t"] - a["miou_test_at_t"]
            cmp_rows.append([n,
                             "%.4f±%.4f" % (a["miou_test_at_0.5"], a["miou_test_at_0.5_std"]),
                             "%.4f±%.4f" % (b["miou_test_at_0.5"], b["miou_test_at_0.5_std"]),
                             "%+.4f" % d50, "%.1fσ" % (d50 / sd),
                             f(a["t_star"], 2), f(b["t_star"], 2),
                             "%+.4f" % dt,
                             "%.3f→%.3f" % (a["pred_frac_0.5"], b["pred_frac_0.5"])])
        print("\n".join(table(
            ["业务线", "注入前@0.50", "注入后@0.50", "Δ@0.50", "Δ/σ",
             "t*前", "t*后", "Δ@t*", "pred_frac"], cmp_rows,
            rights=[False, True, True, True, True, True, True, True, True])))
        m0 = float(np.mean([res0["per"][n]["miou_test_at_0.5"] for n in names0]))
        m1 = float(np.mean([per[n]["miou_test_at_0.5"] for n in names0]))
        t0 = float(np.mean([res0["per"][n]["miou_test_at_t"] for n in names0]))
        t1 = float(np.mean([per[n]["miou_test_at_t"] for n in names0]))
        print("\n[对照] 五域平均：@0.50 %.4f → %.4f（%+.4f）｜@各自 t* %.4f → %.4f（%+.4f）"
              % (m0, m1, m1 - m0, t0, t1, t1 - t0))
        bad = [r[0] for r in cmp_rows if float(r[3]) < 0]
        if bad:
            print("[对照] 注入后 @0.50 变差的域：%s —— 先看 t* 列：若重标定后转正，"
                  "就是工作点漂移；若仍为负，才是真的负迁移。" % "、".join(bad))

    # ---------------------------------------------------------------- 一致性自检
    if ref:
        bad, cold = [], []
        for n in names:
            r = per[n]
            rv = (round(float(ref[n]["miou"]), 6) if n in ref and "miou" in ref[n] else None)
            per[n]["ref_miou_at_0.5"] = rv
            if rv is None:
                continue
            tol = max(2e-3, 3 * r["miou_test_at_0.5_std"])
            if abs(rv - r["miou_test_at_0.5"]) > tol:
                (cold if abs(rv - r["cold_pass_miou_at_0.5"]) <= tol else bad).append(n)
        if bad:
            print("[校验] !! 与 summary.json 不一致（超出 3σ）：%s"
                  % "、".join("%s(本工具 %.4f±%.4f vs 记录 %.4f)"
                             % (n, per[n]["miou_test_at_0.5"], per[n]["miou_test_at_0.5_std"],
                                per[n]["ref_miou_at_0.5"]) for n in bad))
            print("[校验]    先查权重是否同一份、`eval.logit_threshold` 是否一致；"
                  "不一致时本表所有数字都不可信。")
        elif cold:
            print("[校验] %s 的记录值 ≈ **冷启动 pass**（进程内第 1 次前向，Bayar 核未归一化）：%s"
                  % ("、".join(cold),
                     "、".join("%s 记录 %.4f ≈ 冷启动 %.4f"
                              % (n, per[n]["ref_miou_at_0.5"], per[n]["cold_pass_miou_at_0.5"])
                              for n in cold)))
            print("[校验]    → 训练脚本里那次评估也吃了这个亏（偏低约 0.02）。"
                  "写论文的\"注入前后\"对比时，两栏都必须用本工具的稳态值，不能直接抄 summary。")
        else:
            print("[校验] @0.5 与 summary.json 在 3σ 内一致 → 前向与阈值语义没问题，"
                  "本表 Δ 全部来自切点移动。")

    # ---------------------------------------------------------------- 落盘
    out_json = args.out or os.path.join(os.path.dirname(os.path.abspath(ck)), "thresholds.json")
    dump_json(out_json, {
        "ckpt": ck, "compare_ckpt": args.compare or None,
        "summary_ref": sp if ref else None,
        "select_split": args.select_split, "grid": args.grid, "bins": bins,
        "logit_threshold": lt, "repeats": reps, "seed": int(args.seed),
        "per_domain": per,
        "per_domain_compare": (res0["per"] if res0 else None),
        "avg": {"miou_at_0.5": round(avg0, 6), "miou_at_t_star": round(avgt, 6),
                "miou_at_global_t": round(avgg, 6), "miou_oracle_test": round(avgo, 6),
                "noise_sigma": round(_s, 6)},
        "global_t": round(float(t_glob), 4),
        "global_miou": {n: round(float(m), 6) for n, m in zip(names, glob_miou)},
        "global_pred_frac": {n: round(float(m), 6) for n, m in zip(names, glob_pred)},
    })
    print("[落盘] %s" % out_json)

    if args.csv:
        out_csv = os.path.join(os.path.dirname(os.path.abspath(out_json)), "threshold_curve.csv")
        with open(out_csv, "w", encoding="utf-8-sig", newline="") as fh:
            fh.write(",".join(["ckpt", "domain", "t", "miou_sel", "miou_test",
                               "f1_sel", "acc_sel", "pred_frac_sel"]) + "\n")
            for label, rr in (("after", res), ("before", res0)):
                if not rr:
                    continue
                for n in names:
                    cv = rr["curves"].get(n)
                    if not cv:
                        continue
                    for i, t in enumerate(cv["t"]):
                        fh.write("%s,%s,%.2f,%.6f,%.6f,%.6f,%.6f,%.6f\n"
                                 % (label, n, t, cv["miou_sel"][i], cv["miou_test"][i],
                                    cv["f1_sel"][i], cv["acc_sel"][i], cv["pred_frac_sel"][i]))
        print("[落盘] %s" % out_csv)

    print("\n[怎么用] 论文主表写 mIoU@t*（t* 在准入集上选、在测试集上算），"
          "原 0.5 一栏作为对照保留；阈值无关的 img_auc/soft_dice/bce_bal 照旧报，"
          "它们不需要重标定。")
    print("[注意] 「冷启动Δ」≠0 是原始模型的特性（BayarConv 在前向里就地改 kernel）："
          "任何\"注入前后\"对比都要保证两边都跑过 ≥1 个预热 pass，否则差值里混着这 0.02。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
