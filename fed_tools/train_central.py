#!/usr/bin/env python
"""train_central.py —— 集中式（服务端池化）训练，作为联邦的对照基线。

为什么要这个脚本
----------------
`mainA` 那批结果里，`eval_zero` 是"预训练权重直接测"，但预训练只落了 1 个 epoch
（见下），所以它**不能**当基线用。真正缺的是这一格：

    同样的数据、同样的网络、同样的损失/学习率，只是**不切分、不做联邦** —— 把 5 条
    业务线的 train 分片拼在一起，一台机器上训 60 个 epoch，再在 5 个 test 分片上评估。

有了它，三档才完整：集中式 ≥ 联邦全局 ≥ 预训练零样本，而"联邦掉了多少"才有分母。

两个关键口径（都刻意做成"与联邦同源"）
--------------------------------------
① **数据**：只用 5 个客户端各自 train 分片的并集（`data.train_frac`=0.7 那份），
   **不碰** test 分片，也不碰 admit 分片。要额外加服务端独有语料（CASIA2）就显式传
   `--with-server-data`，默认不加 —— 否则分母就不干净了。

② **每样本曝光次数**：`epochs` 默认 = `rounds × local_epochs` = 60，与联邦一致。
   默认 `--sampling natural`（直接拼接后打乱）：IMD2020 占 65% 的样本量，所以它的
   曝光次数也占 65% —— 这恰好**等于**联邦里"每个客户端每轮在自己数据上跑 1 个 epoch"
   的总曝光。想改成"每域等权"（对齐 FedAvg 的等权平均）用 `--sampling balanced`，
   但那时候 IMD2020 会被欠采样 3 倍，两个口径含义不同，别混着报。

关于预训练的坑（务必先读）
--------------------------
`fed/data.py::build_pretrain` 取验证集用的是 `pairs[-n_val:]`，而 `scan_domain` 把
真图（Authentic/）**追加在 pairs 末尾** —— 于是这 5% 的验证集 100% 是真图，
`n_img_nopos` 恰好等于验证集大小。后果是 `select_by=bce_bal` 在"纯真图"上选模，
任何提高召回的方向都会让 bce 变大，**最优永远是第 1 个 epoch**：
mainA 的 pretrain.pth 实际只训了 1 个 epoch 就被选中了。

本脚本的验证集来自各域 **admit 分片**（含篡改图），并且会在第一轮评估后硬性检查
`gt_frac > 0`、`n_img_nopos < n`，不满足直接报错退出 —— 绝不允许在"没有正样本"
的验证集上选模。

用法
----
    # 0) 先花 1 分钟确认链路（CPU 也能跑）
    python fed_tools/train_central.py --smoke --tag central_smoke

    # 1) 正式跑：从预训练权重起跑，与联邦同一初始点（推荐，隔离"联邦 vs 集中"这一个变量）
    python fed_tools/train_central.py --tag mainA --init pretrain

    # 2) 绝对上界：随机初始化，什么都不继承
    python fed_tools/train_central.py --tag central_scratch --init random

    # 3) 跑完直接出"各数据集对照表"（与 mainA 的联邦/零样本/本地上限并排）
    python fed_tools/train_central.py --tag mainA --eval-only \
        --compare runs_fed/mainA/summary.json

产物
----
    runs_fed/<tag>/central.pth        最优 epoch 的权重（按验证集 f1_fg 选）
    runs_fed/<tag>/central.json       全部指标 + 训练历史（schema 见文件末尾注释）
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed import config as C
from fed import data as Da
from fed import engine as E
from fed import metrics as M
from fed import origapi
from fed import utils as U
from fed.losses import score_from_metrics

SMOKE = {
    "model.img_size": 64,
    "data.limit": 12,
    "data.min_test": 4,
    "recipe.batch_size": 4,
    "eval.batch_size": 4,
    "recipe.num_workers": 0,
}


# --------------------------------------------------------------------- 参数
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="集中式（池化数据）训练：联邦方法的对照基线")
    ap.add_argument("--config", default="fed_config.yaml")
    ap.add_argument("--tag", default="", help="输出目录 runs_fed/<tag>（默认 central_<时间>）")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true", help="小尺寸/小数据，1 分钟验链路")
    ap.add_argument("--limit", type=int, default=None, help="每个业务线最多取多少张")
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--clients", default="", help="只用这些业务线，逗号分隔")

    ap.add_argument("--epochs", type=int, default=None,
                    help="默认 rounds×local_epochs（与联邦同曝光）；给 12 就是等步数的省算力版")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="默认 recipe.batch_size（原单机 recipe）；联邦本地是 8")
    ap.add_argument("--decay-step", type=int, default=None,
                    help="学习率阶梯步长；默认 epochs//档数，让 5 档在本次预算里铺满")
    ap.add_argument("--init", default="pretrain",
                    help="pretrain = 载 runs_fed/<tag>/pretrain.pth（默认，与联邦同初始点）"
                         " | random = 不载任何权重 | <路径> = 指定 ckpt")
    ap.add_argument("--sampling", default="natural", choices=["natural", "balanced"],
                    help="natural = 拼接后打乱（与联邦同曝光）| balanced = 每域等权")
    ap.add_argument("--select-by", default="f1_fg",
                    help="验证集选模指标：f1_fg（默认）| iou_fg | img_auc | bce_bal")
    ap.add_argument("--val-every", type=int, default=2, help="每 N 个 epoch 验证一次")
    ap.add_argument("--val-max", type=int, default=0, help="验证集最多用多少张（0=全用）")
    ap.add_argument("--with-server-data", action="store_true",
                    help="把服务端独有语料（server_pretrain.sources）也拼进训练池")
    ap.add_argument("--eval-only", action="store_true", help="不训练，只评估已有 central.pth")
    ap.add_argument("--compare", default="",
                    help="给一份 fed 的 summary.json，跑完打印四档并排对照表")
    ap.add_argument("--merge-into", default="",
                    help="把结果作为 \"central\" 块写进指定的 summary.json（原地更新）")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--quiet-local", action="store_true", help="不打每 batch 的本地日志")
    return ap.parse_args(argv)


def build_cfg(args) -> dict:
    cfg = C.load_config(C.resolve(args.config))
    if args.smoke:
        for k, v in SMOKE.items():
            C.set_(cfg, k, v)
    for key, val in (("model.img_size", args.img_size), ("data.limit", args.limit),
                     ("recipe.seed", args.seed)):
        if val is not None:
            C.set_(cfg, key, val)
    return cfg


def run_dir(cfg: dict, args) -> str:
    root = C.resolve(C.get(cfg, "project.run_root"))
    tag = args.tag or time.strftime("central_%m%d_%H%M")
    d = os.path.join(root, tag)
    U.ensure_dir(d)
    return d


# --------------------------------------------------------------------- 数据池
def build_pool(domains: Dict[str, dict], cfg: dict, args) -> Tuple[object, Optional[object], List[int]]:
    """把各域 train 分片拼成一个池子。返回 (dataset, sampler, sizes)。"""
    names = list(domains.keys())
    ds_list = [domains[n]["train"] for n in names]
    sizes = [len(d) for d in ds_list]

    if args.with_server_data:
        pre_ds, pre_info = Da.build_pretrain(cfg, int(C.get(cfg, "model.img_size")), verbose=False)
        ds_list.append(pre_ds)
        sizes.append(sum(pre_info["sizes"]))
        print("[pool] 已加入服务端独有语料：%d 张（%s）"
              % (sizes[-1], "+".join(os.path.basename(s["root"]) for s in pre_info["sources"])))

    if len(ds_list) == 1:
        return ds_list[0], None, sizes
    pooled = Da.ConcatDataset(ds_list)
    if args.sampling == "balanced":
        sampler = Da.SourceMixSampler(sizes, [1.0] * len(sizes), length=sum(sizes),
                                      seed=int(C.get(cfg, "recipe.seed", 40)))
        return pooled, sampler, sizes
    return pooled, None, sizes


def build_val(domains: Dict[str, dict]):
    """验证集 = 各域 admit 分片并集（含篡改图，绝不像 pretrain 那样全是真图）。"""
    vl = [domains[n]["admit"] for n in domains if len(domains[n]["admit"]) > 0]
    if not vl:
        return None
    return Da.ConcatDataset(vl) if len(vl) > 1 else vl[0]


def val_positives(domains: Dict[str, dict]) -> Tuple[int, int]:
    """按 pairs 元数据数一遍验证集里"带掩膜"的图，不做前向（快）。"""
    tot = pos = 0
    for name, d in domains.items():
        for i in d["split"]["admit"]:
            _img, msk = d["pairs"][i]
            tot += 1
            if msk:
                pos += 1
    return pos, tot


# --------------------------------------------------------------------- 训练
def train(cfg: dict, args, domains: Dict[str, dict], out_dir: str, device, img: int) -> dict:
    seed = int(args.seed if args.seed is not None else C.get(cfg, "recipe.seed", 40))
    U.set_seed(seed)

    pooled, sampler, sizes = build_pool(domains, cfg, args)
    val_ds = build_val(domains)
    n_pos, n_val = val_positives(domains)

    epochs = int(args.epochs) if args.epochs else (
        int(C.get(cfg, "federated.rounds", 60)) * int(C.get(cfg, "federated.local_epochs", 1)))
    bs = int(args.batch_size) if args.batch_size else int(C.get(cfg, "recipe.batch_size", 24))
    lr_strategy = [float(x) for x in C.get(cfg, "recipe.lr_strategy")]
    decay_step = int(args.decay_step) if args.decay_step else max(1, epochs // max(1, len(lr_strategy)))
    loss_scope = str(C.get(cfg, "recipe.loss_scope", "batch"))
    nw = int(C.get(cfg, "recipe.num_workers", 0))

    U.hr("集中式训练（池化数据，无联邦）")
    print("设备 %s | img %d | 池子 %d 张 / %d 域 | 每 epoch 约 %d 步"
          % (device, img, len(pooled), len(sizes), max(1, len(pooled) // bs)))
    print("epochs %d | batch %d | lr 阶梯 %s | decay_step %d | 采样 %s"
          % (epochs, bs, lr_strategy, decay_step, args.sampling))
    print("验证集 %d 张（其中带掩膜 %d 张）→ 选模指标 %s"
          % (n_val, n_pos, args.select_by), flush=True)
    if n_pos == 0 or n_val == 0:
        raise SystemExit(
            "验证集里一张篡改图都没有（%d/%d）：在这个集合上选模只会选出"
            "\"什么都不预测\"的 epoch —— 这正是 mainA 预训练栽的坑。\n"
            "admit 分片不该长这样，先跑 `python fed_tools/check_data.py` 查掩膜配对。"
            % (n_pos, n_val))

    # ---- 模型与初始点
    model = origapi.build_model().to(device)
    init_from = "random"
    if args.eval_only:
        ck = os.path.join(out_dir, "central.pth")
        if not os.path.isfile(ck):
            raise SystemExit("--eval-only 需要 %s，但它不存在。先不要加 --eval-only 跑一次。" % ck)
        origapi.load_checkpoint(model, ck, map_location=device)
        init_from = ck
    else:
        cand = os.path.join(out_dir, "pretrain.pth")
        if args.init == "pretrain":
            if not os.path.isfile(cand):
                raise SystemExit("--init pretrain 需要 %s，但它不存在。\n"
                                 "要么先跑 `python fed_train.py --stage pretrain --tag %s`，"
                                 "要么用 --init random。" % (cand, args.tag or "main"))
            origapi.load_checkpoint(model, cand, map_location=device)
            init_from = cand
        elif args.init not in ("random", ""):
            if not os.path.isfile(args.init):
                raise SystemExit("--init 指定的权重不存在：%s" % args.init)
            origapi.load_checkpoint(model, args.init, map_location=device)
            init_from = args.init
    print("[init] 初始权重：%s" % init_from, flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    hist: List[dict] = []
    best_key, best_ep, best_state = None, -1, None

    if not args.eval_only:
        opt = torch_optim(model, lr_strategy[0])
        for ep in range(epochs):
            t0 = time.time()
            st = E.local_train(model, pooled, baseline_state=None, epochs=1,
                               lr_strategy=lr_strategy, decay_step=decay_step,
                               batch_size=bs, num_workers=nw, device=str(device),
                               loss_scope=loss_scope, epoch_offset=ep, sampler=sampler,
                               verbose=not args.quiet_local, tag="central", optimizer=opt)
            rec = {"epoch": ep, "sec": round(time.time() - t0, 1),
                   "lr": st["history"][-1]["lr"] if st["history"] else None,
                   "loss": st["history"][-1]["loss"] if st["history"] else None,
                   "n_nopos_batch": st["n_nopos_batch"]}

            do_val = val_ds is not None and ((ep + 1) % max(1, int(args.val_every)) == 0
                                             or ep == epochs - 1)
            if do_val:
                m = M.evaluate(model, val_ds, device=str(device),
                               batch_size=int(C.get(cfg, "eval.batch_size", 4)),
                               num_workers=nw,
                               logit_threshold=bool(C.get(cfg, "eval.logit_threshold")),
                               with_img_metrics=True,
                               max_images=int(args.val_max or 0))
                # 硬检查：验证集必须真的含有正像素，否则这个 m 没有意义
                if ep == 0:
                    if not (float(m.get("gt_frac", 0.0)) > 1e-6):
                        raise SystemExit("验证集 gt_frac=0：全是真图，选模无意义（中止）。")
                    if int(m.get("n_img_nopos", 0)) >= int(m.get("n", 0)):
                        raise SystemExit("验证集每张图都没有正像素（n_img_nopos == n）：中止。")
                key = score_from_metrics(m, args.select_by)
                rec["val"] = {k: m.get(k) for k in
                              ("acc", "miou", "iou_fg", "f1_fg", "precision", "recall",
                               "bce", "bce_bal", "img_f1", "img_auc", "img_auc_soft",
                               "pred_frac", "gt_frac", "cover_ratio", "n_img_nopos", "n")}
                rec["key"] = key
                if best_key is None or key > best_key:
                    best_key, best_ep = key, ep
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
                extra = ""
                if str(args.select_by).lower() not in ("f1_fg", "iou_fg"):
                    extra = " | iou_fg %.4f | f1_fg %.4f" % (
                        m.get("iou_fg", float("nan")), m.get("f1_fg", float("nan")))
                print("[central] epoch %d | loss %.4f | val %s %.4f%s | %.0fs%s"
                      % (ep + 1, rec["loss"] or float("nan"), args.select_by, key, extra,
                         rec["sec"], "  ← 当前最优" if best_ep == ep else ""), flush=True)
            else:
                print("[central] epoch %d | loss %.4f | %.0fs"
                      % (ep + 1, rec["loss"] or float("nan"), rec["sec"]), flush=True)
            hist.append(rec)

        if best_state is not None:
            model.load_state_dict(best_state)
            print("[central] 按 %s 选中第 %d 个 epoch 的权重" % (args.select_by, best_ep + 1),
                  flush=True)

    # ---- 存档
    state = E.state_from_model(model)
    ckpt = os.path.join(out_dir, "central.pth")
    origapi.save_checkpoint(state, ckpt, dp_path=ckpt.replace(".pth", "_dp.pth"))
    print("[central] 权重：%s" % ckpt)

    # ---- 各数据集评估
    U.hr("各数据集表现（test 分片，全程未参与训练/选模）")
    ev, rows = {}, []
    for name, d in domains.items():
        m = M.evaluate(model, d["test"], device=str(device),
                       batch_size=int(C.get(cfg, "eval.batch_size", 4)), num_workers=nw,
                       logit_threshold=bool(C.get(cfg, "eval.logit_threshold")),
                       with_img_metrics=bool(C.get(cfg, "eval.with_img_metrics", True)))
        ev[name] = m
        rows.append([name, m["n"], U.f(m["miou"]), U.f(m["iou_fg"]), U.f(m["f1_fg"]),
                     U.f(m["precision"]), U.f(m["recall"]), U.f(m.get("img_auc")),
                     U.f(m.get("img_f1")), U.pct(m["pred_frac"], 1), U.pct(m["gt_frac"], 1),
                     U.f(m.get("cover_ratio"), 2), m["n_img_nopos"]])
    for line in U.table(["域", "n", "mIoU", "IoU_fg", "F1_fg", "Prec", "Recall", "AUC",
                         "imgF1", "pred%", "gt%", "cover", "空掩码"], rows,
                        rights=[False] + [True] * 12):
        print(line)

    keys = ["acc", "miou", "iou_fg", "f1_fg", "precision", "recall", "img_f1",
            "img_auc", "img_auc_soft", "bce", "bce_bal", "soft_dice"]
    avg = {}
    for k in keys:
        vs = [ev[n][k] for n in ev if ev[n].get(k) == ev[n].get(k)]
        avg[k] = sum(vs) / len(vs) if vs else float("nan")
    print("\n%d 域均值：" % len(ev) + "  ".join("%s %.4f" % (k, avg[k]) for k in
                                 ("miou", "iou_fg", "f1_fg", "img_auc", "img_auc_soft")))

    out = {
        "tag": args.tag or os.path.basename(out_dir),
        "device": str(device), "img_size": img, "finished": U.now(),
        "init": {"from": init_from, "n_params": int(n_params)},
        "config": {"epochs": epochs, "batch_size": bs, "lr_strategy": lr_strategy,
                   "decay_step": decay_step, "sampling": args.sampling,
                   "select_by": args.select_by, "seed": seed,
                   "pool_sizes": dict(zip(list(domains.keys()) + (
                       ["server_pretrain"] if args.with_server_data else []), sizes)),
                   "pool_total": int(len(pooled)), "loss_scope": loss_scope,
                   "with_server_data": bool(args.with_server_data)},
        "best_epoch": int(best_ep + 1) if best_ep >= 0 else None,
        "history": hist,
        "eval": ev,
        "eval_avg": avg,
        "ckpt": ckpt,
    }
    jpath = os.path.join(out_dir, "central.json")
    if args.eval_only:
        old = U.load_json(jpath, None)
        if old:                       # 保留训练历史，只刷新评估
            for k in ("history", "config", "best_epoch", "init"):
                if k in old:
                    out[k] = old[k]
            print("[central] --eval-only：保留原 history（%d 个 epoch）" % len(out["history"]))
    U.dump_json(jpath, out)
    print("[central] 指标：%s" % jpath)

    if args.merge_into:
        merge_into(args.merge_into, out)
    if args.compare:
        compare_table(args.compare, out)
    return out


def torch_optim(model, lr: float):
    import torch
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=float(lr))


# --------------------------------------------------------------------- 合并 / 对照
def merge_into(path: str, central: dict) -> None:
    path = C.resolve(path)
    if not os.path.isfile(path):
        raise SystemExit("--merge-into 指向的文件不存在：%s" % path)
    obj = U.load_json(path, {}) or {}
    if "central" in obj:
        print("[merge] 覆盖已有的 central 块（原块写于 %s）"
              % obj["central"].get("finished", "?"))
    obj["central"] = central
    U.dump_json(path, obj)
    print("[merge] 已写入 %s 的 \"central\" 块" % path)


def compare_table(summary_path: str, central: dict) -> None:
    """四档并排：预训练零样本 / 集中式 / 联邦全局 / 各域本地上限。"""
    summary_path = C.resolve(summary_path)
    obj = U.load_json(summary_path, None)
    if not obj:
        raise SystemExit("读不到 %s" % summary_path)
    panels = [("zero", obj.get("eval_zero")), ("central", central.get("eval")),
              ("fed", obj.get("eval")), ("local", obj.get("eval_local_upper"))]
    panels = [(n, p) for n, p in panels if p]
    doms = [d for d in obj.get("eval", {}).keys()] or list(central["eval"].keys())

    for metric, label in (("iou_fg", "前景 IoU"), ("f1_fg", "前景 F1"),
                          ("img_auc", "图像级 AUC")):
        U.hr("%s（各数据集）" % label)
        zero = dict(panels).get("zero") or {}
        cent = dict(panels).get("central") or {}
        rows = []
        for d in doms:
            row = [d] + [U.f(p.get(d, {}).get(metric)) for _n, p in panels]
            a, b = zero.get(d, {}).get(metric), cent.get(d, {}).get(metric)
            ok = (a == a) and (b == b) and a is not None and b is not None
            row.append("%+.3f" % (b - a) if ok else "-")
            rows.append(row)
        head = ["域"] + [n for n, _ in panels] + ["集中−零样本"]
        for line in U.table(head, rows, rights=[False] + [True] * (len(head) - 1)):
            print(line)


# --------------------------------------------------------------------- 入口
def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = build_cfg(args)
    out_dir = run_dir(cfg, args)
    device = origapi.pick_device(args.device)
    origapi.use_device(device)
    img = int(C.get(cfg, "model.img_size"))

    U.hr("集中式训练（服务端池化）")
    print("输出：%s" % out_dir)
    if device.type == "cpu" and not args.smoke:
        print("[提示] CPU 上跑全量会非常慢，先用 --smoke 验链路，正式训练上 GPU。")

    domains = Da.build_domains(cfg, img, limit=int(C.get(cfg, "data.limit", 0) or 0))
    only = [s.strip() for s in str(args.clients).split(",") if s.strip()]
    if only:
        domains = {k: v for k, v in domains.items() if k in only}
    if not domains:
        raise SystemExit("没有装配起任何业务线，先跑 fed_tools/check_data.py")

    train(cfg, args, domains, out_dir, device, img)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# --------------------------------------------------------------------- schema
# central.json
# {
#   "tag": str, "device": str, "img_size": int, "finished": str,
#   "init":   {"from": "random"|"<path>", "n_params": int},
#   "config": {"epochs","batch_size","lr_strategy","decay_step","sampling",
#              "select_by","seed","pool_sizes","pool_total","loss_scope",
#              "with_server_data"},
#   "best_epoch": int|null,
#   "history": [{"epoch","sec","lr","loss","n_nopos_batch","val":{...},"key"}],
#   "eval":     {<domain>: metrics},   # 与 summary.json 的 eval 同 schema
#   "eval_avg": {<metric>: float},
#   "ckpt": str
# }
