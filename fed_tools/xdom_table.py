# -*- coding: utf-8 -*-
"""xdom_table.py —— 按**论文口径**出跨域表（MVSS 协议：CASIAv2 训 → 其余集测）。

为什么单独写一个：`fed/metrics.py` 的 `img_f1` 取自原 `test_Convnext_HR.py`，
里面做了 `max(F1(pred), F1(1-pred))` 的**极性兜底**，而且 `f1/miou` 是**全图像素池化**、
真图也进分母。论文表格用的是另一套口径，直接拿现有字段填表会不可比（偏高，且不清不楚）。
本脚本按下面四条算，和公开表一致：

  1. 像素 F1 / IoU 的阈值固定 **0.5**（不作最优阈值搜索；最优阈值只作诊断另报）。
  2. 只统计**篡改图**（gt 非空）。真图不参与定位指标，误报单独报 `fp_auth`。
  3. 同时给两种汇总：
       `mean`  —— 逐图算 F1/IoU 再对图平均（多数论文表用这个，小目标权重高）
       `pool`  —— 全像素累计 TP/FP/FN 再算（大目标权重高，我们的 tr_iou_fg 是这个）
     两者都印出来。写进表里请固定用 `mean`，并在正文写明。
  4. 极性**不兜底**：F1 只算前景类。极性错了就是低分，不许取反。

另外给图像级检测 AUC（score = 图内最大概率，label = 是否篡改图）——
跨域论文常把"定位 F1"和"检测 AUC"分两栏，混在一起写会被质疑。

用法
----
    # 训练/评估用的三分 test 分片（原仓库目录布局可用时，和训练日志同源）
    python fed_tools/xdom_table.py --ckpt runs_fed/<tag>/pretrain.pth \
        --config fed_config_casia2_fullfit512.yaml --domains NIST16,columbia,DSO,IMD2020,Coverage

    # 论文表请用原仓库全量测试集（IMD_dataloader，命名/张数和公开表一致）
    python fed_tools/xdom_table.py --ckpt ... --source official --domains NIST16,columbia,DSO,IMD2020

    # 本地 CPU 冒烟（先确认链路，数字无意义）
    python fed_tools/xdom_table.py --ckpt runs_fed/smoke/global.pth --domains CASIA2 \
        --limit 40 --device cpu --img-size 256

⚠️ 这个骨干**推理不可复现**：`network/hamburger.py:155` 的 NMF 分支 `rand_init=True`，
   每次 forward 都用 `torch.rand` 重新抽一组基底（train/eval 都一样），所以同一权重、
   同一批图连跑三次，池化 IoU 会漂 ±0.001（本机实测 0.06491 / 0.06498 / 0.06491）。
   本脚本默认 `--seed 0` 固定这个随机源，保证同一命令结果可复现；跨 seed 的差异
   属于模型本身的方差，不是 bug。论文数字请注明 seed。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed import config as C          # noqa: E402
from fed import data as Da           # noqa: E402
from fed import origapi              # noqa: E402

# `fed/origapi.DOMAIN_TAG` 只映射了 5 个（columbia/coverage/casia/nist16/dso），
# 但原 `IMD_dataloader.eval_dataset_loader_init` 还支持 6=imd2020、7=Autosplice。
# 这里补上，不动 origapi（它会同时影响训练路径里的 eval_official）。
_TAG_EXTRA = {"imd2020": 6, "imd2020our": 6, "autosplice": 7,
              "casia2": 2, "casiasmall": 5}


def _tag_of(name):
    """名字 → 原仓库 val_tag。容忍大小写/下划线/连字符差异。"""
    key = str(name).strip().lower().replace("-", "").replace("_", "")
    tag = origapi.DOMAIN_TAG.get(key)
    if tag is None:
        tag = _TAG_EXTRA.get(key)
    return tag


# ----------------------------------------------------------------- 指标
def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """rank 口径 AUC（同分取平均秩），不依赖 sklearn。"""
    lab = np.asarray(labels).astype(np.int64)
    sc = np.asarray(scores, dtype=np.float64)
    npos = int(lab.sum())
    nneg = int(lab.size - npos)
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(sc, kind="mergesort")
    ranks = np.empty(sc.size, dtype=np.float64)
    i = 0
    while i < sc.size:
        j = i
        while j + 1 < sc.size and sc[order[j + 1]] == sc[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[lab == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


class Acc:
    """逐图累计。每张图一个样本：记录 gt 是否非空、TP/FP/FN、图内最大概率。"""

    def __init__(self) -> None:
        self.iou, self.f1 = [], []
        self.tp = self.fp = self.fn = 0.0
        self.maxp, self.hasgt = [], []
        self.auth_fp = []                                # 真图上的预测前景占比

    def add(self, prob: torch.Tensor, gt: torch.Tensor) -> None:
        p = (prob > 0.5)
        g = (gt > 0.5)
        tp = float((p & g).sum())
        fp = float((p & ~g).sum())
        fn = float((~p & g).sum())
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.maxp.append(float(prob.max()) if prob.numel() else 0.0)
        self.hasgt.append(1 if fn + tp > 0 else 0)
        if fn + tp > 0:                                  # 只对篡改图算定位指标
            self.iou.append(tp / max(1e-9, tp + fp + fn))
            self.f1.append(2 * tp / max(1e-9, 2 * tp + fp + fn))
        else:                                            # 真图：记误报面积占比
            self.auth_fp.append(fp / max(1.0, float(gt.numel())))

    def out(self) -> dict:
        m = {
            "n_tamp": len(self.iou),
            "n_auth": int(len(self.hasgt) - len(self.iou)),
            "iou_mean": float(np.mean(self.iou)) if self.iou else float("nan"),
            "iou_med": float(np.median(self.iou)) if self.iou else float("nan"),
            "f1_mean": float(np.mean(self.f1)) if self.f1 else float("nan"),
            "iou_pool": self.tp / max(1e-9, self.tp + self.fp + self.fn),
            "f1_pool": 2 * self.tp / max(1e-9, 2 * self.tp + self.fp + self.fn),
            "prec": self.tp / max(1e-9, self.tp + self.fp),
            "rec": self.tp / max(1e-9, self.tp + self.fn),
            "auc_img": _auc(np.array(self.hasgt), np.array(self.maxp)),
        }
        # 真图上的误报面积：没有真图时留 nan，别拿 0 冒充"不误报"
        m["fp_auth"] = float(np.mean(self.auth_fp)) if self.auth_fp else float("nan")
        return m


# ----------------------------------------------------------------- 评估
@torch.no_grad()
def run_loader(model, loader, device, max_images: int = 0, is_domain: bool = True) -> Acc:
    acc = Acc()
    n = 0
    for data in loader:
        x, gt = data[0].to(device), data[1]
        if isinstance(gt, (list, tuple)):       # 多尺度掩膜 → 只取 mask1（与训练一致）
            gt = gt[0]
        gt = gt.to(device).float()
        if gt.dim() == 4:
            gt = gt[:, 0]
        out = model(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        if out.dim() == 4:
            out = out.squeeze(1)
        if out.shape[-2:] != gt.shape[-2:]:
            out = torch.nn.functional.interpolate(
                out.unsqueeze(1), size=gt.shape[-2:], mode="bilinear", align_corners=True).squeeze(1)
        prob = torch.sigmoid(out.float())
        for i in range(prob.shape[0]):
            acc.add(prob[i].cpu(), gt[i].cpu())
        n += int(prob.shape[0])
        if max_images and n >= max_images:
            break
    return acc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="论文口径跨域表")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="fed_config.yaml")
    ap.add_argument("--domains", default="", help="逗号分隔；空=用 config 里的 data.domains")
    ap.add_argument("--source", default="split", choices=["split", "official"],
                    help="split=三分 test 分片；official=原仓库全量测试集")
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0, help="每个域最多取多少张（调试用）")
    ap.add_argument("--max-images", type=int, default=0, help="official 源最多评估多少张")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0,
                    help="固定 Hamburger NMF 的 bases 采样；不固定则同一权重会漂 ±0.001")
    ap.add_argument("--out", default="", help="结果写 json（默认只打印）")
    args = ap.parse_args(argv)

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed) % (2 ** 31 - 1))
    # ValIMD2020_our 用 python random 抽 200 张测试图（random.randint），不播种的话
    # 每次跑是不同的 200 张 —— 数字不可复现、臂间不可比。这里一并固定。
    random.seed(int(args.seed))

    cfg = C.load_config(C.resolve(args.config))
    if args.img_size:
        C.set_(cfg, "model.img_size", args.img_size)
    img = int(C.get(cfg, "model.img_size", 256))
    device = origapi.pick_device(args.device)
    origapi.use_device(device)

    model = origapi.build_model()
    origapi.load_checkpoint(model, args.ckpt, map_location=device)
    model.to(device).eval()
    print("[ckpt] %s  (img %d, device %s)" % (args.ckpt, img, device), flush=True)

    names = [s.strip() for s in args.domains.split(",") if s.strip()]
    res = {}

    if args.source == "split":
        if names:
            C.set_(cfg, "data.domains", names)
        doms = Da.build_domains(cfg, img, limit=args.limit, verbose=True)
        want = names or [str(x) for x in (C.get(cfg, "data.domains") or [])]
        missing = [n for n in want if n not in doms]
        if missing:
            # build_domains 会在缺图/缺掩膜/张数不够 min_test 时静默跳过。
            # 表里少一个域而没人发现，是最容易把数字写错的方式，所以这里必须喊出来。
            print("\n[警告] 以下域没有建出来（缺图/缺掩膜/张数不足 min_test），表里不会有它们：%s"
                  "\n        上表前请先确认真实张数，否则与论文表不可比。"
                  % "、".join(missing), flush=True)
        for name, d in doms.items():
            acc = run_loader(model, torch.utils.data.DataLoader(
                d["test"], batch_size=args.batch_size, shuffle=False, num_workers=0), device)
            res[name] = acc.out()
            print("[split] %-10s n_t=%3d n_a=%3d  IoU %s  F1 %s"
                  % (name, res[name]["n_tamp"], res[name]["n_auth"],
                     _f(res[name]["iou_mean"]), _f(res[name]["f1_mean"])), flush=True)
    else:
        names = names or [str(x) for x in (C.get(cfg, "data.domains") or [])]
        args_obj = origapi.build_args(crop_size=[img, img], train_bs=args.batch_size)
        root = C.resolve(C.get(cfg, "project.data_root"))
        for name in names:
            tag = _tag_of(name)
            if tag is None:
                print("[official] 跳过 %s：原仓库没有这个 loader（可用 %s）"
                      % (name, ", ".join(sorted(set(list(origapi.DOMAIN_TAG) + list(_TAG_EXTRA)))))
                      , flush=True)
                continue
            try:
                loader, label = origapi.official_loader(
                    args_obj, tag, root=root, batch_size=args.batch_size)
                acc = run_loader(model, loader, device, max_images=args.max_images)
            except Exception as e:                                   # noqa: BLE001
                print("[official] 跳过 %s：%s: %s（目录/清单不全）"
                      % (name, type(e).__name__, str(e)[:90]), flush=True)
                continue
            res[label] = acc.out()
            print("[official] %-10s n_t=%3d n_a=%3d  IoU %s  F1 %s"
                  % (label, res[label]["n_tamp"], res[label]["n_auth"],
                     _f(res[label]["iou_mean"]), _f(res[label]["f1_mean"])), flush=True)

    if not res:
        print("没有任何域评估成功。检查 data_dir 下 fake/mask 是否同步。")
        return 2

    # ---- 论文表 ----
    print("\n| %-10s | n_tamp | n_auth | IoU@0.5 | F1@0.5 | IoU(pool) | prec | rec | AUC_img | fp_auth |"
          % "dataset")
    print("|" + "-" * 12 + "|" + "-" * 8 + "|" + "-" * 7 + "|" + "-" * 9 + "|" + "-" * 7
          + "|" + "-" * 10 + "|" + "-" * 6 + "|" + "-" * 5 + "|" + "-" * 8 + "|" + "-" * 8 + "|")
    for k, m in res.items():
        print("| %-10s | %6d | %6d | %7s | %6s | %9s | %4s | %4s | %7s | %7s |"
              % (k, m["n_tamp"], m["n_auth"], _f(m["iou_mean"]), _f(m["f1_mean"]),
                 _f(m["iou_pool"]), _f(m["prec"]), _f(m["rec"]), _f(m["auc_img"]), _f(m["fp_auth"])))
    no_neg = [k for k, m in res.items() if m["n_auth"] == 0]
    if no_neg:
        print("注：%s 全是篡改图（n_auth=0），AUC_img / fp_auth 因此是 nan —— 不是算错。"
              "原仓库的 Val* loader 只加载 fake/，要检测级 AUC 得用 --source split 且有真图。"
              % "、".join(no_neg))
    # 论文的"平均"是**跨测试集**平均，且不把训练域（CASIA2）算进去
    keys = [k for k in res if k.lower() not in ("casia2", "casia", "casia_small")]
    if not keys:
        keys = list(res)
        print("（只有训练域，以下均值无跨域含义，仅供链路自检）")
    for key, label in (("iou_mean", "mean IoU"), ("f1_mean", "mean F1"), ("auc_img", "mean AUC")):
        v = [res[k][key] for k in keys if res[k][key] == res[k][key]]
        print("**%s**（%d 个域）：%s" % (label, len(v), _f(float(np.mean(v)) if v else float("nan"))))

    if args.out:
        meta = {"ckpt": os.path.abspath(args.ckpt), "config": os.path.abspath(args.config),
                "img_size": img, "seed": int(args.seed), "source": args.source,
                "threshold": 0.5, "batch_size": int(args.batch_size),
                "limit": int(args.limit), "max_images": int(args.max_images),
                "note": "IoU/F1 为阈值 0.5、仅篡改图、逐图均值(mean)与全像素池化(pool)并列"}
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "domains": res}, f, ensure_ascii=False, indent=2)
        print("[out] %s" % args.out)
    return 0


def _f(v) -> str:
    return "nan" if v != v else "%.3f" % float(v)


if __name__ == "__main__":
    raise SystemExit(main())
