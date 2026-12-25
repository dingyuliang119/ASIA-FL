# -*- coding: utf-8 -*-
"""paper_table.py —— 把跑完的实验填进**论文口径**的对比表（markdown / LaTeX / csv）。

为什么要有这个脚本
------------------
论文里要的表和训练日志里的数是三件事，混在一起就会出错：
  · 训练日志报的是 `tr_iou_fg`（拟合）和 `iou_fg_t`（同域留出），池化口径；
  · 论文表报的是**跨域**、逐图平均 F1/IoU、阈值固定 0.5、只算篡改图；
  · 基线数字来自别人的表，必须**同一协议**才可比（MVSS / CAT-Net 两套差 0.1 以上）。
所以这里做三件事：读 summary.json、读 xdom_table.py 出的 json、把两边按固定列拼成表。
**不重算任何指标**，只做搬运与汇总，避免第二套实现和训练链悄悄分叉。

产出的四张表
------------
  T1 主表（跨域）     行 = 基线 + 我们的 R0..R3；列 = CASIAv1/Columbia/Coverage/NIST16/IMD2020
                     （+ DSO 作附加列，基线无此列；均值只对 5 个 MVSS 集算）
  T2 实验台账         行 = 每个 run；列 = 训练数据/规模/分辨率/增强/dice/初始化/最优轮 +
                     同域留出 IoU、跨域均值 F1/IoU —— 消融表直接从这里取两行
  T3 联邦增量          R3−R0、R3−R1、R1−R0 三个差，写进正文的"收益来自哪里"
  T4 协议敏感性        同一方法在 MVSS / CAT-Net 两套协议下的差，用于回应审稿人

用法
----
    # 最省事：用随附的 spec 文件（实验跑完只改 tag / xdom 路径）
    python fed_tools/paper_table.py --spec fed_paper_spec.yaml --out-dir paper_tables

    # 也可以命令行临时拼
    python fed_tools/paper_table.py \
        --run "R0=runs_fed/casia1_v1_256/summary.json=runs_fed/xdom_v1.json" \
        --out-dir paper_tables

    # 只看基线注册表（不需要任何跑完的实验）
    python fed_tools/paper_table.py --baselines-only

缺数据的格子会写 `—`，不会用 0 或 nan 冒充；缺 xdom json 时该行整行标 `待填`。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------------------------------------------- 基线注册表
# 只收**有第三方复现表**或**论文原始表且算术自洽**的数字。每条都带 src。
# 采样口径统一为：像素级 F1、阈值 0.5、逐图平均（mean）、只算篡改图。
#
# ⚠ 两套协议不能混用：
#   mvss   —— MVSS 协议：CASIAv2（5123 篡改）训练 → 五集测；图按原尺寸或统一缩放
#   catnet —— CAT-Net 协议：CASIAv2 训练 → 四集测，输入 512×512，评测脚本不同
# 同一份 TruFor 在两套协议下均值 0.527 vs 0.627（差 0.10），谁也没算错，就是协议不同。
BASELINES = {
    "mvss": {
        "title": "MVSS 协议：CASIAv2 训练 → 五集跨域（像素 F1@0.5，逐图平均）",
        "cols": ["CASIAv1", "Columbia", "Coverage", "NIST16", "IMD2020"],
        "note": "基线数字取 RelayFormer（ICLR 2026）复现表；五集均值与其原文逐行核对一致。"
                "MVSS-Net 一行来自 PBUL-Net 复现表，只报了 3 个集，均值按 3 集算（*），"
                "不可与五行均值直接比。† 该列对本文是**训练域（同域）**，与基线的跨域同名列"
                "不可比；本文各行均值已剔除 † 列，只对其余跨域列取平均。",
        "rows": [
            {"name": "TruFor", "year": 2023,
             "vals": {"CASIAv1": 0.721, "Columbia": 0.865, "Coverage": 0.419,
                      "NIST16": 0.311, "IMD2020": 0.317},
             "src": "RelayFormer 复现表（ICLR'26）"},
            {"name": "IML-ViT", "year": 2023,
             "vals": {"CASIAv1": 0.718, "Columbia": 0.747, "Coverage": 0.438,
                      "NIST16": 0.269, "IMD2020": 0.328},
             "src": "同上"},
            {"name": "SparseViT", "year": 2024,
             "vals": {"CASIAv1": 0.646, "Columbia": 0.781, "Coverage": 0.287,
                      "NIST16": 0.245, "IMD2020": 0.230},
             "src": "同上"},
            {"name": "Relay-ViT", "year": 2026,
             "vals": {"CASIAv1": 0.740, "Columbia": 0.762, "Coverage": 0.551,
                      "NIST16": 0.335, "IMD2020": 0.381},
             "src": "同上"},
            {"name": "Relay-Seg", "year": 2026,
             "vals": {"CASIAv1": 0.760, "Columbia": 0.756, "Coverage": 0.569,
                      "NIST16": 0.273, "IMD2020": 0.357},
             "src": "同上"},
            {"name": "MVSS-Net", "year": 2021, "partial": True,
             "vals": {"CASIAv1": 0.390, "Columbia": 0.471, "NIST16": 0.246},
             "src": "PBUL-Net 复现表（仅 3 集）"},
        ],
    },
    "catnet": {
        "title": "CAT-Net 协议：CASIAv2 训练 → 四集（F1，512×512 输入）",
        "cols": ["CASIAv1", "Columbia", "NIST16", "Coverage"],
        "note": "仅用于**协议敏感性**讨论（T4），不要和 mvss 混排进主表。",
        "rows": [
            {"name": "TruFor", "year": 2023,
             "vals": {"CASIAv1": 0.818, "Columbia": 0.885, "NIST16": 0.348, "Coverage": 0.457},
             "src": "SOTA 汇总表（CAT-Net protocol）"},
            {"name": "CAT-Net", "year": 2021,
             "vals": {"CASIAv1": 0.808, "Columbia": 0.915, "NIST16": 0.252, "Coverage": 0.427},
             "src": "同上"},
            {"name": "MVSS-Net", "year": 2021,
             "vals": {"CASIAv1": 0.583, "Columbia": 0.740, "NIST16": 0.336, "Coverage": 0.486},
             "src": "同上"},
            {"name": "Mesorch", "year": 2024,
             "vals": {"CASIAv1": 0.840, "Columbia": 0.890, "NIST16": 0.392, "Coverage": 0.586},
             "src": "同上"},
        ],
    },
}

# 数据集标签归一：官方 loader 返回 'NIST16'/'columbia'/'coverage'/'casia'/'imd2020'/'DSO'
_ALIAS = {
    "casia": "CASIAv1", "casia1": "CASIAv1", "casia_small": "CASIAv1",
    "casia2": "CASIAv2", "columbia": "Columbia", "coverage": "Coverage",
    "nist16": "NIST16", "imd2020": "IMD2020", "imd2020_our": "IMD2020",
    "dso": "DSO", "autosplice": "AutoSplice",
}
_MAIN_COLS = ["CASIAv1", "Columbia", "Coverage", "NIST16", "IMD2020"]
_EXTRA_COLS = ["DSO"]


def norm_label(s: str) -> str:
    k = str(s or "").strip().replace("-", "").replace("_", "").lower()
    for alias, canon in _ALIAS.items():
        if k == alias.replace("_", ""):
            return canon
    return str(s or "").strip()


# ---------------------------------------------------------------- 读实验产物
def load_summary(path: str) -> dict:
    """从一个 summary.json 抽出表格要用的字段；缺字段一律给 None，不猜。"""
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    p = d.get("pretrain") or {}
    run = d.get("run") or {}
    hist = p.get("history") or []
    recipe = p.get("recipe") or {}
    cfgd = {}
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(path)), "config_used.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfgd = json.load(f) or {}
        except Exception:                                   # noqa: BLE001
            cfgd = {}
    sp = (cfgd.get("server_pretrain") or {})

    # 最优轮 = select_by 排序键最大的那轮（history['key'] 就是那个 tuple，越大越好）
    best = None
    for e in hist:
        k = e.get("key")
        if k is None:
            continue
        if best is None or tuple(k) > tuple(best.get("key")):
            best = e

    srcs = p.get("sources") or []
    n_tr = sum(int(s.get("n") or 0) for s in srcs)
    n_val = sum(int(s.get("n_val") or 0) for s in srcs)
    train_desc = "+".join("%s×%d" % (str(s.get("kind")), int(s.get("n") or 0)) for s in srcs)

    def g(key, e=best):
        if not e:
            return None
        v = e.get(key)
        return float(v) if isinstance(v, (int, float)) else v

    return {
        "tag": run.get("tag") or os.path.basename(os.path.dirname(os.path.abspath(path))),
        "summary": os.path.abspath(path),
        "img": run.get("img_size"),
        "device": run.get("device"),
        "train_desc": train_desc or "-",
        "n_train": n_tr or None,
        "n_val": n_val or None,
        "n_val_t": p.get("n_val_tampered"),
        "epochs_done": p.get("epochs"),
        "epochs_best": (int(best.get("epoch")) + 1) if best and best.get("epoch") is not None else None,
        "batch": recipe.get("batch_size"),
        "lr0": (recipe.get("lr_strategy") or [None])[0],
        "select_by": recipe.get("select_by"),
        "val_split": recipe.get("val_split"),
        "val_frac": recipe.get("val_frac"),
        "aug": sp.get("aug"),                       # 只在 config_used.json 里有
        "lambda_dice": recipe.get("lambda_dice"),
        "dice_mode": recipe.get("dice_mode"),
        "init": p.get("init_weights") or "scratch",
        "n_params": p.get("n_params"),
        # 同域留出（阈值 0.5、只算篡改图）：论文里"同域"那一栏就用这两个
        "iou_fg_t": g("iou_fg_t"),
        "f1_fg_t": _f1_from_pr(g("precision_t"), g("recall_t")),
        "iou_fg": g("iou_fg"),
        "auc_t": g("img_auc_t"),
        "tr_iou_fg": g("tr_iou_fg"),
        # cover = 预测面积/真值面积。**必须用篡改图上的 recall/precision 反推**：
        # pred_frac/gt_frac 的分母含真图，混进真图后这个比值会被压低
        # （v7 上按 pred_frac 算是 0.64，按 rec/prec 算是 1.38 —— 后者才是账）。
        "cover": (float(g("recall_t")) / float(g("precision_t"))
                  if (_ok(g("precision_t")) and float(g("precision_t")) > 0
                      and _ok(g("recall_t")))
                  else None),
    }


def _f1_from_pr(p, r):
    if p is None or r is None or (p + r) <= 0:
        return None
    return 2.0 * p * r / (p + r)


def load_xdom(path: str) -> dict:
    """读 xdom_table.py 的 json，返回 {规范集名: {...}}。"""
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    out = {}
    for name, m in (d.get("domains") or {}).items():
        out[norm_label(name)] = m
    return {"meta": d.get("meta") or {}, "domains": out}


def summarize_xdom(x, cols=None) -> dict:
    """按固定列算跨域均值：只对 MVSS 五集算，DSO 不进均值。

    注意：cols 传**空列表**是有意义的（如 R2 行五格全 †、均值应为 —），
    不能用 `cols or _MAIN_COLS` —— 空列表是 falsy，会被误当成 None 回退到全列。
    """
    cols = _MAIN_COLS if cols is None else cols
    f1s = [x["domains"][c]["f1_mean"] for c in cols
           if c in x["domains"] and _ok(x["domains"][c].get("f1_mean"))]
    ious = [x["domains"][c]["iou_mean"] for c in cols
            if c in x["domains"] and _ok(x["domains"][c].get("iou_mean"))]
    return {
        "f1_mean": (sum(f1s) / len(f1s)) if f1s else None,
        "iou_mean": (sum(ious) / len(ious)) if ious else None,
        "n_sets_f1": len(f1s),
        "n_sets_iou": len(ious),
        "n_tamp": {c: x["domains"][c].get("n_tamp") for c in x["domains"]},
    }


def _ok(v) -> bool:
    return isinstance(v, (int, float)) and v == v


# ---------------------------------------------------------------- 渲染工具
def _cell(v, nd=3, dash="—"):
    if v is None:
        return dash
    if isinstance(v, bool):
        return "是" if v else "否"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v != v:
            return dash
        return ("%." + str(nd) + "f") % v
    return str(v)


def md_table(header, rows, align=None) -> str:
    align = align or ["l"] + ["r"] * (len(header) - 1)
    sep = {"l": "---", "r": "---:", "c": ":---:"}
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(sep[a] for a in align) + "|"]
    for r in rows:
        if isinstance(r, dict) and r.get("_sep"):
            out.append("| **（以下为本文方法）** |" + " |" * (len(header) - 1))
            continue
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def tex_table(header, rows, caption="", label="", note="") -> str:
    """booktabs 三线表。列名/行名请保证是 ASCII，中文请用 ctex 或先渲染成图。"""
    n = len(header)
    out = ["% 需要 \\usepackage{booktabs}；中文需 ctex",
           "\\begin{table}[t]", "\\centering", "\\small",
           "\\begin{tabular}{l" + "c" * (n - 1) + "}",
           "\\toprule",
           " & ".join("\\textbf{%s}" % h.replace("_", "\\_") for h in header) + " \\\\",
           "\\midrule"]
    for r in rows:
        if isinstance(r, dict) and r.get("_sep"):
            out.append("\\midrule")
            continue
        cells = []
        for i, c in enumerate(r):
            s = str(c)
            if i == 0:
                cells.append(s.replace("_", "\\_"))
            else:
                cells.append("--" if s in ("—", "-", "待填") else s.replace("_", "\\_"))
        out.append(" & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    if caption:
        out.append("\\caption{%s}" % caption)
    if label:
        out.append("\\label{%s}" % label)
    if note:
        out.append("\\par\\footnotesize %s" % note)
    out.append("\\end{table}")
    return "\n".join(out)


# ---------------------------------------------------------------- 建表
def _dom_set(r) -> set:
    """train_on 兼容标量/列表：同一行可能有多个 † 列（如 CASIAv1 预训练 + IMD2020 客户端训练域）。"""
    d = r.get("train_on")
    if not d:
        return set()
    if isinstance(d, (list, tuple, set)):
        return {str(x).strip() for x in d if str(x).strip()}
    return {str(d).strip()}


def build_t1(runs, protocol="mvss", with_extra=True) -> tuple:
    reg = BASELINES[protocol]
    cols = list(reg["cols"])
    extra = [c for c in _EXTRA_COLS if with_extra] if protocol == "mvss" else []
    header = ["Method"] + cols + extra + ["Mean"]
    rows, sep_at = [], []
    for b in reg["rows"]:
        v = [b["vals"].get(c) for c in cols]
        mean = (sum(x for x in v if _ok(x)) / max(1, len([x for x in v if _ok(x)])))
        rows.append([b["name"]] + [_cell(x) for x in v] + [_cell(None) for _ in extra]
                    + [_cell(mean) + ("*" if b.get("partial") else "")])
    sep_at.append(len(rows))
    if runs:
        rows.append({"_sep": True})
    for r in runs:
        if r.get("in_main") is False:
            continue
        x = r.get("xdom")
        if not x:
            rows.append([r["label"]] + ["待填"] * (len(cols) + len(extra) + 1))
            continue
        # 训练域那一列对我们是**同域**，和基线的跨域同名列不可比：
        # 打 † 标出来，并且**把这一列从均值里剔掉**，否则自己的均值会被同域分抬上去。
        # train_on 可以是列表（多个 † 列，如 CASIAv1 + IMD2020）。
        doms = _dom_set(r)
        v, marks = [], []
        for c in cols:
            z = x["domains"][c]["f1_mean"] if c in x["domains"] else None
            v.append(z)
            marks.append("†" if c in doms else "")
        ex = [x["domains"][c]["f1_mean"] if c in x["domains"] else None for c in extra]
        s = summarize_xdom(x, [c for c in cols if c not in doms])
        rows.append([r["label"]]
                    + [(_cell(z) + m) for z, m in zip(v, marks)]
                    + [_cell(z) for z in ex] + [_cell(s["f1_mean"])])
    return header, rows, sep_at


def build_t2(runs) -> tuple:
    header = ["Run", "Train data", "n_tr", "img", "bs", "aug", "dice", "init",
              "ep*", "IoU@.5 (同域留出)", "F1@.5 (同域)", "xdom F1", "xdom IoU", "cover"]
    rows = []
    for r in runs:
        if r.get("missing") or not r.get("s"):
            continue
        s = r["s"]
        # 跨域均值同样剔掉训练域那一列（否则自己那格是同域分，会把均值抬高）
        _c = [c for c in _MAIN_COLS if c not in _dom_set(r)]
        x = summarize_xdom(r["xdom"], _c) if r.get("xdom") else {}
        rows.append([
            r["label"], s["train_desc"], _cell(s["n_train"]), _cell(s["img"]),
            _cell(s["batch"]),
            ("—" if s["aug"] is None else ("是" if s["aug"] else "否")),
            _cell(s["lambda_dice"], 2), str(s["init"]).replace("w:", "")[:18],
            _cell(s["epochs_best"]), _cell(s["iou_fg_t"]), _cell(s["f1_fg_t"]),
            _cell(x.get("f1_mean")), _cell(x.get("iou_mean")), _cell(s["cover"], 2),
        ])
    return header, rows, []


def build_t3(runs):
    """R3−R0 / R3−R1 / R1−R0：联邦收益必须减去"数据变多"这一项。"""
    by = {r["key"]: r for r in runs if r.get("key")}
    def val(k):
        r = by.get(k)
        if not r or not r.get("xdom"):
            return None
        return summarize_xdom(r["xdom"], [c for c in _MAIN_COLS
                                          if c not in _dom_set(r)]).get("f1_mean")
    r0, r1 = val("R0"), val("R1")
    r2, r3 = val("R2"), val("R3")
    rows = []
    for name, a, b, why in (
        ("R1 − R0", r1, r0, "多源数据本身值多少（集中式，不含联邦机制）"),
        ("R3 − R1", r3, r1, "**联邦机制**的净收益（同等数据，不共享样本）"),
        ("R3 − R0", r3, r0, "总收益 = 数据 + 联邦，论文摘要里报这个要写清构成"),
        ("R2 − R0", r2, r0, "各客户端本地独训单独能到多少（联邦的下限对照）"),
        ("R3 − R2", r3, r2, "聚合相对各自为战的增益"),
    ):
        d = (a - b) if (_ok(a) and _ok(b)) else None
        rows.append([name, _cell(a), _cell(b),
                     _cell(d) if d is None else ("%+.3f" % d), why])
    return ["Delta", "A", "B", "A−B", "解读"], rows, []


def build_t4() -> tuple:
    """同一方法在两套协议下的落差 —— 用来回答"为什么你的数和某论文差 0.1"。"""
    a = {r["name"]: r for r in BASELINES["mvss"]["rows"]}
    b = {r["name"]: r for r in BASELINES["catnet"]["rows"]}
    rows = []
    for name in [n for n in a if n in b]:
        cols = [c for c in BASELINES["catnet"]["cols"] if c in a[name]["vals"]]
        diffs = [b[name]["vals"][c] - a[name]["vals"][c] for c in cols
                 if _ok(a[name]["vals"].get(c)) and _ok(b[name]["vals"].get(c))]
        ma = [a[name]["vals"][c] for c in cols if _ok(a[name]["vals"].get(c))]
        mb = [b[name]["vals"][c] for c in cols if _ok(b[name]["vals"].get(c))]
        rows.append([name, _cell(sum(ma) / max(1, len(ma))), _cell(sum(mb) / max(1, len(mb))),
                     "%+.3f" % (sum(diffs) / max(1, len(diffs))) if diffs else "—"])
    return ["Method", "MVSS 协议均值", "CAT-Net 协议均值", "差"], rows, []


# ---------------------------------------------------------------- 写盘
def write_out(out_dir, tables: dict):
    os.makedirs(out_dir, exist_ok=True)
    md_path = os.path.join(out_dir, "paper_tables.md")
    tex_path = os.path.join(out_dir, "paper_tables.tex")
    csv_path = os.path.join(out_dir, "paper_tables.csv")

    md = ["# 论文对比实验表（自动生成）", "",
          "> 由 `fed_tools/paper_table.py` 从 summary.json + xdom json 生成。"
          "口径：阈值 0.5、只算篡改图、逐图平均；`—` = 该来源没报这一格，不是 0。", ""]
    tex = ["% 自动生成：python fed_tools/paper_table.py", ""]
    for name, t in tables.items():
        md += ["## %s" % t["title"], ""]
        if t.get("note"):
            md += [t["note"], ""]
        md += [md_table(t["header"], [r for r in t["rows"] if not (isinstance(r, dict) and r.get("_sep"))]), ""]
        if t.get("caption"):
            tex += [tex_table(t["header"], t["rows"], caption=t["caption"],
                              label=t.get("label", ""), note=t.get("texnote", "")), ""]

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex))
    # csv 同时落 T1/T2：T1 才是"换主干后必须并排比"的那张，只写 T2 会得到一个空壳。
    # 2026-12-14 起 T1 的数字在 csv 里也有副本 —— 于是 runs_fed 的 json 被清掉也不丢表。#
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        wrote = False
        for key in ("T1", "T2"):
            t = tables.get(key)
            if not t:
                continue
            if not wrote:
                w.writerow(["table"] + list(t["header"]))
                wrote = True
            for r in t["rows"]:
                if isinstance(r, dict) and r.get("_sep"):
                    continue
                w.writerow([key] + ["" if c is None else c for c in r])
    return md_path, tex_path, csv_path


# ---------------------------------------------------------------- 主流程
def collect_runs(spec: dict, cli_runs) -> list:
    runs = []
    for item in (spec.get("runs") or []) + list(cli_runs or []):
        if isinstance(item, str):                     # "key=summary=xdom"
            parts = item.split("=")
            item = {"key": parts[0].strip(),
                    "summary": parts[1].strip() if len(parts) > 1 else "",
                    "xdom": parts[2].strip() if len(parts) > 2 else ""}
        if not item.get("summary") or not os.path.isfile(item["summary"]):
            print("[待跑] %s：summary 还不存在（%s）→ 主表里留空行占位，台账里不出现"
                  % (item.get("key") or item.get("label"), item.get("summary")), flush=True)
            # summary 只服务 T2（训练配方/同域留出）；T1 的跨域列只依赖 xdom json。
            # 所以 summary 没回传、但 xdom 已经回传时，**仍然把 xdom 读进来**，
            # 否则"结果已经在手上"却整行【待填】，等于白跑一趟。
            x = None
            if item.get("xdom") and os.path.isfile(item["xdom"]):
                x = load_xdom(item["xdom"])
                print("        ↳ 但 xdom 在（%s），T1 跨域列照常出数，仅 T2 缺席"
                      % item["xdom"], flush=True)
            runs.append({"key": item.get("key") or item.get("label"),
                         "label": (item.get("label") or item.get("key") or "?")
                                  + (item.get("flag") or ""),
                         "label_en": item.get("label_en") or item.get("key") or "?",
                         "s": None, "xdom": x, "missing": True,
                         "in_main": item.get("in_main", True),
                         "train_on": item.get("train_on")})
            continue
        s = load_summary(item["summary"])
        x = None
        if item.get("xdom"):
            if os.path.isfile(item["xdom"]):
                x = load_xdom(item["xdom"])
            else:
                print("[警告] %s：xdom json 不存在（%s），该行跨域列会写【待填】"
                      % (item.get("key"), item["xdom"]), flush=True)
        runs.append({
            "key": item.get("key") or s["tag"],
            "label": (item.get("label") or item.get("key") or s["tag"]) + (item.get("flag") or ""),
            "label_en": item.get("label_en") or item.get("key") or s["tag"],
            "s": s, "xdom": x,
            "in_main": item.get("in_main", True),
            "train_on": item.get("train_on"),
        })
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser(description="生成论文口径的对比表")
    ap.add_argument("--spec", default="", help="spec yaml（runs 列表 + baseline_protocol）")
    ap.add_argument("--run", action="append", default=[],
                    help="KEY=summary.json[=xdom.json]，可重复")
    ap.add_argument("--protocol", default="", choices=["", "mvss", "catnet"])
    ap.add_argument("--out-dir", default="paper_tables")
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--train-on", default="",
                    help="所有 --run 的训练域（如 CASIAv1）：这一列打 † 且不进均值")
    args = ap.parse_args(argv)

    spec = {}
    if args.spec:
        if not os.path.isfile(args.spec):
            raise SystemExit("spec 不存在：%s" % args.spec)
        with open(args.spec, "r", encoding="utf-8") as f:
            spec = yaml.safe_load(f) or {}
    proto = args.protocol or spec.get("baseline_protocol") or "mvss"

    runs = [] if args.baselines_only else collect_runs(spec, args.run)
    if args.train_on:
        for r in runs:
            r["train_on"] = args.train_on

    tables = {}
    h, r, _ = build_t1(runs, proto)
    t1_note = BASELINES[proto]["note"]
    if spec.get("t1_note"):
        t1_note += "\n>\n> " + str(spec["t1_note"])
    tables["T1"] = {"title": "T1 主表 · %s" % BASELINES[proto]["title"],
                    "note": t1_note, "header": h, "rows": r,
                    "caption": "Cross-dataset localization (pixel F1@0.5, per-image mean).",
                    "label": "tab:main", "texnote": BASELINES[proto]["note"][:0]}
    if runs:
        h, r, _ = build_t2(runs)
        tables["T2"] = {"title": "T2 实验台账（消融表的两行从这里取）",
                        "note": "`IoU@.5 (同域留出)` 是 group 留出集、阈值 0.5、只算篡改图；"
                                "`cover` = 预测面积/真值面积，>1.25 就该警惕超报。",
                        "header": h, "rows": r,
                        "caption": "Training ledger and same-domain held-out scores.",
                        "label": "tab:ledger"}
        h, r, _ = build_t3(runs)
        t3_note = "R1 是**同数据集中式**，没有 R1 就无法把【数据变多】和【联邦机制】分开。"
        if spec.get("t3_note"):
            t3_note += "\n>\n> " + str(spec["t3_note"])
        tables["T3"] = {"title": "T3 联邦增量（收益归因）",
                        "note": t3_note,
                        "header": h, "rows": r,
                        "caption": "Attribution of gains: R0 zero-shot, R1 centralized, R2 local-only, R3 federated.",
                        "label": "tab:delta"}
    h, r, _ = build_t4()
    tables["T4"] = {"title": "T4 协议敏感性（回应：为什么和某论文差 0.1）",
                    "note": "同一方法在两套协议下的均值。写正文时把协议名写在数字旁边。",
                    "header": h, "rows": r,
                    "caption": "Protocol sensitivity: same method, two evaluation protocols.",
                    "label": "tab:proto"}

    md_p, tex_p, csv_p = write_out(args.out_dir, tables)
    for name in ("T1", "T2", "T3", "T4"):
        if name not in tables:
            continue
        t = tables[name]
        print("\n%s" % t["title"])
        print(md_table(t["header"], [x for x in t["rows"]]))
    print("\n[out] %s\n[out] %s\n[out] %s" % (md_p, tex_p, csv_p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
