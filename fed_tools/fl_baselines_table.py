#!/usr/bin/env python
"""fl_baselines_table.py —— 联邦学习方法对比总表（论文 4.2 节数据源）。

所有列都是六方法公共口径，无任何方法专属指标（2026-12-22 与用户确认）：
  * IoU@0.5   = summary.eval_avg.iou_fg（五域 test 分片逐域均值，sigmoid>0.5 固定阈值）
  * F1@0.5    = summary.eval_avg.img_f1（同批图逐图宏平均 F1，与表5 检测器对比同指标语言）
  * Official  = summary.eval_official.<域>.iou_fg（四数据集官方测试集 + IMD，逐域列出）
  * 上行总量  = summary_fl.json comm（四新臂+FedAvg 复跑臂）/ summary.json federated.comm
                （ASIA-FL 读主实验汇总），并给相对 FedAvg 的倍数
主表之外再聚合逐轮曲线：各臂 curve.json → <out>/_diag/fl_curves.json
  （{方法: [{round, iou_mean, img_f1_mean, per_domain}...]}，画收敛图直接用）。

用法
----
    python fed_tools/fl_baselines_table.py --out runs_fed
    python fed_tools/fl_baselines_table.py --out runs_fed --md 路径 --json 路径
"""

from __future__ import annotations

import argparse
import json
import os

# (tag, 显示名, 上行口径备注)
DEFAULT_ARMS = [
    ("u_c1q_fl_fedavg", "FedAvg", "整模型上传（复跑对照，含逐轮曲线）"),
    ("u_c1q_fl_fedprox", "FedProx", "整模型 + 近端项 μ=0.01"),
    ("u_c1q_fl_scaffold", "SCAFFOLD", "整模型 + 控制变量，上行 2×（方法固有）"),
    ("u_c1q_fl_feddyn", "FedDyn", "整模型 + 动态正则 α0=0.1"),
    ("u_c1q_fl_fedmask", "FedMask", "掩膜 ρ=0.2 + 掩膜内权重"),
    ("u_c1q_sd", "ASIA-FL", "稀疏增量 ΔW + 准入（本文方法）"),
]

# eval_official 的域键顺序（大小写不敏感匹配）
DOM_ORDER = ["columbia", "NIST16", "Coverage", "DSO", "IMD2020"]


def load_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def f4(v) -> str:
    try:
        v = float(v)
        return "%.4f" % v if v == v else "—"
    except Exception:
        return "—"


def mb(v) -> float:
    return float(v) / 1048576.0


def uplink_total_mb(out: str, tag: str):
    """上行总字节：优先 summary_fl.json（新臂），退回 summary.json federated.comm。"""
    fl = load_json(os.path.join(out, tag, "summary_fl.json")) or {}
    tot = (fl.get("comm") or {}).get("upload_bytes_total")
    if tot:
        return float(tot)
    summ = load_json(os.path.join(out, tag, "summary.json")) or {}
    tot = ((summ.get("federated") or {}).get("comm") or {}).get("upload_bytes_total")
    return float(tot) if tot else None


def official_cells(summ: dict):
    """返回 [5 个 official 逐域 IoU 字符串, 均值字符串]（大小写不敏感匹配域键）。"""
    off = summ.get("eval_official") or {}
    lower = {str(k).strip().lower(): v for k, v in off.items() if isinstance(v, dict)}
    cells, vals = [], []
    for dom in DOM_ORDER:
        m = lower.get(dom.lower()) or {}
        v = m.get("iou_fg")
        cells.append(f4(v))
        if v is not None and float(v) == float(v):
            vals.append(float(v))
    mean = (sum(vals) / len(vals)) if vals else None
    return cells, f4(mean)


def main() -> None:
    ap = argparse.ArgumentParser(description="联邦学习方法对比总表（公共指标）")
    ap.add_argument("--out", default="runs_fed", help="runs_fed 目录")
    ap.add_argument("--extra", default="",
                    help="追加行，格式 tag=显示名,tag2=显示名2")
    ap.add_argument("--md", default="", help="markdown 输出路径（默认 <out>/_diag/fl_compare_table.md）")
    ap.add_argument("--json", default="", help="json 输出路径（默认 <out>/_diag/fl_compare_table.json）")
    args = ap.parse_args()

    arms = list(DEFAULT_ARMS)
    for item in (args.extra or "").split(","):
        if "=" in item:
            t, name = item.split("=", 1)
            arms.append((t.strip(), name.strip(), ""))

    rows = []           # markdown 行
    data = {"arms": [], "curves": {}, "fedavg_total_bytes": None}
    # FedAvg 总上行（倍数基准）：优先复跑臂，退回原 u_c1q_fedavg
    base_mb = uplink_total_mb(args.out, "u_c1q_fl_fedavg")
    if base_mb is None:
        base_mb = uplink_total_mb(args.out, "u_c1q_fedavg")
    data["fedavg_total_bytes"] = base_mb

    for tag, name, note in arms:
        summ = load_json(os.path.join(args.out, tag, "summary.json"))
        fl = load_json(os.path.join(args.out, tag, "summary_fl.json")) or {}
        if summ is None and not fl:
            rows.append([name] + ["—"] * 9)
            data["arms"].append({"tag": tag, "name": name, "missing": True})
            continue
        ev = summ.get("eval_avg") or {} if summ else {}
        off_cells, off_mean = official_cells(summ) if summ else (["—"] * 5, "—")
        tot = uplink_total_mb(args.out, tag)
        if tot is not None and base_mb:
            up_cell = "%.1f（%.2f×FedAvg）" % (mb(tot), tot / base_mb)
        elif tot is not None:
            up_cell = "%.1f MB" % mb(tot)
        else:
            up_cell = "—"
        row = [name, f4(ev.get("iou_fg")), f4(ev.get("img_f1")),
               *off_cells, off_mean, up_cell, note]
        rows.append(row)
        data["arms"].append({
            "tag": tag, "name": name, "note": note,
            "iou05_eval": ev.get("iou_fg"), "f105_eval": ev.get("img_f1"),
            "official": {d: (summ.get("eval_official") or {}).get(d) for d in DOM_ORDER}
            if summ else {},
            "uplink_bytes_total": tot})

        # 逐轮曲线
        cv = load_json(os.path.join(args.out, tag, "curve.json"))
        if cv:
            data["curves"][name] = cv

    # ---- markdown ----
    lines = [
        "# 联邦学习方法对比（六方法公共指标）",
        "",
        "| 方法 | IoU@0.5 | F1@0.5 | Columbia | NIST16 | Coverage | DSO | IMD2020 | Off.均值 | 上行总量 | 口径 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "口径：IoU@0.5/F1@0.5 = 五域 test 分片逐域均值（sigmoid>0.5 固定阈值，"
        "与表2 Eval 列同批图）；F1@0.5 为逐图宏平均（与表5 检测器对比同指标）；",
        "Official 各列 = 各数据集官方测试集 IoU（eval_official）；上行总量 = 全程真实累计；",
        "SCAFFOLD 2× 上行为方法固有开销（Δy+Δc）；FedMask 上行 ≈ρ 整模型 + 1bit/参数掩膜；",
        "ASIA-FL 的 τ 与各臂均按同一流程标定/评估，无方法专属指标。",
    ]
    text = "\n".join(lines)

    # 逐轮曲线小节（有 curve.json 的臂）
    if data["curves"]:
        lines2 = ["", "## 逐轮收敛（IoU@0.5 五域均值）", "",
                  "| 轮 | " + " | ".join(data["curves"].keys()) + " |",
                  "|---|" + "---|" * len(data["curves"])]
        n_max = max(len(v) for v in data["curves"].values())
        for i in range(n_max):
            cells = []
            for v in data["curves"].values():
                cells.append(f4(v[i]["iou_mean"]) if i < len(v) else "")
            lines2.append("| %d | " % (i + 1) + " | ".join(cells) + " |")
        text += "\n".join(lines2)

    md = args.md or os.path.join(args.out, "_diag", "fl_compare_table.md")
    os.makedirs(os.path.dirname(md), exist_ok=True)
    with open(md, "w", encoding="utf-8") as f:
        f.write(text + "\n")

    js = args.json or os.path.join(args.out, "_diag", "fl_compare_table.json")
    with open(js, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)

    print(text)
    print("\n已写出：%s\n          %s" % (md, js))


if __name__ == "__main__":
    main()
