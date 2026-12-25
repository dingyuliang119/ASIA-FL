#!/usr/bin/env python
"""把 summary.json 里的逐轮准入记录摊成"参与方名单收缩"报告（方案 B 的配套）。

为什么需要这个工具
------------------
方案 B = **τ 固定、如实报告**。它的结论不在某一行日志里，而在一条曲线上：
第 1 轮进来 3 个、第 4 轮只剩 1 个、第 6 轮挂零…… 这种"参与方逐轮收缩"
是固定 τ 的必然结果（gain 随轮次单调衰减，τ 却是标定那一轮的常数），
必须逐轮列出来，否则只能靠人肉翻 8 轮日志。

产出三张表
----------
① 参与矩阵：行 = 轮次，列 = 业务线，格 = `收 4.47×` / `拒 0.87×`（倍率相对 τ）；
② 逐域汇总：首次参与轮、参与轮数、gain 首→末与衰减率、相对 τ 的 min/中位/max，
   以及标定值对照（标定 gain、标定倍率）——**这一列是"为什么越跑越少"的证据**；
③ 逐轮汇总：参与人数、上行量、RSS、是否有"全军覆没"轮。

用法
----
    python fed_tools/report_rounds.py --tag main              # 读写 runs_fed/main
    python fed_tools/report_rounds.py --tag main --csv        # 额外导出矩阵 CSV
    python fed_tools/report_rounds.py --summary 某处/summary.json

只读 summary.json / calib.json，不改任何实验结果。
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed.utils import f, hr, load_json, table


def _pct(x: float) -> str:
    return "-" if x != x else "%+.1f%%" % (100.0 * x)


def _ratio(gain: float, tau: float) -> float:
    if tau and tau == tau and gain == gain:
        return gain / tau
    return float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--run-root", default="runs_fed")
    ap.add_argument("--summary", default=None, help="直接指定 summary.json 路径")
    ap.add_argument("--csv", action="store_true", help="导出参与矩阵 CSV")
    args = ap.parse_args(argv)

    path = args.summary or os.path.join(args.run_root, args.tag, "summary.json")
    if not os.path.exists(path):
        print("[report] 找不到 %s" % path)
        return 2
    summary = load_json(path, {}) or {}
    fed = summary.get("federated") or {}
    if not fed:
        print("[report] %s 里没有 federated 段（还没跑完 --stage fed？）" % path)
        return 2

    cfg_fed = fed.get("config") or {}
    tau_cfg = float(cfg_fed.get("tau") or 0.0)
    tau_mode = str(cfg_fed.get("tau_mode", "fixed")).lower()
    rounds = [r for r in (fed.get("rounds") or []) if r.get("sync")]
    if not rounds:
        print("[report] federated.rounds 为空")
        return 2

    clients = []
    for r in rounds:
        for rec in r.get("records") or []:
            if rec["client"] not in clients:
                clients.append(rec["client"])

    calib = load_json(os.path.join(os.path.dirname(path), "calib.json"), {}) or {}
    cal_tau = float(calib.get("tau") or 0.0)
    cal_real = {k: float(v.get("real", float("nan")))
                for k, v in (calib.get("per_domain") or {}).items() if isinstance(v, dict)}

    hr("逐轮参与方名单（tag=%s，%s）"
       % (args.tag,
          "τ 每轮在线重标，标定基准 %.6f" % tau_cfg if tau_mode == "online"
          else "τ=%.6f 固定%s" % (tau_cfg, "，标定 τ=%.6f" % cal_tau
                                  if cal_tau and abs(cal_tau - tau_cfg) > 1e-12 else "")))

    # ------------------------------------------------------------ ① 参与矩阵
    mat = {}
    for r in rounds:
        for rec in r.get("records") or []:
            th = float(rec.get("thresh") or tau_cfg or 0.0)
            g = float(rec.get("gain", float("nan")))
            mat[(r["round"], rec["client"])] = {"acc": bool(rec["accepted"]),
                                               "ratio": _ratio(g, th), "gain": g, "thresh": th}

    rows = []
    for r in rounds:
        row = ["%d" % r["round"]]
        for c in clients:
            hit = mat.get((r["round"], c))
            if hit is None:
                row.append("-")
            else:
                row.append("%s %5.2f×" % ("收" if hit["acc"] else "拒", hit["ratio"]))
        row.append("%d/%d" % (int(r.get("n_accepted", 0)), int(r.get("n_clients", len(clients)))))
        rows.append(row)
    for line in table(["轮"] + list(clients) + ["参与"], rows,
                      rights=[False] + [True] * len(clients) + [True]):
        print(line)

    # ------------------------------------------------------------ ② 逐域汇总
    hr("逐域汇总", ch="-")
    rows = []
    for c in clients:
        hits = [mat[(r["round"], c)] for r in rounds if mat.get((r["round"], c))]
        acc = [r["round"] for r in rounds if (mat.get((r["round"], c)) or {}).get("acc")]
        gains = [h["gain"] for h in hits]
        ratios = [h["ratio"] for h in hits if h["ratio"] == h["ratio"]]
        g0 = gains[0] if gains else float("nan")
        g1 = gains[-1] if gains else float("nan")
        decay = (g1 / g0 - 1.0) if (g0 and g0 == g0) else float("nan")
        cg = cal_real.get(c, float("nan"))
        rows.append([c,
                     "%d/%d" % (len(acc), len(hits)),
                     "%d" % acc[0] if acc else "-",
                     "%d" % acc[-1] if acc else "-",
                     f(g0, 6), f(g1, 6), _pct(decay),
                     "%.2f×" % min(ratios) if ratios else "-",
                     "%.2f×" % statistics.median(ratios) if ratios else "-",
                     "%.2f×" % max(ratios) if ratios else "-",
                     f(cg, 6),
                     "%.2f×" % _ratio(cg, cal_tau or tau_cfg) if cg == cg else "-"])
    for line in table(["业务线", "参与轮数", "首次", "末次", "gain首轮", "gain末轮", "衰减",
                       "τ倍min", "τ倍中位", "τ倍max", "标定gain", "标定倍率"], rows,
                      rights=[False] + [True] * 11):
        print(line)
    print("[report] 「衰减」= 末轮/首轮 gain − 1；负数 = 越跑越弱，固定 τ 下这就是名单收缩的根因。")
    print("[report] 「标定倍率」= calib 真增益 / τ。首轮倍率普遍低于它，是因为载荷来自"
          "「pretrain + 1 轮本地训练」后的模型，与标定工况不同 —— 不是符号写反。")

    # ------------------------------------------------------------ ③ 逐轮汇总
    hr("逐轮汇总", ch="-")
    rows, zero_rounds = [], []
    for r in rounds:
        n_acc, n_cli = int(r.get("n_accepted", 0)), int(r.get("n_clients", 0) or 0)
        if n_cli and not n_acc:
            zero_rounds.append(r["round"])
        rss = r.get("rss_gb")
        tau_rd = r.get("tau_round")
        rows.append(["%d" % r["round"], "%d/%d" % (n_acc, n_cli),
                     f(tau_rd, 6) if tau_rd else "-",
                     "%.2f×" % (tau_rd / tau_cfg) if (tau_rd and tau_cfg) else "-",
                     f(r.get("payload_mb", float("nan")), 2) + " MB",
                     ("%.2f GB" % rss) if rss else "-",
                     "·" if n_acc else "全局不变"])
    for line in table(["轮", "参与", "本轮τ", "τ/基准", "上行", "进程RSS", "备注"], rows,
                      rights=[False, True, True, True, True, True, False]):
        print(line)
    if tau_mode == "online":
        print("[report] 「τ/基准」= 本轮重标值 / 标定 0.001492。偏离 1× 越多，说明模型状态"
              "离标定期越远 —— 这正是固定 τ 会失配、必须在线重标的直接证据。")
    _secs = [r["sec"] for r in rounds if r.get("sec")]
    if _secs:
        print("[report] 单轮耗时：均值 %.1f 分钟（%d 轮有记录，合计 %.1f 小时）"
              % (sum(_secs) / len(_secs) / 60.0, len(_secs), sum(_secs) / 3600.0))
    comm = fed.get("comm") or {}
    if comm:
        print("[report] 全流程上行 %.2f MB / FedAvg 口径 %.2f MB（省 %.1f×）"
              % (comm.get("upload_bytes_total", 0) / 1048576.0,
                 comm.get("fedavg_bytes_total", 0) / 1048576.0,
                 comm.get("save_ratio", float("nan"))))

    # ------------------------------------------------------------ 结论行
    hr("方案 %s 结论要点（τ %s）" % ("A" if tau_mode == "online" else "B",
                                    "每轮重标" if tau_mode == "online" else "固定 %.6f" % tau_cfg),
       ch="-")
    ever = [c for c in clients if any((mat.get((r["round"], c)) or {}).get("acc") for r in rounds)]
    never = [c for c in clients if c not in ever]
    stab = [c for c in clients
            if sum(1 for r in rounds if (mat.get((r["round"], c)) or {}).get("acc")) == len(rounds)]
    print("1) 收缩：首轮 %d 个参与 → 末轮 %d 个；%d 个「全军覆没」轮%s"
          % (int(rounds[0].get("n_accepted", 0)), int(rounds[-1].get("n_accepted", 0)),
             len(zero_rounds),
             "（第 %s 轮）" % "、".join(map(str, zero_rounds)) if zero_rounds else ""))
    print("2) 至少参与过一次：%s" % ("、".join(ever) or "（无）"))
    if never:
        print("   全程未参与：%s —— 这些业务线在本实验里等于不存在，论文里要写成"
              "「被准入拒掉」，不能写成「未参与」" % "、".join(never))
    print("3) 全 %d 轮都在：%s" % (len(rounds), "、".join(stab) or "（无，没有一条业务线能全程过闸）"))

    # ------------------------------------------------------------ 导出
    if args.csv:
        out = os.path.join(os.path.dirname(path), "report_admit.csv")
        with open(out, "w", encoding="utf-8-sig") as fh:
            fh.write("round," + ",".join(clients) + ",n_accepted,n_clients\n")
            for r in rounds:
                cells = []
                for c in clients:
                    hit = mat.get((r["round"], c))
                    cells.append("" if hit is None else
                                 "%s%.6f" % ("acc " if hit["acc"] else "rej ", hit["ratio"]))
                fh.write("%d,%s,%d,%d\n" % (r["round"], ",".join(cells),
                                            int(r.get("n_accepted", 0)), int(r.get("n_clients", 0))))
        print("\n[report] 矩阵已导出：%s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
