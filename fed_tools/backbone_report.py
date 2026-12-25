"""backbone_report.py —— 从 `summary.json` 的 pretrain.history 出"主干够不够"的四项指标。

为什么需要它
------------
`[pretrain]` 每轮那行日志有三处读不出结论：

  · 日志打的是**当前轮**，而"主干行不行"问的是**峰值**和**平段**；
  · `cov` 要从 `pred_frac/gt_frac` 现算，日志只给比值、不给历史；
  · 跨 run 的差值只能靠人肉翻 60~400 行。

而"是否满足基本指标"这件事，在 CASIA1(693 训 / 93 验) 上只有四个量真正可读：

  1) iou_fg_t 峰值        只看**篡改图**的前景 IoU，避开 miou 的"全背景也有 0.45"
  2) cov 平段中位          pred_frac/gt_frac。>2 就是"在大面糊"，不是定位不准
  3) precision_t / recall_t 平段中位。只提 prec 不提 rec = 缩回去不报，不是变准
  4) 首破 0.10 的轮次     收敛速度。预训练初始化主要该改善这一项

四个量的口径都写死在下面，改口径就等于改结论，所以别在调用侧偷改。

口径定义（与 fed_config_casia1_unet_quick.yaml 的「判据沿革」一致）
------------------------------------------------------------------
  平段 = `iou_fg_t >= 0.9 * 峰值` 的那些轮次
  平段中位 = 该集合上 cov / precision_t / recall_t 的中位数

用"平段"而不是"最后 N 轮"：过拟合 run（400 轮那份）末段 iou 已掉到 0.13，
拿末段算 cov 会把"过拟合的形态"和"决策层的形态"混在一起。

噪声下限（真实 CASIA1 实测，93 张验证图）
------------------------------------------
  iou_fg_t 平段 sd 0.003~0.017；相邻轮 |Δ| 中位 0.003~0.014、p90 0.041
  cov 平段 sd：base60 0.34、lr2e-4 1.49
  ⇒ iou 差额 <0.03 一律当噪声；cov 差额 <0.35 也不提

用法
----
    python fed_tools/backbone_report.py runs_fed/u_c1q_in1k
    python fed_tools/backbone_report.py runs_fed/u_probe_base60 runs_fed/u_c1q_in1k
    python fed_tools/backbone_report.py runs_fed/*/summary.json --json out.json

给两个以上时，第一份是**参照**，后续每份都与它比并给出判决。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as stats
import sys

PLATEAU = 0.9          # 平段门槛：iou_fg_t >= 0.9 * 峰值
IOU_NOISE = 0.03       # iou 差额的噪声下限
COV_NOISE = 0.35       # cov 差额的噪声下限
CONV_THR = 0.10        # "首破"门槛

# 判据门槛（来自 fed_config_casia1_unet_quick.yaml 的实测表）
GATE_COV = 1.5         # cov 平段中位应降到 1.5 以下
GATE_PREC = 0.30       # precision_t 应提到 0.30 以上
GATE_RECALL = 0.20     # 同时 recall_t 不能塌到 0.20 以下


def _num(v):
    return v if isinstance(v, (int, float)) and v == v else None


def load_run(path: str) -> dict:
    """接受 run 目录 / summary.json 路径，返回算好的指标 + 元信息。"""
    p = path
    if os.path.isdir(p):
        p = os.path.join(p, "summary.json")
    if not os.path.isfile(p):
        raise SystemExit("找不到 %s" % p)
    with open(p, encoding="utf-8") as f:
        j = json.load(f)

    pre = j.get("pretrain") or {}
    hist = pre.get("history") or []
    if not hist:
        raise SystemExit("%s 里没有 pretrain.history（这一跑可能只到 fed/eval 阶段）" % p)

    ious = [_num(e.get("iou_fg_t")) for e in hist]
    got = [v for v in ious if v is not None]
    if not got:
        raise SystemExit("%s 的 history 里没有 iou_fg_t（老版本 server.py 不记这项）" % p)

    peak = max(got)
    peak_ep = ious.index(peak)
    # 3 轮滑动均值峰值。为什么必须和"峰值"并列：真实 CASIA1 上相邻轮 |Δiou| 中位
    # 0.014、p90 0.046，单轮尖峰可以凭空高出 0.02~0.05（u_c1q_rand 的 ep55=0.186 两侧
    # 是 0.128/0.154，全轮中位只有 0.145）。只比峰值等于比运气，所以判决用 MA3。
    _ma = []
    for i in range(len(got)):
        seg = got[max(0, i - 1): i + 2]
        _ma.append(sum(seg) / len(seg))
    ma3 = max(_ma)
    ma3_ep = _ma.index(ma3) + 1
    plateau = [e for e, v in zip(hist, ious) if v is not None and v >= PLATEAU * peak]

    def _cov(e):
        pf, gt = _num(e.get("pred_frac")), _num(e.get("gt_frac"))
        return (pf / gt) if (pf is not None and gt) else None

    def _med(seq):
        seq = [v for v in seq if v is not None]
        return stats.median(seq) if seq else None

    covs = [v for v in (_cov(e) for e in plateau) if v is not None]
    prec = _med([_num(e.get("precision_t")) for e in plateau])
    rec = _med([_num(e.get("recall_t")) for e in plateau])
    first = next((i for i, v in enumerate(ious) if v is not None and v > CONV_THR), None)

    rec_ = j.get("recipe") or {}
    return {
        "path": p,
        "tag": os.path.basename(os.path.dirname(p)),
        "epochs": len(hist),
        "select_by": rec_.get("select_by"),
        "head_mid": rec_.get("head_mid"),
        "init": (j.get("run") or {}).get("init_weights")
                or (j.get("run") or {}).get("pretrain_init"),
        "iou_peak": peak,
        "peak_ep": peak_ep + 1,
        "iou_ma3": ma3,
        "ma3_ep": ma3_ep,
        "iou_med": stats.median(got),
        "cov": _med(covs),
        "prec": prec,
        "recall": rec,
        "first10": first,
        "tr_last": _num(hist[-1].get("tr_iou_fg")),
        "bce_last": _num(hist[-1].get("bce_bal")),
        "n_plateau": len(plateau),
    }


def fmt(v, spec="%.3f", dash="—"):
    return dash if v is None else (spec % v)


def row(r: dict) -> str:
    return ("%-22s %-5s %-4s | %s@ep%-4d | %s | %s | %s | %s / %s | %s | %s"
            % (r["tag"], r["epochs"], fmt(r["head_mid"], "%d"),
               fmt(r["iou_peak"]), r["peak_ep"],
               fmt(r["iou_ma3"]), fmt(r["iou_med"]),
               fmt(r["cov"], "%.2fx"),
               fmt(r["prec"], "%.2f"), fmt(r["recall"], "%.2f"),
               fmt(r["first10"], "ep%d"),
               fmt(r["tr_last"], "%.3f")))


def verdict(r: dict, base: dict | None) -> list:
    """对单份 run 下判决；给了 base 就按差值判，否则按绝对门槛判。"""
    out = []
    cov, prec, rec = r["cov"], r["prec"], r["recall"]
    if base is None:
        if cov is not None:
            out.append(("OK" if cov <= GATE_COV else "未达",
                        "cov %.2fx %s %.1fx" % (cov, "≤" if cov <= GATE_COV else ">", GATE_COV)))
        if prec is not None and rec is not None:
            ok = prec >= GATE_PREC and rec >= GATE_RECALL
            out.append(("OK" if ok else "未达",
                        "prec %.2f %s %.2f，recall %.2f %s %.2f"
                        % (prec, "≥" if prec >= GATE_PREC else "<", GATE_PREC,
                           rec, "≥" if rec >= GATE_RECALL else "<", GATE_RECALL)))
        return out

    # 用 MA3 而不是峰值：单轮尖峰可以把峰值差凭空推到 +0.03 以上
    di = r["iou_ma3"] - base["iou_ma3"]
    out.append(("OK" if di > IOU_NOISE else "噪声",
                "iou MA3 %+.3f（门槛 +%.2f）｜峰值 %+.3f"
                % (di, IOU_NOISE, r["iou_peak"] - base["iou_peak"])))
    if r["cov"] is not None and base["cov"] is not None:
        dc = r["cov"] - base["cov"]
        out.append(("OK" if dc < -COV_NOISE else "噪声",
                    "cov %+.2fx（门槛 -%.2f）" % (dc, COV_NOISE)))
    if r["prec"] is not None and base["prec"] is not None:
        dp = r["prec"] - base["prec"]
        out.append(("OK" if dp > 0.03 else "噪声", "precision %+.2f" % dp))
    if r["recall"] is not None and base["recall"] is not None:
        dr = r["recall"] - base["recall"]
        out.append(("!! 退化" if dr < -0.10 else "噪声", "recall %+.2f" % dr))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="主干基本指标四项（峰值 / cov / prec-rec / 收敛）")
    ap.add_argument("runs", nargs="+", help="run 目录或 summary.json；第一个作参照")
    ap.add_argument("--json", default=None, help="把结果写成 json")
    args = ap.parse_args(argv)

    paths = []
    for a in args.runs:
        paths.extend(sorted(glob.glob(a)) or [a])

    rs = [load_run(p) for p in paths]
    print("口径：平段 = iou_fg_t ≥ %.0f%% 峰值；cov = pred_frac/gt_frac；"
          "prec/recall 取平段中位（仅篡改图）" % (PLATEAU * 100))
    print("噪声下限：iou 差额 <%.2f、cov 差额 <%.2f 一律不提\n" % (IOU_NOISE, COV_NOISE))
    print("%-22s %-5s %-4s | %-13s | %-6s | %-6s | %-6s | %-11s | %-7s | %s"
          % ("run", "轮数", "mid", "iou_fg_t 峰值", "MA3", "全轮中位",
             "cov", "prec/recall", "首破0.10", "tr末"))
    print("-" * 118)
    for i, r in enumerate(rs):
        print(row(r))
        for tag, txt in verdict(r, None if i == 0 else rs[0]):
            print("      %-6s %s" % (tag, txt))
        if i == 0 and len(rs) > 1:
            print("      （以上为参照；以下每份都与它比）")
        if r["select_by"] and r["select_by"] != "iou_fg_t":
            print("      !! select_by=%s：存下的不是 iou_fg_t 最优那轮，峰值仅供参考"
                  % r["select_by"])
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rs, f, ensure_ascii=False, indent=2)
        print("\n写入 %s" % args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
