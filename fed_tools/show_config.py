#!/usr/bin/env python
"""打印一份配置**实际被读到的值**，专门用来定位"yaml 里明明写了、跑起来却是默认值"。

为什么需要它
------------
`fed/config.py` 用点号路径取值（`C.get(cfg, "server_pretrain.select_by", 默认值)`），
**取不到就静默回落默认值，不报错**。所以一旦段名写错（`pretrain:` 而不是
`server_pretrain:`）、键名拼错、或缩进把键挂到了别的父级下面，run 会照常跑完，
只是那些设置全部失效 —— 日志里看不出任何异常，只有 `选模键 bce_bal`、`训练集 IoU —`、
没有 `[@x→y]` 这类"三个诊断同时缺省"的间接痕迹。

实例（2026-12-14）：一行日志同时出现 `select_by=bce_bal` + `train_probe` 缺省 +
`sweep_thr` 关，而仓库里没有一份配置是这么设的 —— 三者恰好都是 `fed/config.py` 的默认值。

它查什么
--------
① 顶层键与 `server_pretrain` / `model` / `recipe` 的子树键名，用来和"应该叫什么"对照；
② 一组关键项**实际读到的值**（走 C.get 的同一路径，与训练代码口径一致）；
③ 有没有"看着像、其实取不到"的近似键名（比如 `pretrain` vs `server_pretrain`）；
④ 由这些值推出的结论：诊断是否齐全、选模键是否依赖探针。

用法
----
    python fed_tools/show_config.py fed_config_casia1_unet_quick.yaml
    python fed_tools/show_config.py your.yaml --diff fed_config_casia1_unet_quick.yaml
"""

from __future__ import annotations

import argparse
import difflib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# 这几项直接决定"日志能不能读出结论"，单独高亮
_CRITICAL = (
    ("server_pretrain.select_by", "选模键（tr_* 需要探针；bce_bal 是默认值）"),
    ("server_pretrain.train_probe", "训练集探针张数（0 → 训练集 IoU 恒为 —）"),
    ("server_pretrain.sweep_thr", "扫阈值（false → 没有 [@x→IoU] 这一段）"),
    ("server_pretrain.epochs", "预训练轮数"),
    ("server_pretrain.val_frac", "验证集占比"),
    ("server_pretrain.val_split", "切分口径（group 才是源图不相交）"),
    ("server_pretrain.include_authentic", "真图是否参与预训练"),
    ("server_pretrain.sources", "训练数据源"),
    ("model.head", "解码头（legacy/unet）"),
    ("model.head_mid", "输出层中间宽度（0=单层 1×1）"),
    ("model.head_edge", "/4 门控分支"),
    ("model.head_edge_g0", "门控起始值"),
    ("recipe.batch_size", "批大小"),
    ("recipe.seed", "随机种子"),
)

# 段名/键名容易写错的对照
_NEAR_MISS = {
    "server_pretrain": ("pretrain", "server", "server_train", "pretrain_server"),
    "select_by": ("select", "select_key", "selectby"),
    "train_probe": ("probe", "train_probes", "trainprobe"),
    "sweep_thr": ("sweep", "sweep_threshold", "sweep_thresh"),
    "head_refine": ("refine", "head_refine_rate"),
    "head_mid": ("headmid", "head_width"),
}


def _fmt(v, limit: int = 70) -> str:
    s = repr(v)
    return s if len(s) <= limit else s[:limit - 4] + "..." + s[-1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="打印配置实际被读到的值（定位静默回落）")
    ap.add_argument("config")
    ap.add_argument("--diff", default="", help="与另一份配置逐项对比语义差异")
    args = ap.parse_args(argv)

    from fed import config as C

    path = C.resolve(args.config)
    if not os.path.isfile(path):
        raise SystemExit("配置文件不存在：%s" % path)
    cfg = C.load_config(path)

    print("\n配置文件：%s" % path)
    print("顶层键  ：%s" % list(cfg.keys()))

    # ① 关键一步：`load_config` 做的是 _deep_merge(DEFAULTS, yaml)，所以**段名写错时
    # 默认的 server_pretrain 也会出现在顶层键里**，看起来像"存在"。只比对合并后的结果
    # 抓不到这种错。必须拿**原始 yaml**（合并前）的键集来比：凡是在合并后存在、但在
    # 原始文件里没有的段/键，其取值 100% 来自默认值。
    import yaml as _yaml
    try:
        raw = _yaml.safe_load(open(path, encoding="utf-8")) or {}
    except Exception as exc:                                      # noqa: BLE001
        print("\n!! yaml 解析失败：%s" % exc)
        return 1
    raw_secs = {k for k, v in raw.items() if isinstance(v, dict)}
    absent = [s for s in ("server_pretrain", "model", "recipe", "delta", "data",
                          "federated", "eval", "project") if s not in raw_secs]
    extra = [s for s in raw_secs if s not in
             ("server_pretrain", "model", "recipe", "delta", "data", "federated",
              "eval", "project")]
    if absent or extra:
        print("\n!! 段名问题（这是「整段失效」最常见的原因）：")
        if absent:
            print("   原始 yaml 里**没有**这些段，它们的值此时全部来自 DEFAULTS：%s" % absent)
        if extra:
            print("   原始 yaml 里有这些**不认识**的段：%s" % extra)
            for s in extra:
                n = len(raw[s]) if isinstance(raw[s], dict) else 0
                print("      `%s:`（%d 个键）不会被任何代码读取 —— 是不是想写 `server_pretrain:`？" % (s, n))

    # 逐段列出"原始文件里有、合并后生效"和"只来自默认值"的键
    for sec in ("server_pretrain", "model", "recipe"):
        rs = raw.get(sec)
        if not isinstance(rs, dict):
            continue
        ms = cfg.get(sec) or {}
        from_default = [k for k in ms if k not in rs]
        if from_default:
            print("   [%s] 这些键原始文件里没写，取值来自默认值：%s" % (sec, from_default))

    # ① 近似键名检查（先做，因为它是"整段失效"最常见的原因）
    top = set(cfg.keys())
    warns = []
    for canon, aliases in _NEAR_MISS.items():
        if canon in top:
            continue
        for a in aliases:
            if a in top:
                warns.append("顶层有 `%s` 但没有 `%s` —— 段名写错了？"
                             "`C.get(cfg, \"%s.xxx\")` 会取不到并静默用默认值" % (a, canon, canon))
    for sec in ("server_pretrain", "model", "recipe", "delta", "data", "federated", "eval"):
        sub = cfg.get(sec)
        if not isinstance(sub, dict):
            continue
        for canon, aliases in _NEAR_MISS.items():
            if canon in sub:
                continue
            for a in aliases:
                if a in sub:
                    warns.append("`%s` 里有 `%s` 但没有 `%s` —— 键名写错了？"
                                 % (sec, a, canon))
    if warns:
        print("\n!! 疑似写错的名字：")
        for w in warns:
            print("   - " + w)

    # ② 实际读到的关键项
    print("\n关键项实际取值（与训练代码同一路径 C.get）：")
    miss = []
    for k, why in _CRITICAL:
        v = C.get(cfg, k, "<缺省>")
        if v == "<缺省>":
            miss.append(k)
        print("  %-38s %-24s %s" % (k, _fmt(v, 30), why))

    # ③ 由取值推出的结论
    print("\n诊断齐全性：")
    sb = C.get(cfg, "server_pretrain.select_by", "<缺省>")
    pk = int(C.get(cfg, "server_pretrain.train_probe", 0) or 0)
    sw = bool(C.get(cfg, "server_pretrain.sweep_thr", False))
    print("  %-30s %s" % ("训练集拟合度（tr_*）",
                          "有（探针 %d 张）" % pk if pk > 0 else
                          "**无** → 日志里 `训练集 IoU` 恒为 —，分不清「没学到」和「背下来了」"))
    print("  %-30s %s" % ("判决点诊断（[@x→IoU]）",
                          "有" if sw else "**无** → 看不到 0.5 判决点是否接近最优"))
    print("  %-30s %s" % ("选模键", str(sb)))
    if isinstance(sb, str) and sb.startswith("tr_") and pk <= 0:
        print("    !! 选模键是 tr_* 但探针为 0：排序键全是 NaN，"
              "_score_tuple 会兜成 -1e18 → 每轮都判「最优」，最后静默存下第 1 轮")
    if sb == "bce_bal" and "server_pretrain.select_by" in miss:
        print("    !! select_by 是**默认值** bce_bal，不是配置里写的 —— 这一段没生效")

    # ④ 与另一份配置的语义差异
    if args.diff:
        import yaml
        other = C.resolve(args.diff)

        def flat(d, pre=""):
            out = {}
            for k, v in (d or {}).items():
                kk = pre + str(k)
                if isinstance(v, dict):
                    out.update(flat(v, kk + "."))
                else:
                    out[kk] = v
            return out

        try:
            fa = flat(cfg)
            fb = flat(yaml.safe_load(open(other, encoding="utf-8")) or {})
        except Exception as exc:                                  # noqa: BLE001
            print("\n[diff] 读不了 %s：%s" % (other, exc))
            return 0
        keys = sorted(set(fa) | set(fb))
        d = [(k, fa.get(k, "<缺省>"), fb.get(k, "<缺省>"))
             for k in keys if fa.get(k, "<缺省>") != fb.get(k, "<缺省>")]
        print("\n与 %s 的语义差异：%d 项" % (os.path.basename(other), len(d)))
        for k, a, b in d:
            print("  %-38s %-22s → %s" % (k, _fmt(a, 20), _fmt(b, 20)))
        if not d:
            print("  完全一致")

    return 0


if __name__ == "__main__":
    sys.exit(main())
