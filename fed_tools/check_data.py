#!/usr/bin/env python
"""只读数据体检：不训练、不写任何东西，只告诉你"这批数据能不能用来训"。

    python fed_tools/check_data.py                 # 看业务线 + 预训练源
    python fed_tools/check_data.py --domains Columbia,NIST16
    python fed_tools/check_data.py --no-pretrain
    python fed_tools/check_data.py --root data_dir/CASIA2 --kind casia   # 单独体检一个源

重点看三列
----------
  掩膜白区占比  0.0x~0.5 → 白=篡改区（Columbia/COVERAGE/DSO 都是）
                0.9+    → 白=未篡改（NIST16 属于这种，原代码对它做了翻转）
                全 0    → 掩膜路径没配对成功，别训
  缺掩膜        不为 0 就是有图配不上掩膜，训练时会被跳过
  非3通道       原实现会在这种图上抛异常（本框架已兼容，但值得知道有多少）
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import imageio.v2 as imageio
import numpy as np

from fed import config as C
from fed import data as Da
from fed import origapi  # noqa: F401  (确保 sys.path 与原仓库一致)
from fed.utils import table


def channel_stats(pairs, n_sample=24):
    step = max(1, len(pairs) // max(1, n_sample))
    bad = []
    for img, _m in pairs[::step]:
        try:
            a = imageio.imread(img)
        except Exception as e:
            bad.append((os.path.basename(img), "读取失败:%s" % type(e).__name__))
            continue
        if a.ndim != 3 or a.shape[-1] != 3:
            bad.append((os.path.basename(img), "shape=%s" % (a.shape,)))
    return bad


def check_one(root: str, kind: str, limit: int = 0) -> int:
    """体检一个任意目录：看清单有没有、掩膜能不能配上、白区占比是多少。

    掩膜"配上了但全空"和"根本没配上"在训练时表现一模一样（都被当成全 0），
    所以这里把前 8 条的解析结果原样打出来，谁对谁错一眼可见。
    """
    if not os.path.isdir(root):
        print("!! 目录不存在：%s" % root)
        return 2
    kind = Da.normalize_kind(kind or os.path.basename(root.rstrip("/\\")))
    if kind not in Da.KINDS:
        print("!! 未知 kind=%r（可选 %s）" % (kind, sorted(Da.KINDS)))
        return 2

    pairs, st = Da.scan_domain(root, "", kind)
    if limit:
        pairs = pairs[:limit]
    print("目录：%s" % root)
    sp_ = Da.KINDS[kind]
    print("kind：%s（篡改图目录 %s；掩膜目录 %s；清单 %s；翻转 %s）"
          % (kind, "/".join(sp_.get("pos") or ["-"]),
             "/".join(sp_.get("mask") or ["-"]), sp_.get("manifest") or "无（按结构扫）",
             "yes" if sp_["flip"] else "no"))
    print("扫到 %d 对（其中真图 %d 条）；缺掩膜 %d 条（已从训练集中剔除）"
          % (len(pairs), st.get("n_auth", 0), st.get("n_missing_mask", 0)))
    if st.get("n_no_image"):
        print("  另有 %d 条清单里的图在磁盘上不存在（只同步了目录结构？）"
              % st["n_no_image"])
    ex = st.get("missing_examples") or []
    if ex:
        print("  缺掩膜示例：%s" % "、".join(ex[:8]))
    if not pairs:
        print("!! 一对都没扫到：%s" % st.get("error", ""))
        return 1

    info = Da.inspect_masks(pairs, n_sample=min(64, len(pairs)))
    bad = channel_stats(pairs)
    print("抽样 %d 张有掩膜的图：白区占比均值 %.4f，全空掩膜 %d 张，非 3 通道 %d 张"
          % (info["n_sample"], info["gt_frac_mean"], info["n_all_empty"], len(bad)))

    from fed.utils import table
    rows = []
    step = max(1, len(pairs) // 8)
    for img, msk in pairs[::step][:8]:
        frac, note = "—", "缺掩膜"
        if msk:
            if os.path.isfile(msk):
                try:
                    raw = imageio.imread(msk)
                    if raw.ndim == 3:
                        raw = raw[..., 0]
                    mk = Da.read_mask(msk)
                    frac = "%.4f" % float((mk > 127).mean())
                    note = "ok"
                    if float(raw.max()) <= 1 and float(raw.max()) > 0:
                        note = "0/1 掩膜，已按 255 归一"
                except Exception as e:
                    note = "读失败 %s" % type(e).__name__
            else:
                note = "路径不存在"
        rows.append([os.path.basename(img), os.path.basename(msk) if msk else "-", frac, note[:30]])
    print("\n掩膜解析抽样：")
    for line in table(["图", "推出来的掩膜", "白区占比", "说明"], rows,
                      rights=[False, False, True, False]):
        print(line)

    if info["gt_frac_mean"] <= 1e-6 and info["n_all_empty"] > 0:
        print("\n!! 掩膜全部/几乎全为空。这比\"没配对上\"更隐蔽：训练照跑、loss 照降，"
              "但模型学的是\"处处没有篡改\"，下游 pred_frac 会远小于 gt_frac。")
        if st.get("n_missing_mask", 0) == 0:
            print("   注：没有缺掩膜记录，说明路径通、文件里就是没有白区。"
                  "看下面的\"掩膜原始像素\"：全 0 就是数据坏了；白区 >0.8 说明极性反了。")
        else:
            print("   注：有 %d 条没配上掩膜（含\"命名规则不认这个后缀\"），按上表的"
                  "\"推出来的掩膜\"改 kind。当前版本已对 `<stem>_gt.*` 做兜底，"
                  "这里仍 >0 才说明真的对不上。" % st.get("n_missing_mask", 0))
    elif st.get("n_missing_mask", 0) > 0:
        print("\n!! 有 %d 条没配上掩膜，这些对按\"掩膜全 0\"参与训练——"
              "会把模型往\"处处无篡改\"拉。" % st.get("n_missing_mask", 0))
    return 0


def mask_raw(pairs, n: int = 3):
    """把掩膜文件的**原始**像素摊开看：到底是"文件全黑"还是"读法不对"。

    `白区占比 0.0000` 有三种截然不同的原因，修法完全不一样：

    - 文件本身全黑               → 数据坏了，重新生成/换数据集；
    - 取值是 0/1 或 1-bit        → 只是尺度问题（本框架已自动归一化到 0/255）；
    - 极性与规则相反（白=背景）  → 改 kind 或加 flip。
    """
    from PIL import Image
    print("\n掩膜原始像素（前 %d 条）：" % n)
    step = max(1, len(pairs) // max(1, n))
    for img, msk in pairs[::step][:n]:
        if not msk or not os.path.isfile(msk):
            print("  %s：缺掩膜" % os.path.basename(img))
            continue
        try:
            im = Image.open(msk)
            a = np.array(im)
            u = np.unique(a)
            print("  %s" % os.path.basename(msk))
            print("    PIL mode=%-4s size=%s | numpy shape=%s dtype=%s"
                  % (im.mode, im.size, a.shape, a.dtype))
            print("    min=%s max=%s mean=%.3f | 唯一值 %d 个%s"
                  % (a.min(), a.max(), float(a.astype(np.float64).mean()), len(u),
                     ("（前 6 个：%s）" % u[:6].tolist()) if len(u) <= 6 else
                     ("（前 6 个：%s …）" % u[:6].tolist())))
            if a.max() <= 1:
                print("    → 取值是 0/1 或 1-bit：本框架会自动当 0/255 处理，"
                      "旧代码会把它读成\"全空掩膜\"")
            elif float((a > 127).mean()) > 0.8:
                print("    → 白区 >80%%：极性可能是\"白=未篡改\"，需要翻转（NIST16 就是这样）")
            elif float((a > 127).mean()) <= 1e-6:
                print("    → 文件本身全黑：这批掩膜没有内容，数据侧的问题")
        except Exception as e:
            print("  %s：读失败 %s" % (os.path.basename(msk), e))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="fed_config.yaml")
    ap.add_argument("--domains", default="")
    ap.add_argument("--limit", type=int, default=0, help="每域只抽样这么多张（0=全量扫清单）")
    ap.add_argument("--no-pretrain", action="store_true")
    ap.add_argument("--root", default="", help="直接体检一个任意目录（不看配置）")
    ap.add_argument("--kind", default="",
                    help="配合 --root：casia/columbia/coverage/dso/nist16/authentic/imd2020")
    ap.add_argument("--inspect", type=int, default=0,
                    help="配合 --root：打印前 N 条掩膜的原始 mode/min/max/唯一值")
    args = ap.parse_args(argv)

    cfg = C.load_config(C.resolve(args.config))
    root = C.resolve(C.get(cfg, "project.data_root"))

    if args.root:
        rc = check_one(C.resolve(args.root), args.kind, args.limit)
        if args.inspect:
            kind = (args.kind or os.path.basename(args.root.rstrip("/\\"))).lower()
            if kind in Da.KINDS:
                pairs, _ = Da.scan_domain(C.resolve(args.root), "", kind)
                if pairs:
                    mask_raw(pairs, args.inspect)
        return rc

    print("数据根：%s" % root)
    if not os.path.isdir(root):
        print("!! 目录不存在")
        return 2

    names = [x.strip() for x in args.domains.split(",") if x.strip()] \
        or list(C.get(cfg, "data.domains") or [])

    rows, notes = [], []
    inc_auth = bool(C.get(cfg, "data.include_authentic", True))
    for name in names:
        # 与 build_domains 一致：先按 data_root，再按项目根（`data_dir/xxx` 写法）；
        # kind 取解析后目录名（大小写不敏感）
        ddir = C.resolve_any(str(name), base=root)
        kind = Da.normalize_kind(os.path.basename(ddir.rstrip("/\\")) or name)
        if kind not in Da.KINDS:
            notes.append("%s（→%s）：未知 kind（可选 %s）" % (name, ddir, sorted(Da.KINDS)))
            continue
        pairs, st = Da.scan_domain(root, name, kind, ddir=ddir, include_auth=inc_auth)
        if args.limit:
            pairs = pairs[: args.limit]
        info = Da.inspect_masks(pairs)
        bad = channel_stats(pairs)
        rows.append([name, kind, len(pairs), info.get("n_masked", 0), info.get("n_auth", 0),
                     st["n_missing_mask"], "%.4f" % info["gt_frac_mean"],
                     info["n_all_empty"], "yes" if Da.KINDS[kind]["flip"] else "no",
                     len(bad), (bad[0][1][:28] if bad else "-")])
        if not st.get("manifest") and pairs:
            notes.append("%s：没有 fake.txt / alllist.txt，按目录结构配对（%s）"
                         % (name, "、".join(st.get("pos_dirs") or ["-"])))
        if not pairs:
            alt = C.resolve(str(name))
            tried = (ddir if os.path.normcase(alt) == os.path.normcase(ddir)
                     else "%s 或 %s" % (ddir, alt))
            if st.get("n_no_image"):
                why = ("清单/目录里有 %d 条，但图文件在磁盘上都不存在"
                       "（可能只同步了目录结构）" % st["n_no_image"])
            elif st.get("n_missing_mask"):
                why = "%d 条都没配到掩膜（查 pos/mask 目录声明）" % st["n_missing_mask"]
            else:
                why = st.get("error") or "目录里没有可用的图"
            notes.append("%s：一张都没扫到（%s；试过 %s）" % (name, why, tried))
        elif not info.get("n_masked", 0):
            notes.append("%s：一条带掩膜的篡改图都没有（只有真图）——%s 目录是空的？"
                         % (name, "/".join(Da.KINDS[kind].get("pos") or ["-"])))
        elif info["gt_frac_mean"] <= 1e-6:
            notes.append("%s：掩膜白区占比为 0，掩膜/配对有问题" % name)
        elif info["gt_frac_mean"] > 0.8 and not Da.KINDS[kind]["flip"]:
            notes.append("%s：白区占比 %.3f 但规则说不翻转 —— 检查极性"
                         % (name, info["gt_frac_mean"]))

    print("\n业务线：")
    for line in table(["业务线", "kind", "张数", "篡改图", "真图", "缺掩膜", "掩膜白区占比",
                       "全空掩膜", "按规则翻转", "非3通道", "示例"], rows,
                      rights=[False, False, True, True, True, True, True, True,
                              False, True, False]):
        print(line)

    if not args.no_pretrain:
        prows = []
        for sp in (C.get(cfg, "server_pretrain.sources") or []):
            kind = Da.normalize_kind(sp.get("kind", "casia"))
            sroot = C.resolve_any(sp["root"], base=root)
            pairs, st = Da.scan_domain(sroot, "", kind, include_auth=inc_auth)
            if args.limit:
                pairs = pairs[: args.limit]
            info = Da.inspect_masks(pairs)
            bad = channel_stats(pairs) if pairs else []
            prows.append([os.path.relpath(sroot, root), kind, len(pairs), st.get("n_missing_mask", 0),
                          "%.4f" % info["gt_frac_mean"], sp.get("weight", 1.0),
                          "yes" if Da.KINDS.get(kind, {}).get("flip") else "no", len(bad)])
            if not pairs:
                notes.append("预训练源 %s：没有数据（%s）" % (sroot, st.get("error", "")))
        print("\n预训练源（可信服务端）：")
        for line in table(["源目录", "kind", "张数", "缺掩膜", "掩膜白区占比", "权重",
                           "按规则翻转", "非3通道"], prows,
                          rights=[False, False, True, True, True, True, False, True]):
            print(line)

    if notes:
        print("\n需要注意：")
        for n in notes:
            print("  - %s" % n)
    else:
        print("\n没发现明显问题。")
    print("\n提示：确认极性后，用 `python fed_train.py --stage probe` 看单个业务线"
          "本地训练时 bce 是否在降，再开正式训练。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
