"""把多份 `xdom_table.py` 的 json 合成一份 —— 专为 LODO 的 R3 行。

为什么需要
----------
LODO 的语义是"评估哪个域，就不让它当客户端"，所以 5 次训练各测 1 个域：
    fl_lodo_nist16  → 只测 NIST16
    fl_lodo_columbia→ 只测 columbia
    ...
论文表里 R3 是一行 5 列，每格由**没见过的那个模型**给出。于是要把 5 份
单域 json 并成一份 5 域 json，才能喂给 `paper_table.py`。

⚠ 不要用"5 次都测 5 个域再取平均"来代替：那样每格里 4/5 是模型训练过的域，
均分会把 in-domain 的高分混进来，R3 会被系统性抬高，这行就废了。

用法
----
    python fed_tools/merge_xdom.py --out runs_fed/xdom_r3_lodo.json \
        runs_fed/xdom_fl_lodo_nist16.json runs_fed/xdom_fl_lodo_columbia.json ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(description="合并多份 xdom json（域取并集）")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-dup", action="store_true",
                    help="同一域出现多次时保留后者（默认报错，避免静默覆盖）")
    args = ap.parse_args(argv)

    domains, metas, srcs = {}, [], []
    for p in args.inputs:
        with open(p, encoding="utf-8") as f:
            doc = json.load(f)
        metas.append(doc.get("meta") or {})
        srcs.append(os.path.abspath(p))
        for name, rec in (doc.get("domains") or {}).items():
            if name in domains and not args.allow_dup:
                raise SystemExit("域 %s 在 %s 里重复出现；确认无误后加 --allow-dup" % (name, p))
            domains[name] = rec

    if not domains:
        raise SystemExit("输入里没有任何域，检查上一层的 xdom_table 是否成功")

    meta = dict(metas[0]) if metas else {}
    meta.update({"merged_from": srcs, "n_inputs": len(srcs)})
    # 合并后 ckpt/img/seed 不一致就没法引用，先标出来
    for k in ("ckpt", "img_size", "seed", "threshold"):
        vals = {m.get(k) for m in metas if m.get(k) is not None}
        if len(vals) > 1:
            print("[warn] %s 在各输入间不一致：%s —— 并表后引用要先解释清楚" % (k, vals))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "domains": domains}, f, ensure_ascii=False, indent=2)

    print("合并 %d 份 → %s" % (len(srcs), args.out))
    for name, rec in domains.items():
        print("  %-10s n_tamp=%-4s F1=%-7s IoU=%-7s"
              % (name, rec.get("n_tamp"), rec.get("f1_mean"), rec.get("iou_mean")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
