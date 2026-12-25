"""ckpt_compat.py —— 一个 .pth 到底能不能被加载？不能的话，会被谁悄悄吃掉？

为什么需要它
------------
`train.py:58-66` 的加载是**裸 try/except**：

    try:
        FENet_state_dict = torch.load(FENet_weight_path, ...)
        FENet.load_state_dict(FENet_state_dict)
        print('{} weight-loading succeeds: ...')
    except:
        print('{} weight-loading fails')

`load_state_dict` 默认 strict=True —— 缺键、多键、形状不符都会抛异常，但异常被吞掉，
只留一行 "weight-loading fails"，**训练照常开始，用的是随机初始化**。所以"我加载了预训练
权重"这件事，不看日志根本看不出来；而日志也只留一行，很容易被后面几百行淹没。

于是判"这个 ckpt 有没有生效"不能靠印象，只能对键。本工具就做这件事：给出
  · 结构判定（整模型 / 纯主干 / 带 DataParallel 的 `module.` 前缀）
  · 与 NestedUNet(head=legacy|unet) 的 strict 对账：缺什么、多什么、形状对不对
  · 结论：train.py 那一行会打印 succeeds 还是 fails（fails ⇒ 随机初始化训练）

用法
----
    python fed_tools/ckpt_compat.py checkpoint/Convnext_checkpoint/Convnext.pth
    python fed_tools/ckpt_compat.py checkpoint/convnext_t_in1k_base.pth
    python fed_tools/ckpt_compat.py a.pth b.pth --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 纯 timm ConvNeXt 主干独有的键前缀；NestedUNet 里主干挂在 `i_net.` 下
_BACKBONE_ONLY = ("stem.", "stages.", "head.fc.", "head.norm.", "downsample_layers.")
# NestedUNet legacy 头独有的顶层模块（旧的 HamDecoder 那一套）
_LEGACY_HEAD = ("d_layer1", "d_layer2", "d_layer3", "fusion_block", "cls_conv",
                "p_layer2", "p_layer3", "sobel1", "decoder", "attn_block2",
                "compress_hier_feat")


def _load(path: str) -> dict:
    sd = torch.load(path, map_location="cpu")
    for k in ("state_dict", "model", "net"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict) \
                and not all(hasattr(v, "numel") for v in sd[k].values()):
            sd = sd[k]
    if not isinstance(sd, dict):
        raise SystemExit("%s 不是 state_dict（读到 %s）" % (path, type(sd).__name__))
    return {k: v for k, v in sd.items() if hasattr(v, "numel")}


def _strip(k: str, pref: str) -> str:
    return k[len(pref):] if k.startswith(pref) else k


def analyze(path: str) -> dict:
    sd = _load(path)
    keys = list(sd)
    n_mod = sum(k.startswith("module.") for k in keys)
    # 统计要按去掉 module. 之后的键算：带 DataParallel 前缀时 startswith("i_net.") 恒为 0，
    # 会显示成"主干没挂在 i_net 下"——那是个假象。
    n_inet = sum(_strip(k, "module.").startswith("i_net.") for k in keys)
    tops = sorted({_strip(k, "module.").split(".")[0] for k in keys})
    n_params = sum(int(v.numel()) for v in sd.values())

    legacy = any(t in _LEGACY_HEAD for t in tops)
    pure_bb = (not legacy) and any(t in ("stem", "stages", "downsample_layers") for t in tops)
    if legacy:
        kind = "整模型（含 legacy HamDecoder 头）"
    elif pure_bb:
        kind = "纯主干（无解码头）"
    else:
        kind = "整模型（非 legacy 头，如 head=unet）"

    # 与两种头的 NestedUNet 逐一 strict 对账。
    # 两种"挂法"要分开算，混起来会得到相反的结论：
    #   · train.py 在 `FENet = nn.DataParallel(FENet)` **之后**才 load → 只认带 `module.` 的键
    #   · fed 管线（origapi.build_model）不包 DP → 只认不带 `module.` 的键
    from network.ours_ding import NestedUNet
    report = {"kind": kind, "n_keys": len(keys), "n_params": n_params,
              "module_prefix": n_mod == len(keys) and n_mod > 0,
              "i_net_prefix": n_inet, "top_modules": tops, "try": {}}

    def _cmp(ref, got):
        missing = [k for k in ref if k not in got]
        unexpected = [k for k in got if k not in ref]
        shape_bad = [(k, tuple(got[k].shape), tuple(ref[k].shape))
                     for k in ref if k in got and tuple(got[k].shape) != tuple(ref[k].shape)]
        return {"ok": not missing and not unexpected and not shape_bad,
                "missing": missing[:6], "unexpected": unexpected[:6],
                "n_missing": len(missing), "n_unexpected": len(unexpected),
                "shape_bad": shape_bad[:5]}

    for head in ("legacy", "unet"):
        m = NestedUNet(head=head)
        ref_plain = m.state_dict()
        ref_dp = {"module." + k: v for k, v in ref_plain.items()}
        report["try"][head] = {
            "plain": _cmp(ref_plain, sd),   # 不包 DP（fed 管线）
            "dp": _cmp(ref_dp, sd),         # 包了 DP（train.py）
        }
    report["train_py_ok"] = report["try"]["legacy"]["dp"]["ok"]
    report["fed_pipeline_ok"] = report["try"]["legacy"]["plain"]["ok"]
    return report


def _p(t: dict, indent: str = "       ") -> str:
    if t["ok"]:
        return indent + "OK"
    out = []
    if t["n_missing"]:
        out.append(indent + "缺 %d 个键，例：%s" % (t["n_missing"], "、".join(t["missing"][:4])))
    if t["n_unexpected"]:
        out.append(indent + "多 %d 个键，例：%s" % (t["n_unexpected"], "、".join(t["unexpected"][:4])))
    for k, a, b in t["shape_bad"]:
        out.append(indent + "形状不符 %s：ckpt %s vs 模型 %s" % (k, a, b))
    return "\n".join(out)


def show(path: str) -> dict:
    r = analyze(path)
    print("=" * 78)
    print("文件  %s" % path)
    print("      %d 个张量 / %.2fM 参数 | 结构：%s"
          % (r["n_keys"], r["n_params"] / 1e6, r["kind"]))
    print("      前缀：module.=%s，i_net. 键 %d 个"
          % ("有" if r["module_prefix"] else "无", r["i_net_prefix"]))
    print("      顶层模块：%s" % ("、".join(r["top_modules"][:12])
                              + (" …" if len(r["top_modules"]) > 12 else "")))
    for head in ("legacy", "unet"):
        t = r["try"][head]
        print("  → NestedUNet(head=%-6s) 不包 DP（fed 管线）：%s ｜ DataParallel 包装后（train.py）：%s"
              % (head, "OK" if t["plain"]["ok"] else "失败", "OK" if t["dp"]["ok"] else "失败"))
        for tag, key in (("不包 DP", "plain"), ("DP 包装", "dp")):
            if not t[key]["ok"]:
                print("     [%s] %s" % (tag, _p(t[key]).strip().replace("\n", "\n     [%s] " % tag)))
    print()
    # 结论只按这个文件"本来该给谁用"来给。把 train.py 那句无条件印在最上面，
    # 会让一份 head=unet 的初始化文件看起来像"不可用"——实际那条只对 legacy 文件成立。
    if r["kind"].startswith("整模型（非 legacy"):
        print("  结论：这是 head=unet 的初始化文件，fed 管线%s直接 strict 载入"
              % ("**可以**" if r["try"]["unet"]["plain"]["ok"] else "**不能**"))
        print("        用法：python fed_train.py ... --pretrain-init %s" % path)
        print("        （train.py 只认 legacy 头 + module. 前缀的文件，这里不适用）")
    elif "legacy" in r["kind"]:
        print("  结论：这是 legacy 整模型的权重")
        print("        · train.py：%s" % ("能载入（load 在 DataParallel 之后，需 module. 前缀）"
                                        if r["train_py_ok"] else
                                        "载不上 → 只打印 'Convnext weight-loading fails'，"
                                        "随后**以随机初始化继续训练**（train.py:58-66 裸 try/except）"))
        print("        · fed 管线（head=legacy、不包 DP）：%s"
              % ("能载入" if r["try"]["legacy"]["plain"]["ok"] else "载不上"))
        print("        · 它**不能**当 head=unet 的 --pretrain-init（缺 head_unet.*）")
    else:
        print("  结论：结构未被识别为标准形态，请把上面三行发我")
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ckpt 与网络结构对账")
    ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    rs = [show(p) for p in args.ckpt]
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rs, f, ensure_ascii=False, indent=2, default=str)
        print("\n写入 %s" % args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
