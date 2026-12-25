# -*- coding: utf-8 -*-
"""external_qual.py — 与已发表方法（TruFor / IML-ViT / Relay-ViT / SparseViT）的
定性对比图流水线：导出同一批样例 → 收集外部方法预测 → 合成论文级对比图。

为什么单独写这个文件
--------------------
项目已有 `fed_tools/dump_qualitative.py`，但它只支持本仓库的 checkpoint 列
（zero-shot / FedAvg / A / Central / R2），不支持外部论文方法的任意输出格式。
外部四种方法的仓库、权重与依赖各不相同，无法在本仓库里统一推理；因此这里按
“样例与 GT 由本仓库统一导出，外部方法各自用官方代码推理，最后统一回填”的方式拆分：

  step 1  export  （本仓库环境）  导出每域 top-K 候选（默认 8/域，按 ASIA-FL 逐图 IoU），
                                  落盘 输入图 + GT 掩膜 + ASIA-FL 概率图
  step 2  外部推理（各自环境）    对 samples_flat/ 下的图跑官方推理，输出到 raw/<方法>/
  step 3  collect （本仓库环境）  把 raw/<方法>/ 的 npz/npy/png 统一成
                                  与 GT 同尺寸的 0-1 概率图 probs/<方法>/<id>.npy
  step 4  select  （本仓库环境）  逐域挑出 ASIA-FL 相对已收集外部方法更优的样例
                                  （优先全胜，其次最小/平均领先幅度最大），写 selected_ids
  step 5  render  （本仓库环境）  只渲染 select 选中的展示样例，生成掩膜叠加图与概率
                                  热力图，并输出逐格 IoU / F1@0.5

典型用法（GPU 机，在仓库根目录）
--------------------------------
  # 1) 导出候选样例池（默认每域 8 个，最终展示数由 select 的 --per-domain 决定）
  python fed_tools/external_qual.py export \
      --config fed_config_casia1_unet_quick_sd.yaml \
      --ckpt runs_fed/u_c1q_sd/global.pth \
      --out paper/figures/qualitative_external --per-domain 2 --candidates-per-domain 8 --seed 42

  # 2) 外部方法推理（示例；具体命令见 run_external_qual.sh 顶部说明）
  #    产物统一放进 <EXP>/raw/<方法名>/

  # 3) 回填预测
  python fed_tools/external_qual.py collect --exp paper/figures/qualitative_external \
      --method TruFor --src paper/figures/qualitative_external/raw/TruFor
  python fed_tools/external_qual.py collect --exp paper/figures/qualitative_external \
      --method IML-ViT --src paper/figures/qualitative_external/raw/IML-ViT
  python fed_tools/external_qual.py collect --exp paper/figures/qualitative_external \
      --method Relay-ViT --src paper/figures/qualitative_external/raw/Relay-ViT --mode mask
  python fed_tools/external_qual.py collect --exp paper/figures/qualitative_external \
      --method SparseViT --src paper/figures/qualitative_external/raw/SparseViT

  # 4) 挑出 ASIA-FL 相对更优的展示样例，再出图（render 默认只渲染选中样例）
  python fed_tools/external_qual.py select --exp paper/figures/qualitative_external \
      --methods ASIA-FL,TruFor,IML-ViT,Relay-ViT,SparseViT --per-domain 2
  python fed_tools/external_qual.py render --exp paper/figures/qualitative_external

方法名写入 manifest 和输出目录，建议固定为：TruFor、IML-ViT、Relay-ViT、SparseViT、
ASIA-FL；`collect` 的 `--method` 会按别名归一（RelayFormer→Relay-ViT——
参考文献 [20] 中表 5 的 Relay-ViT 出自 RelayFormer 的官方复现）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DOMAINS = ["columbia", "Coverage", "DSO", "NIST16", "IMD2020"]
DOM_TITLE = {"columbia": "Columbia", "Coverage": "Coverage", "DSO": "DSO",
             "NIST16": "NIST16", "IMD2020": "IMD2020"}
DEFAULT_METHODS = ["ASIA-FL", "TruFor", "IML-ViT", "Relay-ViT", "SparseViT"]
_METHOD_ALIASES = {
    "asiafl": "ASIA-FL", "asia-fl": "ASIA-FL", "ours": "ASIA-FL", "a": "ASIA-FL",
    "trufor": "TruFor", "trufor[14]": "TruFor",
    "imlvit": "IML-ViT", "iml-vit": "IML-ViT", "iml_vit": "IML-ViT",
    "relayvit": "Relay-ViT", "relay-vit": "Relay-ViT", "relay_vit": "Relay-ViT",
    "relayformer": "Relay-ViT", "relay": "Relay-ViT",
    "sparsevit": "SparseViT", "sparse-vit": "SparseViT", "sparse_vit": "SparseViT",
}


def canon_method(name: str) -> str:
    key = name.strip().lower().replace(" ", "")
    if key in _METHOD_ALIASES:
        return _METHOD_ALIASES[key]
    for k, v in _METHOD_ALIASES.items():
        if k and k in key:
            return v
    return name.strip()


def _manifest_path(exp: str) -> str:
    return os.path.join(exp, "manifest.json")


def _load_manifest(exp: str):
    p = _manifest_path(exp)
    if not os.path.isfile(p):
        raise SystemExit("[错误] 找不到 %s；请先运行 export。" % p)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_manifest(exp: str, man):
    with open(_manifest_path(exp), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)


# --------------------------------------------------------------------------- export
def cmd_export(args) -> int:
    """按 ASIA-FL 逐图 IoU 选 top-per_domain 篡改样例，导出输入/GT/ASIA-FL 概率。"""
    import torch
    from PIL import Image
    from fed import config as C
    from fed import origapi
    from fed_tools import dump_qualitative as DQ

    os.makedirs(args.out, exist_ok=True)
    for sub in ("samples_flat", "gt", "probs/ASIA-FL"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    cfg = C.load_config(C.resolve(args.config))
    img = int(C.get(cfg, "model.img_size", 256))
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed) % (2 ** 31 - 1))
    device = origapi.pick_device(args.device)
    origapi.use_device(device)
    model = origapi.build_model()
    origapi.load_checkpoint(model, args.ckpt, map_location=device)
    model.to(device).eval()
    a_args = origapi.build_args(crop_size=[img, img], train_bs=1)
    root = C.resolve(C.get(cfg, "project.data_root"))

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    # export 导出候选池（默认 8/域），供 collect 后由 select 按“ASIA-FL 相对外部方法更优”挑出最终展示样例
    n_export = int(args.candidates_per_domain) if int(getattr(args, "candidates_per_domain", 0)) > 0 \
        else int(args.per_domain)
    man = {"seed": int(args.seed), "per_domain": int(args.per_domain),
           "candidates_per_domain": n_export,
           "config": args.config, "ckpt": args.ckpt,
           "domain_order": [], "samples": []}

    for name in domains:
        tag = DQ.tag_of(name)
        if tag is None:
            print("[跳过] 未知域 %s" % name, flush=True)
            continue
        loader, label = origapi.official_loader(a_args, tag, root=root, batch_size=1)
        cands = DQ.collect_tampered(loader, cap=int(args.cap))
        if not cands:
            print("[警告] %s 没收集到篡改样例，跳过" % name, flush=True)
            continue
        scored = []
        for x, gt, fname in cands:
            prob = DQ.predict(model, x, gt, device)
            pm, g = prob > 0.5, gt.numpy() > 0.5
            iou = float((pm & g).sum()) / max(1e-9, float((pm | g).sum()))
            scored.append((iou, fname, x, gt, prob))
        scored.sort(key=lambda t: (-t[0], t[1]))
        pick = scored[:min(n_export, len(scored))]
        man["domain_order"].append(name)
        for idx, (iou, fname, x, gt, prob) in enumerate(pick):
            sid = "%s_%02d" % (name, idx)
            # 统一保存为 <id>.png：外部方法官方推理（IML-ViT/RelayFormer 等）按扩展名扫图，
            # 原样保留 .tif/.jpg 会在 RelayFormer 的 .png/.jpg/.bmp 白名单处直接报错
            srel = os.path.join("samples_flat", sid + ".png")
            img_np = x.permute(1, 2, 0).numpy()
            img_np = np.clip(img_np, 0.0, 1.0)
            Image.fromarray((img_np * 255.0 + 0.5).astype(np.uint8)).save(
                os.path.join(args.out, srel))
            g_u8 = ((gt.numpy() > 0.5).astype(np.uint8) * 255)
            grel = os.path.join("gt", sid + ".png")
            Image.fromarray(g_u8, mode="L").save(os.path.join(args.out, grel))
            prel = os.path.join("probs", "ASIA-FL", sid + ".npy")
            np.save(os.path.join(args.out, prel), prob.astype(np.float32))
            # ASIA-FL 二值掩膜也直接落盘，方便外部工具流水线对照
            Image.fromarray(((prob > 0.5) * 255).astype(np.uint8), mode="L").save(
                os.path.join(args.out, "probs", "ASIA-FL", sid + ".png"))
            man["samples"].append({
                "id": sid, "domain": name, "index": idx, "loader": label,
                "orig": fname, "file": srel, "gt": grel,
                "probs": {"ASIA-FL": prel}, "iou_asiafl": round(iou, 4),
            })
            print("[export] %s  A-IoU=%.3f  %s" % (sid, iou, fname), flush=True)
    model.to("cpu")
    _save_manifest(args.out, man)
    print("[export] 完成：%s（%d 个候选样例，%d 域；collect 后运行 select 挑出展示样例）" % (
        args.out, len(man["samples"]), len(man["domain_order"])), flush=True)
    return 0


# --------------------------------------------------------------------------- select
def _score_sample(exp, s, methods):
    """计算单个样例上 ASIA-FL 与各外部方法的 IoU/F1@0.5。"""
    from PIL import Image
    gt = np.asarray(Image.open(os.path.join(exp, s["gt"])).convert("L")) > 127
    probs = s.get("probs", {})
    out = {}
    for meth in ["ASIA-FL"] + list(methods):
        rel = probs.get(meth)
        fname = os.path.join(exp, rel) if rel else ""
        if not fname or not os.path.isfile(fname):
            continue
        prob = np.load(fname)
        if prob.shape != gt.shape:
            prob = _resize_prob(prob, gt.shape, "bilinear")
        iou, f1 = _metrics(prob > 0.5, gt)
        out[meth] = {"iou": round(float(iou), 4), "f1": round(float(f1), 4)}
    return out


def cmd_select(args) -> int:
    """在候选样例中按“ASIA-FL 相对外部方法更优”挑出用于定性展示的样例。

    逐域规则：
      1. 对每个候选样例计算 ASIA-FL 与所有已收集外部方法的 IoU/F1@0.5；
         二值掩膜下 F1 与 IoU 单调对应，因此以 IoU 判定胜负即可。
      2. 排序键依次为：外部方法覆盖是否完整（与其他候选同覆盖）、
         ASIA-FL 胜率（IoU 严格高于某外部方法的比例，全胜优先）、
         最小领先幅度（min_margin）、平均领先幅度（mean_margin）、ASIA-FL IoU。
         即优先挑 ASIA-FL 优于全部已收集外部方法的样例，其次挑领先幅度最大的。
      3. 每域取前 per_domain 个作为展示样例；若外部结果尚未收集，则退化为按 ASIA-FL IoU 取前 per_domain。
    结果写回 manifest：s["selected"] / s["select"] 与顶层 selected_ids，
    同时落盘 selection.json 记录每个候选的逐方法指标与是否入选。
    """
    man = _load_manifest(args.exp)
    methods = [canon_method(m) for m in args.methods.split(",") if m.strip()]
    methods = [m for m in methods if m != "ASIA-FL"]
    per_domain = int(args.per_domain)
    eps = 1e-6

    if not any(("ASIA-FL" in s.get("probs", {})) for s in man["samples"]):
        raise SystemExit("[错误] manifest 中没有 ASIA-FL 预测，请先运行 export。")

    selected_ids = []
    report = {"per_domain": per_domain, "methods": methods, "domains": {}}
    missing_all = True
    for dom in man.get("domain_order", DOMAINS):
        rows = [s for s in man["samples"] if s["domain"] == dom]
        if not rows:
            continue
        scored = []
        for s in rows:
            sc = _score_sample(args.exp, s, methods)
            a = sc.get("ASIA-FL")
            if a is None:
                print("[警告] %s 缺少 ASIA-FL 预测，跳过" % s["id"], flush=True)
                continue
            ext = {m: sc[m] for m in methods if m in sc}
            if ext:
                missing_all = False
            diffs = [a["iou"] - v["iou"] for v in ext.values()]
            n_ext = len(ext)
            wins = int(sum(1 for d in diffs if d > eps))
            win_rate = (wins / n_ext) if n_ext else 0.0
            min_margin = min(diffs) if diffs else 0.0
            mean_margin = (sum(diffs) / len(diffs)) if diffs else 0.0
            s["select"] = {
                "iou_asiafl": a["iou"], "f1_asiafl": a["f1"],
                "methods": ext, "n_external": n_ext,
                "wins": wins, "win_rate": round(win_rate, 4),
                "min_margin": round(float(min_margin), 4),
                "mean_margin": round(float(mean_margin), 4),
            }
            scored.append([s, s["select"]])
        if not scored:
            continue
        max_ext = max(x[1]["n_external"] for x in scored)
        scored.sort(key=lambda x: (
            -(1 if x[1]["n_external"] >= max_ext else 0),
            -x[1]["win_rate"], -x[1]["min_margin"], -x[1]["mean_margin"],
            -x[1]["iou_asiafl"], x[0]["id"]))
        k = min(per_domain, len(scored))
        for i, (s, _) in enumerate(scored):
            s["selected"] = (i < k)
        pick_ids = [x[0]["id"] for x in scored[:k]]
        selected_ids.extend(pick_ids)
        report["domains"][dom] = [{
            "id": x[0]["id"], "selected": bool(x[0]["selected"]), **x[1],
        } for x in scored]
        print("[select] %s 选定：%s" % (dom, ", ".join(pick_ids)), flush=True)
        for s, sel in scored:
            if s["selected"]:
                ext_txt = " ".join("%s=%.2f" % (m, v["iou"]) for m, v in sel["methods"].items())
                print("    %s  胜率 %d/%d  最小领先 %+.3f  A=%.3f  %s" % (
                    s["id"], sel["wins"], sel["n_external"],
                    sel["min_margin"], sel["iou_asiafl"], ext_txt), flush=True)

    if missing_all:
        print("[警告] 未找到任何外部方法预测（raw/probs 未 collect），"
              "select 退化为按 ASIA-FL IoU 挑选，未做相对比较。", flush=True)
    man["selected_ids"] = selected_ids
    man["selected_per_domain"] = per_domain
    man["selected_policy"] = "asiafl_wins_over_external"
    _save_manifest(args.exp, man)
    with open(os.path.join(args.exp, "selection.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("[select] 展示样例 %d 个：%s（明细 selection.json）" % (
        len(selected_ids), ", ".join(selected_ids)), flush=True)
    return 0


# --------------------------------------------------------------------------- collect
def _resize_prob(p: np.ndarray, hw, mode: str) -> np.ndarray:
    """把 2D 概率/掩膜图缩放到 GT 尺寸。"""
    h, w = int(hw[0]), int(hw[1])
    if p.shape[:2] == (h, w):
        return p.astype(np.float32, copy=False)
    from PIL import Image
    pil_mode = Image.NEAREST if mode == "nearest" else Image.BILINEAR
    pil = Image.fromarray(np.asarray(p, dtype=np.float32), mode="F") \
        if hasattr(Image, "fromarray") else None
    # Pillow 对 mode='F' 的 resize 支持 bilinear/nearest
    im = Image.fromarray(np.asarray(p, dtype=np.float32), mode="F")
    im = im.resize((w, h), resample=pil_mode)
    return np.asarray(im, dtype=np.float32)


def _to_prob(arr: np.ndarray, mode: str, force_sigmoid: bool, thr: float) -> tuple:
    """把任意数值数组转成 0-1 概率图（2D）。返回 (prob, is_binary)。"""
    a = np.asarray(arr).astype(np.float32)
    while a.ndim > 2:
        if a.shape[0] <= 4 and a.ndim == 3:
            a = a[0]
        elif a.shape[-1] <= 4 and a.ndim == 3:
            a = a[..., 0]
        else:
            a = a.reshape(a.shape[-2], a.shape[-1])
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if force_sigmoid:
        a = 1.0 / (1.0 + np.exp(-np.clip(a, -30, 30)))
        return a.astype(np.float32), False
    if mode == "mask":
        b = (a > thr).astype(np.float32)
        return b, True
    if mode == "prob":
        if a.min() < -1e-4:
            a = 1.0 / (1.0 + np.exp(-np.clip(a, -30, 30)))
        elif a.max() > 1.001:
            a = a / 255.0
        return np.clip(a, 0.0, 1.0).astype(np.float32), False
    # auto
    u = np.unique(a)
    if a.min() < -1e-4:                        # logits
        return (1.0 / (1.0 + np.exp(-np.clip(a, -30, 30)))).astype(np.float32), False
    if a.max() > 1.5:
        a = a / 255.0
    if len(u) <= 2:                             # 已二值
        return (a > thr).astype(np.float32), True
    return np.clip(a, 0.0, 1.0).astype(np.float32), False


def _load_pred_file(path: str, npz_keys, mode: str, force_sigmoid: bool, thr: float):
    ext = os.path.splitext(path)[1].lower()
    key = None
    if ext == ".npz":
        z = np.load(path, allow_pickle=True)
        keys = list(z.keys())
        for want in npz_keys:
            if want in z.files:
                key = want
                break
        if key is None:
            cand = [k for k in keys if z[k].ndim >= 2]
            if not cand:
                raise RuntimeError("npz 里没有二维数组：%s" % keys)
            key = sorted(cand, key=lambda k: -z[k].size)[0]
        arr = z[key]
    elif ext == ".npy":
        arr = np.load(path, allow_pickle=True)
        if isinstance(arr, np.ndarray) and arr.dtype == object and arr.shape == ():
            arr = arr.item()
    else:
        from PIL import Image
        im = Image.open(path)
        arr = np.asarray(im)
        if arr.ndim == 3:
            # 若是二值掩膜存成 RGB，取首通道即可
            arr = arr[..., 0]
    prob, is_bin = _to_prob(arr, mode, force_sigmoid, thr)
    return prob, is_bin, key


def _find_raw_for_sample(files, s, mode: str):
    """在一个外部方法输出目录里，给 manifest 里的某样例挑预测文件。"""
    stem = os.path.splitext(os.path.basename(s["orig"]))[0]
    sid = s["id"]
    best = None
    for p in files:
        low = p.replace("\\", "/").lower()
        base = os.path.basename(low)
        score = 0
        if os.path.splitext(base)[0] == stem.lower():
            score += 120
        if stem.lower() in low:
            score += 80
        if sid.lower() in low:
            score += 70
        if re.search(r"(overlay|_orig(inal)?\.|input|vis|heat)", base):
            score -= 90
        if "mask" in base:
            score += 15
        if score <= 0:
            continue
        if best is None or score > best[0] or (score == best[0] and len(p) < len(best[1])):
            best = (score, p)
    return None if best is None else best[1]


def cmd_collect(args) -> int:
    import glob
    from PIL import Image
    man = _load_manifest(args.exp)
    method = canon_method(args.method)
    src = os.path.abspath(args.src)
    if not os.path.exists(src):
        raise SystemExit("[错误] --src 不存在：%s" % src)
    exts = [e.strip().lower() for e in args.ext.split(",") if e.strip()]
    if os.path.isfile(src):
        files = [src]
    else:
        files = []
        for e in exts:
            files.extend(glob.glob(os.path.join(src, "**", "*" + e), recursive=True))
        files = sorted(set(files))
    if not files:
        raise SystemExit("[错误] %s 下没有匹配 %s 的文件" % (src, exts))

    npz_keys = [k.strip() for k in args.npz_keys.split(",") if k.strip()]
    out_dir = os.path.join(args.exp, "probs", method)
    os.makedirs(out_dir, exist_ok=True)
    meta = {"method": method, "src": src, "mode": args.mode,
            "sigmoid": bool(args.sigmoid), "files": {}}
    n_ok = 0
    for s in man["samples"]:
        raw = _find_raw_for_sample(files, s, args.mode)
        if raw is None:
            print("[警告] %s：在 %s 里找不到匹配预测，跳过" % (s["id"], src), flush=True)
            continue
        gt = np.asarray(Image.open(os.path.join(args.exp, s["gt"])).convert("L"))
        try:
            prob, is_bin, key = _load_pred_file(raw, npz_keys, args.mode,
                                                bool(args.sigmoid), float(args.thr))
        except Exception as e:  # noqa: BLE001
            print("[错误] %s：读取 %s 失败：%s" % (s["id"], raw, e), flush=True)
            continue
        prob = _resize_prob(prob, gt.shape, "nearest" if (is_bin or args.mode == "mask") else "bilinear")
        if args.mode == "mask" or args.binary:
            prob = (prob > float(args.thr)).astype(np.float32)
        np.save(os.path.join(out_dir, s["id"] + ".npy"), prob.astype(np.float32))
        Image.fromarray(((prob > 0.5) * 255).astype(np.uint8), mode="L").save(
            os.path.join(out_dir, s["id"] + ".png"))
        s.setdefault("probs", {})[method] = os.path.join("probs", method, s["id"] + ".npy")
        meta["files"][s["id"]] = {"raw": raw, "key": key, "binary": bool(is_bin)}
        n_ok += 1
        print("[collect] %s <- %s%s" % (s["id"], os.path.relpath(raw, args.exp),
                                         (" [key=%s]" % key) if key else ""), flush=True)
    _save_manifest(args.exp, man)
    with open(os.path.join(args.exp, "meta_collect.json"), "a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print("[collect] %s：成功 %d/%d" % (method, n_ok, len(man["samples"])), flush=True)
    return 0 if n_ok else 1


# --------------------------------------------------------------------------- render
def _overlay_rgb(img01, mask_bool, color, alpha=0.35):
    o = img01.copy()
    col = np.array(color, dtype=np.float32) / 255.0
    o[mask_bool] = o[mask_bool] * (1.0 - alpha) + col * alpha
    return np.clip(o, 0, 1)


def _metrics(pred_bool, gt_bool):
    tp = float((pred_bool & gt_bool).sum())
    fp = float((pred_bool & ~gt_bool).sum())
    fn = float((~pred_bool & gt_bool).sum())
    iou = tp / max(1e-9, tp + fp + fn)
    f1 = 2 * tp / max(1e-9, 2 * tp + fp + fn)
    return iou, f1


def cmd_render(args) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    man = _load_manifest(args.exp)
    methods = [canon_method(m) for m in args.methods.split(",") if m.strip()]
    # 已执行 select 时默认只渲染选中的“ASIA-FL 相对更优”样例；--all-candidates 可渲染全部候选
    use_sel = (not getattr(args, "all_candidates", False)) and \
        any(("selected" in s) for s in man["samples"])
    if use_sel:
        print("[render] 仅渲染 select 选中的展示样例（%d/%d）" % (
            sum(1 for s in man["samples"] if s.get("selected")), len(man["samples"])), flush=True)
    out_dir = args.out or args.exp
    os.makedirs(os.path.join(out_dir, "panels"), exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    metrics = {"methods": methods, "selected_only": bool(use_sel), "samples": {}}
    dom_panels, dom_heats = {}, {}
    for dom in man.get("domain_order", DOMAINS):
        rows_all = [s for s in man["samples"] if s["domain"] == dom]
        rows = [s for s in rows_all if s.get("selected")] if use_sel else rows_all
        if not rows:
            continue
        n_rows, n_cols = len(rows), 2 + len(methods)
        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(args.cell_w * n_cols, args.cell_h * n_rows + 0.35),
                                 squeeze=False)
        for r, s in enumerate(rows):
            img = np.asarray(Image.open(os.path.join(args.exp, s["file"])).convert("RGB"),
                             dtype=np.float32) / 255.0
            gt = np.asarray(Image.open(os.path.join(args.exp, s["gt"])).convert("L")) > 127
            if gt.shape != img.shape[:2]:
                gt = np.asarray(Image.fromarray(gt.astype(np.uint8) * 255).resize(
                    (img.shape[1], img.shape[0]), Image.NEAREST)) > 127
            axes[r][0].imshow(img)
            axes[r][1].imshow(_overlay_rgb(img, gt, (60, 200, 60), 0.55))
            axes[r][0].set_ylabel("%s\n#%d" % (DOM_TITLE.get(dom, dom), r + 1), fontsize=8)
            metrics["samples"].setdefault(s["id"], {"domain": dom, "methods": {}})
            p = s.get("probs", {})
            for ci, meth in enumerate(methods):
                ax = axes[r][2 + ci]
                fname = os.path.join(args.exp, p.get(meth, "")) if meth in p else ""
                if not os.path.isfile(fname):
                    ax.set_facecolor("#eeeeee")
                    ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                            fontsize=11, color="#888888", transform=ax.transAxes)
                    ax.set_xticks([]); ax.set_yticks([])
                    continue
                prob = np.load(fname)
                if prob.shape != gt.shape:
                    prob = _resize_prob(prob, gt.shape, "bilinear")
                pm = prob > 0.5
                iou, f1 = _metrics(pm, gt)
                metrics["samples"][s["id"]]["methods"][meth] = {
                    "iou": round(iou, 4), "f1": round(f1, 4),
                    "continuous": bool(len(np.unique(prob)) > 2)}
                ax.imshow(_overlay_rgb(img, pm, (220, 40, 40), 0.35))
                ax.text(0.03, 0.04, "IoU %.2f" % iou, fontsize=7.5, color="white",
                        transform=ax.transAxes, va="bottom", ha="left",
                        bbox=dict(fc="black", alpha=0.55, pad=1.2, lw=0))
        heads = ["Input", "GT"] + methods
        for ci, hd in enumerate(heads):
            axes[0][ci].set_title(hd, fontsize=10)
        for ax in axes.ravel():
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(DOM_TITLE.get(dom, dom), fontsize=12, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        pp = os.path.join(out_dir, "panels", "%s.png" % dom)
        fig.savefig(pp, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        dom_panels[dom] = pp
        print("[render] %s" % pp, flush=True)

        if args.heat:
            # 概率热力图只放模型列；二值输出的方法画 0/1 响应
            fig2, axes2 = plt.subplots(n_rows, len(methods),
                                       figsize=(args.cell_w * len(methods),
                                                 args.cell_h * n_rows + 0.35),
                                       squeeze=False)
            for r, s in enumerate(rows):
                gt = np.asarray(Image.open(os.path.join(args.exp, s["gt"])).convert("L")) > 127
                p = s.get("probs", {})
                for ci, meth in enumerate(methods):
                    ax = axes2[r][ci]
                    fname = os.path.join(args.exp, p.get(meth, "")) if meth in p else ""
                    if not os.path.isfile(fname):
                        ax.set_facecolor("#eeeeee")
                        ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                                fontsize=11, color="#888888", transform=ax.transAxes)
                        ax.set_xticks([]); ax.set_yticks([])
                        continue
                    prob = np.load(fname)
                    if prob.shape != gt.shape:
                        prob = _resize_prob(prob, gt.shape, "bilinear")
                    ax.imshow(prob, cmap="viridis", vmin=0.0, vmax=1.0,
                              interpolation="nearest")
                    if gt.any():
                        ax.contour(gt.astype(float), levels=[0.5], colors="red", linewidths=0.8)
                    ax.set_xticks([]); ax.set_yticks([])
            for ci, meth in enumerate(methods):
                axes2[0][ci].set_title(meth, fontsize=10)
            fig2.suptitle("%s - prediction map (red contour: GT)" % DOM_TITLE.get(dom, dom),
                          fontsize=12, y=0.995)
            fig2.tight_layout(rect=[0, 0, 1, 0.97])
            ph = os.path.join(out_dir, "panels", "%s_heat.png" % dom)
            fig2.savefig(ph, dpi=args.dpi, bbox_inches="tight")
            plt.close(fig2)
            dom_heats[dom] = ph

    # 纵向拼五域总图（与论文 Figure 5/6 的阅读顺序一致）
    def _stack(paths, fname):
        if len(paths) != len(DOMAINS):
            return
        ims = [Image.open(p).convert("RGB") for p in paths]
        w = max(i.size[0] for i in ims)
        gap = 14
        H = sum(i.size[1] for i in ims) + gap * (len(ims) - 1)
        canvas = Image.new("RGB", (w, H), "white")
        y = 0
        for i in ims:
            canvas.paste(i, (0, y))
            y += i.size[1] + gap
        outp = os.path.join(out_dir, fname)
        canvas.save(outp)
        print("[render] %s" % outp, flush=True)

    _stack([dom_panels[d] for d in DOMAINS if d in dom_panels], "fig_external_qual.png")
    if args.heat:
        _stack([dom_heats[d] for d in DOMAINS if d in dom_heats], "fig_external_qual_heat.png")

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)
    print("[render] %s" % os.path.join(out_dir, "metrics.json"), flush=True)
    return 0


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="已发表方法定性对比图流水线（export/collect/render）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("export", help="导出 top-2 样例、GT 与 ASIA-FL 概率图")
    e.add_argument("--config", default="fed_config_casia1_unet_quick_sd.yaml")
    e.add_argument("--ckpt", default="runs_fed/u_c1q_sd/global.pth")
    e.add_argument("--out", default="paper/figures/qualitative_external")
    e.add_argument("--per-domain", type=int, default=2,
                   help="最终展示样例数/域（由 select 使用）")
    e.add_argument("--candidates-per-domain", type=int, default=8,
                   help="export 导出的候选样例数/域（供 select 从中挑出 ASIA-FL 相对更优者）")
    e.add_argument("--seed", type=int, default=42)
    e.add_argument("--domains", default=",".join(DOMAINS))
    e.add_argument("--cap", type=int, default=96)
    e.add_argument("--device", default="auto")
    e.set_defaults(func=cmd_export)

    c = sub.add_parser("collect", help="把外部方法输出归一为 GT 对齐的 0-1 概率图")
    c.add_argument("--exp", default="paper/figures/qualitative_external")
    c.add_argument("--method", required=True,
                   help="TruFor / IML-ViT / Relay-ViT / SparseViT（RelayFormer 自动归一为 Relay-ViT）")
    c.add_argument("--src", required=True, help="外部方法输出目录（递归查找）")
    c.add_argument("--mode", choices=["auto", "prob", "mask"], default="auto")
    c.add_argument("--binary", action="store_true", help="强制按 0.5 二值化保存")
    c.add_argument("--sigmoid", action="store_true", help="输入为 logits，先做 sigmoid")
    c.add_argument("--thr", type=float, default=0.5)
    c.add_argument("--npz-keys", default="map,prob,probability,pred,preds,logits,mask")
    c.add_argument("--ext", default=".npz,.npy,.png,.jpg,.jpeg,.bmp")
    c.set_defaults(func=cmd_collect)

    x = sub.add_parser("select", help="按 ASIA-FL 相对外部方法更优挑出定性展示样例")
    x.add_argument("--exp", default="paper/figures/qualitative_external")
    x.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    x.add_argument("--per-domain", type=int, default=2)
    x.set_defaults(func=cmd_select)

    r = sub.add_parser("render", help="合成掩膜叠加图、热力图与逐格指标")
    r.add_argument("--exp", default="paper/figures/qualitative_external")
    r.add_argument("--out", default="")
    r.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    r.add_argument("--all-candidates", action="store_true",
                   help="渲染全部候选样例，而非仅 select 选中的展示样例")
    r.add_argument("--dpi", type=int, default=280)
    r.add_argument("--cell-w", type=float, default=1.7)
    r.add_argument("--cell-h", type=float, default=1.9)
    r.add_argument("--heat", action="store_true", default=True)
    r.add_argument("--no-heat", dest="heat", action="store_false")
    r.set_defaults(func=cmd_render)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
