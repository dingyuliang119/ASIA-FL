# -*- coding: utf-8 -*-
"""SparseViT 官方仓库批量推理适配器（配合 fed_tools/external_qual.py 使用）。

作用：把 <EXP>/samples_flat/*.png 逐张送入官方 SparseViT_Mul 模型，输出与输入同尺寸的
0-1 概率图 <EXP>/raw/SparseViT/<stem>.npy，供 `external_qual.py collect --method SparseViT`
统一收集。预处理复刻其 utils/sparsevit_transforms.py 的 'resize' 分支与 main_test.py：
  Resize(512,512) -> Normalize(ImageNet) -> ToTensorV2；概率图按 main_test.py 用 PIL 缩回原尺寸。

用法（GPU 机；模型默认在 /home/qibing/文档/ding/FL/SparseViT）：
  python fed_tools/ext_infer/infer_sparsevit.py \
      --repo /home/qibing/文档/ding/FL/SparseViT --ckpt /path/checkpoint.pth \
      --input_dir paper/figures/qualitative_external/samples_flat \
      --out_dir   paper/figures/qualitative_external/raw/SparseViT \
      --device cuda
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _prep_resize(im: Image.Image, size: int) -> torch.Tensor:
    """Resize(size,size) -> Normalize(ImageNet) -> tensor 1x3xSxS（与 albu.Resize+Normalize 等价）。"""
    arr = np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(arr.transpose(2, 0, 1).copy()).float().unsqueeze(0)


def main() -> int:
    ap = argparse.ArgumentParser(description="SparseViT batch inference -> per-image prob .npy")
    ap.add_argument("--repo", required=True, help="官方仓库 scu-zjz/SparseViT 的根目录")
    ap.add_argument("--ckpt", required=True, help="SparseViT checkpoint.pth 路径")
    ap.add_argument("--input_dir", required=True, help="输入 PNG 目录（samples_flat）")
    ap.add_argument("--out_dir", required=True, help="输出目录（raw/SparseViT）")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--image_size", type=int, default=512)
    ap.add_argument("--ext", default=".png,.jpg,.jpeg,.bmp,.tif,.tiff")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    if not os.path.isdir(repo):
        raise SystemExit("[sparsevit] --repo 不存在: %s" % repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.chdir(repo)
    from SparseViT_Mul import SparseViT_Mul  # noqa: E402

    model = SparseViT_Mul(img_size=args.image_size)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ck.get("model", ck) if isinstance(ck, dict) else ck
    try:
        model.load_state_dict(state)
        print("[sparsevit] state_dict 已加载（strict）", flush=True)
    except RuntimeError as e:
        msg = model.load_state_dict(state, strict=False)
        print("[sparsevit][警告] strict 加载失败，改用 strict=False；missing=%d unexpected=%d" % (
            len(msg.missing_keys), len(msg.unexpected_keys)), flush=True)
        print("  missing(前5):", msg.missing_keys[:5], flush=True)
        print("  unexpected(前5):", msg.unexpected_keys[:5], flush=True)
        print("  原因:", str(e).splitlines()[0][:200], flush=True)

    device = torch.device(args.device)
    model.to(device).eval()
    if not os.path.isdir(args.input_dir):
        raise SystemExit(
            "[sparsevit] 输入目录不存在: %s（请先在项目根目录运行 bash run_external_qual.sh export）" % args.input_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    exts = tuple(x.strip().lower() for x in args.ext.split(",") if x.strip())
    files = sorted(f for f in os.listdir(args.input_dir)
                   if f.lower().endswith(exts) and os.path.isfile(os.path.join(args.input_dir, f)))
    if not files:
        raise SystemExit("[sparsevit] %s 下没有匹配 %s 的图片" % (args.input_dir, exts))
    dummy = torch.zeros(1, 1, args.image_size, args.image_size, device=device)
    print("[sparsevit] %d 张输入，device=%s，image_size=%d" % (
        len(files), device, args.image_size), flush=True)
    for i, fn in enumerate(files, 1):
        stem = os.path.splitext(fn)[0]
        outp = os.path.join(args.out_dir, stem + ".npy")
        if os.path.isfile(outp) and not args.overwrite:
            print("[sparsevit] skip %s（已存在）" % stem, flush=True)
            continue
        im = Image.open(os.path.join(args.input_dir, fn)).convert("RGB")
        w, h = im.size
        x = _prep_resize(im, args.image_size).to(device)
        with torch.no_grad():
            # 官方 forward 返回 (predict_loss, sigmoid 概率图)；loss 需要 mask，这里传全零占位
            _, prob = model(x, dummy)
        # 与 main_test.py 一致：PIL 把概率图从 512 缩回原尺寸（单通道 float 模式 F，LANCZOS）
        pim = Image.fromarray(prob[0, 0].detach().float().cpu().numpy().astype(np.float32), mode="F")
        p = np.asarray(pim.resize((w, h), Image.LANCZOS), dtype=np.float32)
        np.save(outp, np.clip(p, 0.0, 1.0))
        print("[sparsevit] %d/%d %s -> %s" % (i, len(files), stem, outp), flush=True)
    print("[sparsevit] 完成，输出目录：%s" % args.out_dir, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
