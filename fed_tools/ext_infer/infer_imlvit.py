# -*- coding: utf-8 -*-
"""IML-ViT 官方仓库批量推理适配器（配合 fed_tools/external_qual.py 使用）。

作用：把 <EXP>/samples_flat/*.png 逐张送入官方 IML-ViT 模型，输出与输入同尺寸的
0-1 概率图 <EXP>/raw/IML-ViT/<stem>.npy，供 `external_qual.py collect --method IML-ViT`
统一收集。不依赖官方 Demo.ipynb，预处理严格复刻其 utils/iml_transforms.py 的 'pad' 分支：
  PadIfNeeded(min_height=1024, min_width=1024, position='top_left', value=0)
  -> Normalize(ImageNet) -> Crop(0,0,1024,1024) -> ToTensorV2

用法（GPU 机；模型默认在 /home/qibing/文档/ding/FL/IML-ViT）：
  python fed_tools/ext_infer/infer_imlvit.py \
      --repo /home/qibing/文档/ding/FL/IML-ViT --ckpt /path/iml-vit_checkpoint.pth \
      --input_dir paper/figures/qualitative_external/samples_flat \
      --out_dir   paper/figures/qualitative_external/raw/IML-ViT \
      --device cuda

说明：官方 iml_vit_model(input_size=1024, predict_head_norm="BN") 默认与 README 的
训练命令一致（--predict_head_norm "BN"）；若权重是别的归一化训练，用 --predict_head_norm 指定。
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys

import numpy as np
import torch
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _prep_pad(arr: np.ndarray, size: int) -> torch.Tensor:
    """复刻 iml_transforms.get_albu_transforms('pad', outputsize=size)。"""
    h, w = arr.shape[:2]
    H, W = max(h, size), max(w, size)
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:h, :w] = arr
    canvas = canvas[:size, :size].astype(np.float32) / 255.0
    x = (canvas - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy()).float().unsqueeze(0)


def main() -> int:
    ap = argparse.ArgumentParser(description="IML-ViT batch inference -> per-image prob .npy")
    ap.add_argument("--repo", required=True, help="官方仓库 SunnyHaze/IML-ViT 的根目录")
    ap.add_argument("--ckpt", required=True, help="iml-vit_checkpoint.pth 路径")
    ap.add_argument("--input_dir", required=True, help="输入 PNG 目录（samples_flat）")
    ap.add_argument("--out_dir", required=True, help="输出目录（raw/IML-ViT）")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--image_size", type=int, default=1024)
    ap.add_argument("--predict_head_norm", default="BN", choices=["BN", "IN", "LN"])
    ap.add_argument("--ext", default=".png,.jpg,.jpeg,.bmp,.tif,.tiff")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    if not os.path.isdir(repo):
        raise SystemExit("[imlvit] --repo 不存在: %s" % repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    # 官方 iml_vit_model.py 内部有 sys.path.append('./modules')，故需切到仓库根目录再导入
    os.chdir(repo)
    from iml_vit_model import iml_vit_model  # noqa: E402

    model = iml_vit_model(input_size=args.image_size,
                          predict_head_norm=args.predict_head_norm)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ck.get("model", ck) if isinstance(ck, dict) else ck
    try:
        model.load_state_dict(state)
        print("[imlvit] state_dict 已加载（strict）", flush=True)
    except RuntimeError as e:
        msg = model.load_state_dict(state, strict=False)
        print("[imlvit][警告] strict 加载失败，改用 strict=False；missing=%d unexpected=%d" % (
            len(msg.missing_keys), len(msg.unexpected_keys)), flush=True)
        print("  missing(前5):", msg.missing_keys[:5], flush=True)
        print("  unexpected(前5):", msg.unexpected_keys[:5], flush=True)
        print("  原因:", str(e).splitlines()[0][:200], flush=True)

    device = torch.device(args.device)
    model.to(device).eval()
    if not os.path.isdir(args.input_dir):
        raise SystemExit(
            "[imlvit] 输入目录不存在: %s（请先在项目根目录运行 bash run_external_qual.sh export）" % args.input_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    exts = tuple(x.strip().lower() for x in args.ext.split(",") if x.strip())
    files = sorted(f for f in os.listdir(args.input_dir)
                   if f.lower().endswith(exts) and os.path.isfile(os.path.join(args.input_dir, f)))
    if not files:
        raise SystemExit("[imlvit] %s 下没有匹配 %s 的图片" % (args.input_dir, exts))
    dummy = torch.zeros(1, 1, args.image_size, args.image_size, device=device)
    print("[imlvit] %d 张输入，device=%s，image_size=%d" % (
        len(files), device, args.image_size), flush=True)
    for i, fn in enumerate(files, 1):
        stem = os.path.splitext(fn)[0]
        outp = os.path.join(args.out_dir, stem + ".npy")
        if os.path.isfile(outp) and not args.overwrite:
            print("[imlvit] skip %s（已存在）" % stem, flush=True)
            continue
        im = np.asarray(Image.open(os.path.join(args.input_dir, fn)).convert("RGB"))
        h, w = im.shape[:2]
        x = _prep_pad(im, args.image_size).to(device)
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            # 官方 forward 需要 masks/edge_masks 计算 loss；这里只取第二个返回值（已 sigmoid 的概率图）
            _, prob, _ = model(x, dummy, dummy)
        prob = prob[0, 0].float()
        if h <= args.image_size and w <= args.image_size:
            # 预处理只做左上角补零，逆变换就是裁回左上角原始 H×W
            p = prob[:h, :w]
        else:
            p = torch.nn.functional.interpolate(
                prob[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        arr = np.clip(p.detach().cpu().numpy().astype(np.float32), 0.0, 1.0)
        np.save(outp, arr)
        print("[imlvit] %d/%d %s -> %s" % (i, len(files), stem, outp), flush=True)
    print("[imlvit] 完成，输出目录：%s" % args.out_dir, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
