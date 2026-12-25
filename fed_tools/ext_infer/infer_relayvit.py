# -*- coding: utf-8 -*-
"""RelayFormer（论文中的 Relay-ViT）批量推理适配器（配合 fed_tools/external_qual.py 使用）。

背景：官方 RelayFormer/infer.py 的 create_model 会调用
    timm.create_model('vit_base_patch16_224', pretrained=use_timm_pretrained, ...)
其中 use_timm_pretrained=True（未传 vit_pretrain_path 时）会去加载 timm 的 ImageNet
预训练权重；在离线机器或新版 timm 下会报
    RuntimeError: shape '[1, 13, 13, -1]' is invalid for input of size ...
但紧接着 infer.py 的 create_model 会执行
    model.load_state_dict(ckpt['model'])
即 image-only.pth 会覆盖全部模型权重，timm 预训练初始化对最终结果没有任何影响。

本适配器在调用官方 create_model 前把 timm.create_model 的 pretrained 强制为 False，
其余完全复用官方 infer.py 的 create_model / InferenceProcessor（输出
<out_dir>/<样例名>/<样例名>_mask.png 等），避免下载与形状不匹配问题。

用法（GPU 机）：
  python fed_tools/ext_infer/infer_relayvit.py \
      --repo /home/qibing/文档/ding/FL/RelayFormer \
      --ckpt /home/qibing/文档/ding/FL/weights/image-only.pth \
      --input_dir /home/qibing/文档/ding/FL/Convnext_our/paper/figures/qualitative_external/samples_flat \
      --out_dir   /home/qibing/文档/ding/FL/Convnext_our/paper/figures/qualitative_external/raw/Relay-ViT \
      --device cuda --input_size 1024 --grid_size 0
"""
from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description="RelayFormer batch inference without timm pretrained download")
    ap.add_argument("--repo", required=True, help="RelayFormer 官方仓库根目录")
    ap.add_argument("--ckpt", required=True, help="image-only.pth 权重路径")
    ap.add_argument("--input_dir", required=True, help="输入目录（samples_flat）")
    ap.add_argument("--out_dir", required=True, help="输出目录（raw/Relay-ViT）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--input_size", type=int, default=1024)
    ap.add_argument("--grid_size", type=int, default=0)
    ap.add_argument("--clip_len", type=int, default=4)
    ap.add_argument("--overlay_alpha", type=float, default=0.3)
    ap.add_argument("--mask_threshold", type=float, default=0.5)
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    ckpt = os.path.abspath(args.ckpt)
    input_dir = os.path.abspath(args.input_dir)
    out_dir = os.path.abspath(args.out_dir)
    if not os.path.isdir(repo):
        raise SystemExit("[relayvit] --repo 不存在: %s" % repo)
    if not os.path.isfile(ckpt):
        raise SystemExit("[relayvit] --ckpt 不存在: %s" % ckpt)
    if not os.path.isdir(input_dir):
        raise SystemExit("[relayvit] 输入目录不存在: %s（请先运行 bash run_external_qual.sh export）" % input_dir)
    os.makedirs(out_dir, exist_ok=True)

    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.chdir(repo)

    import timm

    _orig_create_model = timm.create_model

    def _create_no_pretrained(*a, **kw):
        # 强制不做 timm 预训练加载：权重完全由 image-only.pth 覆盖
        kw["pretrained"] = False
        return _orig_create_model(*a, **kw)

    timm.create_model = _create_no_pretrained

    import infer as relay_infer  # 官方 RelayFormer/infer.py

    print("[relayvit] 构建 RelayFormer（跳过 timm 预训练下载，input_size=%d, grid_size=%d）"
          % (args.input_size, args.grid_size), flush=True)
    model = relay_infer.create_model(ckpt, input_size=args.input_size, grid_size=args.grid_size)
    processor = relay_infer.InferenceProcessor(
        model=model,
        output_dir=out_dir,
        device=args.device,
        overlay_alpha=args.overlay_alpha,
        mask_threshold=args.mask_threshold,
    )
    processor.run(
        data_path=input_dir,
        output_size=(args.input_size, args.input_size),
        clip_len=args.clip_len,
        normalize=True,
    )
    print("[relayvit] 完成，输出目录：%s" % out_dir, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
