#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""res_probe.py —— 提分辨率前，先在 GPU 上量"显存装满没"和"一步多久"。

为什么要有它
------------
`img_size 256 → 512` 的激活显存是 4 倍，bs 是唯一必须跟着改的量。硬猜一个 bs 会两头错：
猜大了跑到第 N 步 OOM（pretrain 没有断点续训，等于把几十小时丢掉）；
猜小了白白多花一倍墙钟，还平白把梯度噪声放大。所以先在 GPU 机上量 2 分钟。

它只做一件事：对每个 (img, bs) 组合，跑 1 步热身 + 3 步前反向，报
  峰值显存 / 单步耗时 / 折算出的单 epoch 与总训练时长。
不建数据集、不算 loss、不落盘权重——所以永远不会污染 runs_fed。

用法（GPU 机）
--------------
    python fed_tools/res_probe.py                            # 默认 256,384,512 × 4,6,8,24
    python fed_tools/res_probe.py --sizes 512 --batches 6,8   # 只量 512 的两档
    python fed_tools/res_probe.py --images 6903 --epochs 300       # 按本次训练规模折算时长
"""

from __future__ import print_function

import argparse
import os
import sys
import time

import torch


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="256,384,512", help="图像边长的候选，逗号分隔")
    ap.add_argument("--gpu-gb", type=float, default=0.0,
                    help="手动指定显存上限（GB）。默认读卡；15 GB 的卡不必填")
    ap.add_argument("--batches", default="4,6,8,24",
                    help="batch 的候选，逗号分隔。含 256/bs24 这一档是刻意的："
                         "它是 v6 实际跑通的配置，量出来就是这台卡的标定锚点")
    ap.add_argument("--images", type=int, default=6903,
                    help="训练集张数（折算 steps/epoch 用；GPU 机 CASIA2 全量是 6903）")
    ap.add_argument("--epochs", type=int, default=300, help="计划跑多少 epoch（折算总时长）")
    ap.add_argument("--warmup", type=int, default=1, help="每档先跑几步热身（默认 1）")
    ap.add_argument("--steps", type=int, default=3, help="计时用多少步（默认 3）")
    ap.add_argument("--ref-s", type=float, default=0.0,
                    help="已知基线：v6 的 s/step（bs 24 @256）。给了就能报倍率")
    a = ap.parse_args(argv)

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from fed import origapi as origapi

    if not torch.cuda.is_available():
        print("[res] 没有 CUDA。这个探针是用来量显存的，CPU 上跑没有意义。")
        return 2
    dev = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    real = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    # 显存被别的进程占着时，total_memory 不变、但可用更少；--gpu-gb 用来按"实际可用"重算余量
    total = float(a.gpu_gb) if a.gpu_gb and a.gpu_gb > 0 else real
    print("[res] GPU: %s  卡上 %.1f GB / 按 %.1f GB 判余量   torch %s / cuda %s"
          % (name, real, total, torch.__version__, torch.version.cuda))
    print("[res] 规模假设：%d 张 / %d epoch" % (a.images, a.epochs), flush=True)

    sizes = [int(x) for x in str(a.sizes).split(",") if x.strip()]
    batches = [int(x) for x in str(a.batches).split(",") if x.strip()]
    rows = []

    print("\n%-6s %-4s %-10s %-10s %-9s %-9s %s"
          % ("img", "bs", "峰值显存", "余量", "s/step", "s/epoch", "总时长"))
    for img in sizes:
        for bs in batches:
            # 每档都重新建模型：避免上一档的碎片/缓存影响下一档的峰值统计
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = origapi.build_model().to(dev).train()
            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-5)
            x = torch.randn(bs, 3, img, img, device=dev)
            try:
                t0 = None
                for i in range(int(a.warmup) + int(a.steps)):
                    opt.zero_grad(set_to_none=True)
                    out = model(x)
                    if isinstance(out, (list, tuple)):
                        out = out[0]
                    # 显存大头是激活，不是 loss，用 sum 当标量做一次真反向就够
                    out.sum().backward()
                    opt.step()
                    torch.cuda.synchronize()
                    if i == int(a.warmup) - 1:
                        t0 = time.time()
                dt = (time.time() - t0) / max(1, int(a.steps))
                peak = torch.cuda.max_memory_allocated() / 1024 ** 3
                steps_per_epoch = max(1, (a.images + bs - 1) // bs)
                s_ep = dt * steps_per_epoch
                rows.append({"img": img, "bs": bs, "peak_gb": peak, "s_step": dt,
                             "s_epoch": s_ep, "total_h": s_ep * a.epochs / 3600.0})
                print("%-6d %-4d %-10s %-10s %-9.3f %-9.1f %.1f h"
                      % (img, bs, "%.2f GB" % peak, "%.0f%%" % (100 * peak / total),
                         dt, s_ep, s_ep * a.epochs / 3600.0), flush=True)
            except RuntimeError as exc:
                msg = str(exc).split("\n")[0]
                if "out of memory" in msg.lower():
                    print("%-6d %-4d OOM" % (img, bs), flush=True)
                else:
                    print("%-6d %-4d 报错：%s" % (img, bs, msg), flush=True)
            finally:
                del model, opt
                try:
                    del x
                except Exception:
                    pass
                torch.cuda.empty_cache()

    if not rows:
        print("\n[res] 一档都没量成：先降 bs 再试。")
        return 1
    # 峰值 85% 以内算安全：cuDNN 的 workspace 与碎片会让"刚好量到"在长跑里 OOM
    safe = [r for r in rows if r["peak_gb"] / total <= 0.85]
    print("\n[res] 建议：")
    if safe:
        best = min(safe, key=lambda r: r["s_epoch"])
        print("  峰值 ≤85%% 的组合里最快的是 img %d / bs %d（%.1f h / %d epoch，峰值 %.2f GB）"
              % (best["img"], best["bs"], best["total_h"], a.epochs, best["peak_gb"]))
    for img in sizes:
        cand = [r for r in safe if r["img"] == img]
        if cand:
            b = max(cand, key=lambda r: r["bs"])
            print("  img %3d：最大可用 bs = %d（峰值 %.2f GB，%.1f h / %d epoch）"
                  % (img, b["bs"], b["peak_gb"], b["total_h"], a.epochs))
    if a.ref_s and a.ref_s > 0:
        r = [x for x in rows if x["img"] == 256] or rows
        print("  以 v6 的 %.3f s/step 为基线：img 512 每步约 %.1f 倍"
              % (a.ref_s, (r[-1]["s_step"] / a.ref_s) if r else float("nan")))
    print("  把选定值同时写进 yaml 的 recipe.batch_size 与 server_pretrain.batch_size")
    print("  （或用 `--pretrain-batch-size N` 覆盖，避免改 yaml 让 config_sha1 变）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
