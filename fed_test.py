#!/usr/bin/env python
"""fed_test.py —— 评估联邦训练出来的全局权重（不训练）。

两种口径同时给，方便和你的单机结果对齐：
  ① heldout：本框架三分切分里的 test 分片（admit/train 都没碰过，防泄漏）
  ② official：直接调用原仓库 `IMD_dataloader.eval_dataset_loader_init`，
     在完整测试集上算（和 `test_Convnext_HR.py` 用的是同一批图、同一套命名规则）

用法
----
    python fed_test.py --tag smoke
    python fed_test.py --ckpt runs_fed/smoke/global.pth --official
    python fed_test.py --tag smoke --export          # 导出后可直接 python test_Convnext_HR.py
    python fed_test.py --tag smoke --parity          # 和原 train.validation 的像素准确率对一下
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fed import config as C
from fed import data as Da
from fed import origapi
from fed import utils as U
from fed.server import Server
from fed_train import _eval_loader, avg_over, eval_domains, eval_official


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="评估联邦全局权重")
    ap.add_argument("--config", default="fed_config.yaml")
    ap.add_argument("--tag", default="", help="runs_fed/<tag>")
    ap.add_argument("--ckpt", default="", help="直接指定权重路径")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--domains", default="", help="只评估这些业务线")
    ap.add_argument("--official", action="store_true", default=True,
                    help="同时跑原仓库全量测试集（默认开）")
    ap.add_argument("--no-official", dest="official", action="store_false")
    ap.add_argument("--official-max", type=int, default=None,
                    help="官方测试集只跑前 N 张（0=全量，CPU 上建议 20~50）")
    ap.add_argument("--parity", action="store_true",
                    help="调用原 train.validation 对像素准确率做一次同口径校验")
    ap.add_argument("--export", action="store_true",
                    help="导出到 checkpoint/Convnext_checkpoint/Convnext.pth")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = C.load_config(C.resolve(args.config))
    if args.img_size:
        C.set_(cfg, "model.img_size", args.img_size)
    if args.limit is not None:
        C.set_(cfg, "data.limit", args.limit)
    if args.official_max is not None:
        C.set_(cfg, "eval.official_max", args.official_max)
    if args.domains:
        C.set_(cfg, "data.domains", [x.strip() for x in args.domains.split(",") if x.strip()])

    device = origapi.pick_device(args.device)
    origapi.use_device(device)
    img = int(C.get(cfg, "model.img_size"))
    fp_before = origapi.fingerprint()

    U.hr("联邦权重评估")
    server = Server(cfg, device=str(device),
                    args=origapi.build_args(crop_size=[img, img]))
    root = C.resolve(C.get(cfg, "project.run_root"))
    cand = args.ckpt or os.path.join(root, args.tag, "global.pth")
    if not os.path.isfile(cand):
        alt = os.path.join(root, args.tag, "pretrain.pth")
        if os.path.isfile(alt):
            cand = alt
        else:
            raise SystemExit("找不到权重：%s（先跑 fed_train.py）" % cand)
    server.load(cand)
    print("权重：%s" % cand)

    domains = Da.build_domains(cfg, img, limit=int(C.get(cfg, "data.limit", 0) or 0))

    U.hr("① heldout（本框架 test 分片）")
    held = eval_domains(server, domains, cfg)

    out = {"ckpt": cand, "heldout": held, "avg": avg_over(held)}
    if args.official:
        try:
            out["official"] = eval_official(server, cfg, domains)
        except Exception as e:
            print("[official] 失败：%r" % (e,))

    if args.parity:
        U.hr("② 与原 train.validation 的像素准确率对齐")
        try:
            data_root = C.resolve(C.get(cfg, "project.data_root"))
            cap = int(C.get(cfg, "eval.official_max", 0) or 0)
            acc_their = origapi.official_validation(server.model, server.args, device=device,
                                                    max_images=cap, root=data_root)
            # 原 validation 是 `pred > 0.5` 作用在 logits 上，所以这里也用 logit 口径
            m = _eval_loader(server, origapi.official_loader(
                server.args, origapi.DOMAIN_TAG["nist16"],
                root=data_root, batch_size=1)[0],
                True, max_images=cap)
            print("原 train.validation：%.6f | 本框架同集合 acc：%.6f | 差 %.2e"
                  % (acc_their, m["acc"], abs(acc_their - m["acc"])))
            out["parity"] = {"their_acc": acc_their, "our_acc": m["acc"]}
        except Exception as e:
            print("[parity] 失败（不影响其它结果）：%r" % (e,))

    if args.export:
        d = C.resolve(C.get(cfg, "project.official_ckpt_dir"))
        name = str(C.get(cfg, "project.official_ckpt_name", "Convnext"))
        paths = server.export_official(d, name)
        out["export"] = paths
        print("[export] %s" % paths["state_dict"])
        print("[export] 现在可以直接运行原测试脚本：python test_Convnext_HR.py")

    ok, changed = origapi.watch_ok(fp_before)
    out["fingerprint"] = {"unchanged": ok, "changed": changed}
    dest = os.path.join(os.path.dirname(cand), "eval_report.json")
    U.dump_json(dest, out)
    U.hr("完成")
    print("报告：%s" % dest)
    print("原仓库文件：%s" % ("未被修改" if ok else "有变化 %s" % changed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
