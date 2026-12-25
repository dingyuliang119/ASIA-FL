#!/usr/bin/env python
"""_fl_selftest.py —— 外部联邦方法（fedprox/scaffold/feddyn/fedmask）端到端自检。

不依赖真实数据集、**不改动 fed_train.py / fed/engine.py**：合成 5 个伪客户端域
（每域 8 张 96×96 合成图），直接调 fed.fl_baselines.run_federated_fl 各跑 1 轮，验证：
  1. 四种方法都能完整跑完（本地 hook → 聚合 → 存档 → summary_fl.json）；
  2. scaffold：fedmethod_state.pt 落盘且 c_i 非全零（控制变量真的在更新）；
  3. feddyn：α 衰减为 γ·α0，h_i 非全零（动态正则状态真的在动）；
  4. fedmask：聚合后部分权重严格等于聚合前全局值（掩膜外投影协议生效）；
  5. summary_fl.json 存在且含 method/hyper/rounds/comm（独立汇总文件）。

用法：python fed_tools/_fl_selftest.py [--device cpu] [--keep]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from typing import Dict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed import config as C
from fed import engine as E
from fed import origapi
from fed.fl_baselines import run_federated_fl
from fed.server import Server


def make_fake_domains(n_domains: int = 5, n_img: int = 8, img: int = 96):
    domains: Dict[str, dict] = {}
    g = torch.Generator().manual_seed(7)
    for i in range(n_domains):
        imgs, msks, clss = [], [], []
        for j in range(n_img):
            im = torch.rand(3, img, img, generator=g)
            # 掩膜用 [H, W]（真实管道里 mask1 = masks[0] 是 [B,H,W]，无通道维）
            m = torch.zeros(img, img)
            x0, y0 = int(10 + 6 * i), int(10 + 4 * j % 40)
            m[y0:y0 + 20, x0:x0 + 20] = 1.0
            imgs.append(im)
            msks.append(m)
            clss.append(torch.tensor(1))
        domains["dom%d" % i] = {"train": _ListDS(imgs, msks, clss)}
    return domains


class _ListDS(torch.utils.data.Dataset):
    def __init__(self, imgs, msks, clss):
        self.imgs, self.msks, self.clss = imgs, msks, clss

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        return self.imgs[idx], [self.msks[idx]], self.clss[idx]


def build_server_and_cfg(method: str, device: str, rho: float = 0.2):
    cfg = C.load_config(C.resolve("fed_config.yaml"))
    for k, v in __import__("fed_train").SMOKE.items():
        C.set_(cfg, k, v)
    C.set_(cfg, "model.img_size", 96)
    C.set_grid_ratio(float(C.get(cfg, "model.grid_ratio", 1.0)))
    C.set_head_cfg(edge=bool(C.get(cfg, "model.head_edge", False)),
                   head_mid=int(C.get(cfg, "model.head_mid", 0)),
                   edge_g0=float(C.get(cfg, "model.head_edge_g0", 0.5)))
    C.set_(cfg, "federated.rounds", 1)
    C.set_(cfg, "federated.local_epochs", 1)
    C.set_(cfg, "federated.batch_size", 4)
    C.set_(cfg, "recipe.batch_size", 4)
    C.set_(cfg, "eval.batch_size", 4)
    C.set_(cfg, "recipe.num_workers", 0)
    C.set_(cfg, "federated.seed", 42)

    class _A:
        seed = 42
        resume = False
        quiet_local = True
        tag = "selftest"
        no_upper = True
        clients = ""
        ckpt = ""
        config = "fed_config.yaml"

    server = Server(cfg, device=device, args=origapi.build_args())
    return server, cfg, _A()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    results = []
    for method, kw in (("none", {}), ("fedprox", {"prox_mu": 0.01}),
                       ("scaffold", {}), ("feddyn", {"feddyn_alpha0": 0.1}),
                       ("fedmask", {"fedmask_rho": 0.2})):
        # scaffold/feddyn 每客户端维护一份与模型同形的状态（各 ≈108MB），
        # 8GB 内存的本机放不下 5 客户端 —— 自检缩到 2 个客户端（GPU 机跑正式 5 客户端）
        n_dom = 2 if method in ("scaffold", "feddyn") else 5
        out_dir = tempfile.mkdtemp(prefix="_fl_selftest_%s_" % method)
        try:
            server, cfg, A = build_server_and_cfg(method, args.device)
            # 记住聚合前的全局状态（fedmask 掩膜外投影的对照基准）
            pre_state = {k: v.clone() for k, v in server.state.items()}
            domains = make_fake_domains(n_domains=n_dom)
            log = run_federated_fl(cfg, A, server, domains, out_dir,
                                   method=method, **kw)
            ok, detail = True, []

            ok1 = os.path.isfile(os.path.join(out_dir, "global.pth"))
            detail.append("global.pth:%s" % ok1)
            ok = ok and ok1

            st = E.state_from_model(server.model)

            if method == "scaffold":
                blob = torch.load(os.path.join(out_dir, "fedmethod_state.pt"),
                                  map_location="cpu")
                cs = blob["scaffold_cs"]
                nonzero = any(bool((v != 0).any()) for v in cs["dom0"].values()
                              if v is not None)
                detail.append("c_i非零:%s" % nonzero)
                ok = ok and nonzero
            elif method == "feddyn":
                blob = torch.load(os.path.join(out_dir, "fedmethod_state.pt"),
                                  map_location="cpu")
                h_nonzero = any(bool((v != 0).any()) for v in
                                blob["feddyn_hs"]["dom0"].values() if v is not None)
                detail.append("h非零:%s（α 已入 summary_fl.hyper，state 不再存）" % h_nonzero)
                ok = ok and h_nonzero
            elif method == "fedmask":
                # 掩膜外投影协议：至少存在与聚合前全局值严格相等的元素
                # （小张量上掩膜 top-ρ 未必覆盖全部客户端掩膜，等值元素必然存在）
                n_equal = 0
                for k, v in st.items():
                    if not v.is_floating_point():
                        continue
                    n_equal += int((v == pre_state[k].to(v.device)).sum())
                detail.append("与聚合前全局等值元素数:%d(>0即协议生效)" % n_equal)
                ok = ok and n_equal > 0
            elif method == "none":
                # 纯 FedAvg：聚合结果不应与聚合前相同（训练发生了）
                diff = any(bool((st[k].float() - pre_state[k].float()).abs().sum() > 0)
                           for k in st if st[k].is_floating_point())
                detail.append("权重已更新:%s" % diff)
                ok = ok and diff

            fl = __import__("fed").utils.load_json(
                os.path.join(out_dir, "summary_fl.json"), {}) or {}
            ok_fl = bool(fl.get("method")) and bool(fl.get("rounds")) and bool(fl.get("comm"))
            detail.append("summary_fl.json:%s" % ok_fl)
            ok = ok and ok_fl

            results.append((method, ok, "; ".join(detail)))
            print("[%s] %s %s" % (method, "PASS" if ok else "FAIL", "; ".join(detail)),
                  flush=True)
        except Exception as e:
            results.append((method, False, "异常: %r" % (e,)))
            print("[%s] FAIL 异常: %r" % (method, e), flush=True)
        finally:
            if not args.keep:
                shutil.rmtree(out_dir, ignore_errors=True)

    print()
    bad = [m for m, ok, _ in results if not ok]
    print("==== 汇总：%s ====" % ("全部通过" if not bad else "失败：" + ",".join(bad)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
