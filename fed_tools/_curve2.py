# -*- coding: utf-8 -*-
"""同一批 CASIA1 留出图，连续扫阈值：pretrain.pth vs global.pth（联邦 10 轮后）。
给一张 IoU@t 曲线，回答"判决点能不能救回来、救回多少"。"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fed import config as C          # noqa: E402
from fed import data as Da           # noqa: E402
from fed import origapi              # noqa: E402

CFG = "fed_config_casia1_unet_quick.yaml"
CKPTS = [("pretrain.pth", "runs_fed/u_c1q_in1k/pretrain.pth"),
         ("global.pth", "runs_fed/u_c1q_in1k/global.pth")]
THS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99]


def main():
    cfg = C.load_config(CFG)
    img = int(C.get(cfg, "model.img_size", 256))
    ds, info = Da.build_pretrain(cfg, img, verbose=False)
    vt = info["val_tampered"]
    loader = torch.utils.data.DataLoader(vt, batch_size=4, shuffle=False, num_workers=0)

    model = origapi.build_model().eval()
    for name, path in CKPTS:
        origapi.load_checkpoint(model, path)
        probs, gts = [], []
        with torch.no_grad():
            for x, masks, _c in loader:
                lg = model(x)
                if isinstance(lg, (list, tuple)):
                    lg = lg[0]
                if lg.dim() == 4:
                    lg = lg.squeeze(1)
                probs.append(torch.sigmoid(lg).cpu().numpy())
                gts.append((masks[0].cpu().numpy() > 0.5))
        P = np.concatenate(probs)
        G = np.concatenate(gts)
        g = G.ravel()
        print("\n== %s ==  n=%d  gt_frac=%.4f" % (name, P.shape[0], g.mean()))
        print("  %-5s %-7s %-7s %-7s %-7s %-7s" % ("thr", "IoU", "prec", "rec", "cover", "逐图中位"))
        for t in THS:
            p = P > t
            tp = float((p & G).sum())
            fp = float((p & ~G).sum())
            fn = float((~p & G).sum())
            per = []
            for i in range(P.shape[0]):
                pi = P[i] > t
                gi = G[i]
                tpi = float((pi & gi).sum())
                per.append(tpi / max(1e-9, tpi + float((pi & ~gi).sum()) + float((~pi & gi).sum())))
            print("  %-5.2f %-7.4f %-7.3f %-7.3f %-7.2f %-7.4f"
                  % (t, tp / max(1e-9, tp + fp + fn), tp / max(1e-9, tp + fp),
                     tp / max(1e-9, tp + fn), p.mean() / max(1e-9, g.mean()),
                     float(np.median(per))))


if __name__ == "__main__":
    main()
