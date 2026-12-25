"""生成一份合成数据集 + 临时配置，用于在 CPU 上端到端验证 train_central.py。

只写到系统临时目录，**不碰** G:\\project\\Convnext_our\\data_dir。
三个域刻意造得不一样，好把几个容易踩的分支都走一遍：

  columbia  常规极性，白=篡改
  DSO       常规极性，但混入 3 张全空掩膜（纯真图）
  NIST16    极性翻转（白=未篡改），并混入 2 张纯真图（此时掩膜应当全白）

用法
----
    python fed_tools/_mk_central_smoke.py            # 打印 data_root 与 cfg 路径
    python fed_tools/train_central.py --config <cfg> --tag smokeC --init random \
        --epochs 2 --val-every 1 --device cpu
"""
import os
import sys
import tempfile

import numpy as np
from PIL import Image

N = 20
S = 64

root = tempfile.mkdtemp(prefix="central_smoke_")
rng = np.random.RandomState(0)


def make(dom, n, invert=False, n_empty=0):
    for sub in ("fake", "mask"):
        os.makedirs(os.path.join(dom, sub), exist_ok=True)
    for i in range(n):
        img = (rng.rand(S, S, 3) * 90 + 20).astype(np.uint8)
        m = np.zeros((S, S), np.uint8)
        if i >= n_empty:                      # 前 n_empty 张是纯真图
            y, x = rng.randint(8, 24), rng.randint(8, 24)
            h, w = rng.randint(12, 24), rng.randint(12, 24)
            img[y:y + h, x:x + w] = 235       # 一块"篡改"区域
            m[y:y + h, x:x + w] = 255
        if invert:
            m = 255 - m                       # NIST16：白=未篡改
        Image.fromarray(img, "RGB").save(os.path.join(dom, "fake", "f%02d.png" % i))
        Image.fromarray(m, "L").save(os.path.join(dom, "mask", "f%02d_gt.png" % i))


make(os.path.join(root, "columbia"), N)
make(os.path.join(root, "DSO"), N, n_empty=3)
make(os.path.join(root, "NIST16"), N, invert=True, n_empty=2)

cfg = os.path.join(root, "central_smoke.yaml")
with open(cfg, "w", encoding="utf-8") as fh:
    fh.write("""
project:
  data_root: %s
  run_root: %s
  official_ckpt_dir: %s
  official_ckpt_name: cvnext
model:
  img_size: %d
recipe:
  lr_strategy: [2.0e-4, 1.0e-4]
  learning_step: 2
  num_epochs: 4
  batch_size: 4
  num_workers: 0
  loss_scope: batch
  seed: 40
data:
  domains: [columbia, DSO, NIST16]
  include_authentic: false
  train_frac: 0.7
  admit_frac: 0.15
  min_test: 2
  limit: 0
  seed: 42
server_pretrain:
  sources: []
  epochs: 1
  batch_size: 4
  max_per_epoch: 0
  select_by: bce_bal
federated:
  rounds: 4
  upload_every: 1
  local_epochs: 1
  batch_size: 4
  order: given
  seed: 42
delta:
  stages: [1, 2]
  include_downsample: true
  include_prompt: false
  rho: 0.2
  alpha: 0.5
  signal: delta
  dtype: fp16
  admit_metric: bce_bal
  admit_tau_mode: online
  admit_tau_mult: 1.25
  admit_tau_draws: 4
  admit_tau_every: 1
  admit_tau_floor: 0.0
  admit_tau: 0.001492
  admit_rho: 0.0
  strict: true
eval:
  logit_threshold: false
  with_img_metrics: true
  official: false
  local_upper_bound: false
  batch_size: 2
""" % (root, os.path.join(root, "runs"), os.path.join(root, "ckpt"), S))

print(root)
print(cfg)
