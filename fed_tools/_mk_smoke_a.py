"""生成一份最小可训数据集 + 临时配置，用于在 CPU 上端到端验证方案 A（逐轮重标 τ）。

只写到系统临时目录，不碰 G:\\project\\Convnext_our\\data_dir。
"""
import os
import sys
import tempfile

import numpy as np
from PIL import Image

n = 24
root = tempfile.mkdtemp(prefix="fedA_")
dom = os.path.join(root, "columbia")
for sub in ("fake", "mask"):
    os.makedirs(os.path.join(dom, sub), exist_ok=True)

rng = np.random.RandomState(0)
for i in range(n):
    img = (rng.rand(96, 96, 3) * 255).astype(np.uint8)
    m = np.zeros((96, 96), np.uint8)
    y, x = rng.randint(20, 40), rng.randint(20, 40)
    img[y:y + 30, x:x + 40] = 240          # 一块"篡改"区域
    m[y:y + 30, x:x + 40] = 255
    Image.fromarray(img, "RGB").save(os.path.join(dom, "fake", "f%02d.png" % i))
    Image.fromarray(m, "L").save(os.path.join(dom, "mask", "f%02d_gt.png" % i))

cfg = os.path.join(root, "smokeA.yaml")
with open(cfg, "w", encoding="utf-8") as fh:
    fh.write("""
project:
  data_root: %s
  run_root: %s
  official_ckpt_dir: %s
  official_ckpt_name: cvnext
model:
  img_size: 96
recipe:
  lr_strategy: [2.0e-4, 1.0e-4]
  learning_step: 5
  num_epochs: 2
  batch_size: 4
  num_workers: 0
  loss_scope: batch
  seed: 40
data:
  domains: [columbia]
  include_authentic: false
  train_frac: 0.7
  admit_frac: 0.15
  min_test: 3
  limit: 0
  seed: 42
server_pretrain:
  sources: []
  epochs: 1
  batch_size: 4
  max_per_epoch: 0
  select_by: bce_bal
federated:
  rounds: 2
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
  batch_size: 4
""" % (root, os.path.join(root, "runs"), os.path.join(root, "ckpt")))

print(root)
print(cfg)
