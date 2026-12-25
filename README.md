# ASIA-FL: Admission-Gated Sparse Incremental Aggregation for Cross-Domain Image Forgery Localization via Federated Learning

Official PyTorch implementation of **ASIA-FL**, a federated learning framework for cross-domain image forgery localization (IFL) that enables privacy-preserving training across institutions without sharing raw forensic data.

ASIA-FL tackles three bottlenecks of applying off-the-shelf FL to dense-prediction tasks:

1. **Heavy communication overhead** — a *Channel-Wise Sparse Increment Module* reorganizes each local update into structured channel-aligned increments and uploads only the top-changed channels, cutting the per-client per-round uplink to **1/23.7** of the full model.
2. **Cross-domain negative transfer** — a *Dual-Threshold Admission Module* lets the server trial-inject each payload into the global model and score it with a continuous **Soft-Dice criterion** on the submitter's own-domain admit shard.
3. **Spurious local-update gains** — updates are accepted only when their gain exceeds a calibrated threshold, otherwise rolled back immediately.

Evaluated on five heterogeneous datasets (CASIA v2, Columbia, Coverage, DSO-1, NIST16), ASIA-FL ranks first among six federated methods (FedAvg, FedProx, SCAFFOLD, FedDyn, FedMask), achieving an official four-domain IoU of **0.4149** (5.9 points above FedAvg) and surpassing recent centralized detectors (TruFor, IML-ViT, Relay-ViT, SparseViT) on Columbia and NIST16.

## Repository structure

```
├── fed/                  # Federated core: server aggregation, admission gating,
│                         # sparse increments (delta), FL baselines, metrics, losses
├── fed_tools/            # Experiment utilities: calibration, ablation, evaluation tools
├── network/              # Network backbones: ConvNeXt variants, decoder, bricks
├── utils/                # Data loading, augmentation, losses, BiFPN
├── fed_train.py          # Main federated training entry
├── fed_train_fl.py       # FL baseline training entry
├── fed_selftest.py       # Self-test utilities
├── fed_config*.yaml      # Experiment configurations
├── run_*.sh              # Reproduction scripts (baselines, ablation, cross-domain eval)
└── 外部方法模型与权重下载地址.md  # Download links for external methods / pretrained weights
```

## Getting started

```bash
# Train ASIA-FL with the paper configuration
python fed_train.py --config fed_paper_spec.yaml

# Run FL baselines (FedAvg / FedProx / SCAFFOLD / FedDyn / FedMask)
bash run_fl_baselines.sh

# Cross-domain evaluation
bash run_xdom_eval.sh
```

> Datasets and pretrained weights are **not** included in this repository. See
> `外部方法模型与权重下载地址.md` for download sources, and place data under `data_dir/`.

## Citation

If you use this code, please cite our paper:

```bibtex
@article{asiafl2026,
  title   = {ASIA-FL: Admission-Gated Sparse Incremental Aggregation for
             Cross-Domain Image Forgery Localization via Federated Learning},
  author  = {},
  journal = {},
  year    = {2026}
}
```

## License

Released under the terms of the [LICENSE](LICENSE).
