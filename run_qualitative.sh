#!/usr/bin/env bash
# 五域预测掩膜对比图（论文定性图）一键脚本（GPU 机运行）。
#
# 用法：
#   bash run_qualitative.sh                 # 默认：每域按 A 的逐图 IoU 挑最好的 2 张
#   SELECT=random bash run_qualitative.sh   # 改回固定种子随机抽样
#   PER_DOMAIN=3 bash run_qualitative.sh    # 每域多挑几张
#   DRY=1 bash run_qualitative.sh           # 只打印命令不执行
#   DOMAINS="columbia,NIST16" bash run_qualitative.sh   # 只跑部分域
#
# 产物：paper/figures/qualitative/<域>_panel.png + all_domains.png
#       + qualitative_manifest.json（样例来源与挑选种子，可复现）
# 跑完同步回本机：rsync paper/figures/qualitative
set -euo pipefail
cd "$(dirname "$0")"

CFG=${CFG:-fed_config_casia1_unet_quick_sd.yaml}
PER_DOMAIN=${PER_DOMAIN:-2}
SELECT=${SELECT:-best}
SEED=${SEED:-42}
DOMAINS=${DOMAINS:-columbia,Coverage,DSO,NIST16,IMD2020}
OUT=${OUT:-paper/figures/qualitative}

# ckpt 前置检查（缺了直接报错，别等跑到一半挂）
for ck in runs_fed/u_c1q_in1k/pretrain.pth \
          runs_fed/u_c1q_fedavg/global.pth \
          runs_fed/u_c1q_sd/global.pth \
          runs_fed/u_c1q_central/central.pth; do
  [ -f "$ck" ] || { echo "[缺文件] $ck 不存在"; exit 1; }
done
for d in ${DOMAINS//,/ }; do
  ck="runs_fed/u_c1q_sd_r2/local_${d}.pth"
  [ -f "$ck" ] || echo "[提示] $ck 不存在，$d 的 R2 列将跳过"
done

CMD="python fed_tools/dump_qualitative.py --config $CFG --per-domain $PER_DOMAIN --select $SELECT --seed $SEED --domains $DOMAINS --out $OUT"
if [ "${DRY:-0}" = "1" ]; then echo "[DRY] $CMD"; exit 0; fi
eval "$CMD"

echo
echo "完成。同步回本机（Windows 侧）：paper/figures/qualitative/ 整个目录。"
