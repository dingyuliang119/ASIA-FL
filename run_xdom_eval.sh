#!/usr/bin/env bash
# run_xdom_eval.sh —— 论文 T1 的 MVSS 口径评估三组命令一键跑（GPU 机执行）
#
# 产物全是 runs_fed/ 下的小 json（纯推理，不训练），跑完同步回本机做表：
#   python fed_tools/paper_table.py --spec fed_paper_spec.yaml --out-dir paper_tables
#
# 用法：
#   bash run_xdom_eval.sh                 # 三组全跑（已有 json 自动跳过）
#   DRY=1 bash run_xdom_eval.sh           # 只打印命令，不动文件
#   FORCE=1 bash run_xdom_eval.sh         # 已有 json 也重算
#   XGROUPS="1" bash run_xdom_eval.sh      # 只跑第 1 组（R2 逐域）
#   XGROUPS="2" bash run_xdom_eval.sh      # 只跑第 2 组（R0/A/Central/FedAvg/OPEN）
#   XGROUPS="3" bash run_xdom_eval.sh      # 只跑第 3 组（口径对账）
#
# 组成：
#   第 1 组  R2 逐域 MVSS 评估：u_c1q_sd_r2/local_<域>.pth ×5 → 逐域 official
#            （IMD 走 --source split 留出分片）→ merge 成 xdom_u_r2_local.json
#   第 2 组  R0 / A / Central / FedAvg / OPEN：各跑 official 五域 + IMD split → merge
#            成 xdom_u_{r0,sd,central,fedavg,open}.json（fed_paper_spec.yaml 期望的路径）
#   第 3 组  口径 sanity gate：A 的 split iou_mean vs _diag/thr_arms_summary 的 iou05
#            （同批图同阈值，|diff| 应 < 0.01；对不上先查口径再进表）

set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"

OUT=${OUT:-runs_fed}
CFG=${CFG:-fed_config_casia1_unet_quick_sd.yaml}      # 模型结构以 u_c1q（unet 头）线为准
R2_TAG=${R2_TAG:-u_c1q_sd_r2}
XGROUPS=${XGROUPS-"1 2 3"}
FORCE=${FORCE:-0}
DRY=${DRY:-0}

hr() { echo; echo "=================================================================="; echo "$*"; echo "=================================================================="; }
need() { echo "+ $*"; "$@" || exit 1; }
has() { local g; for g in $XGROUPS; do [ "$g" = "$1" ] && return 0; done; return 1; }

# run_xdom <out-name> <ckpt> <xdom_table 其余参数...>
#   已有 json 且 FORCE!=1 → 跳过；DRY 只打印；ckpt 缺失直接停（DRY 除外）
run_xdom() {
  local name=$1 ckpt=$2
  shift 2
  local out="$OUT/$name"
  if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
    echo "[skip] $out 已存在（FORCE=1 重算）"
    return 0
  fi
  if [ "$DRY" = "1" ]; then
    echo "[dry] python fed_tools/xdom_table.py --ckpt $ckpt --config $CFG --out $out $*"
    return 0
  fi
  [ -f "$ckpt" ] || { echo "!! 缺权重 $ckpt"; exit 1; }
  need python fed_tools/xdom_table.py --ckpt "$ckpt" --config "$CFG" --out "$out" "$@"
}

# run_merge <out-name> <输入 json（相对项目根）...>
run_merge() {
  local out="$OUT/$1"
  shift
  if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
    echo "[skip] $out 已存在（FORCE=1 重算）"
    return 0
  fi
  if [ "$DRY" = "1" ]; then
    echo "[dry] python fed_tools/merge_xdom.py --out $out $*"
    return 0
  fi
  need python fed_tools/merge_xdom.py --out "$out" "$@"
}

# ================================================================ 第 1 组：R2 逐域
if has 1; then
  hr "第 1 组  R2 逐域 MVSS 评估（$R2_TAG/local_<域>.pth ×5，IMD 走留出分片）"
  R2D="$OUT/$R2_TAG"
  if [ "$DRY" != "1" ]; then
    for f in local_columbia local_Coverage local_DSO local_NIST16 local_IMD2020; do
      [ -f "$R2D/$f.pth" ] || {
        echo "!! 缺 $R2D/$f.pth"
        echo "   先跑素材臂：ARMS=R2LOCAL bash run_ablation_u.sh"
        exit 1
      }
    done
  fi
  run_xdom xdom_r2_columbia.json "$R2D/local_columbia.pth" --source official --domains columbia --img-size 256 --batch-size 4 --seed 0
  run_xdom xdom_r2_coverage.json "$R2D/local_Coverage.pth" --source official --domains coverage --img-size 256 --batch-size 4 --seed 0
  run_xdom xdom_r2_dso.json      "$R2D/local_DSO.pth"      --source official --domains dso      --img-size 256 --batch-size 4 --seed 0
  run_xdom xdom_r2_nist16.json   "$R2D/local_NIST16.pth"   --source official --domains nist16   --img-size 256 --batch-size 4 --seed 0
  run_xdom xdom_r2_IMD2020.json  "$R2D/local_IMD2020.pth"  --source split    --domains IMD2020  --img-size 256 --batch-size 4 --seed 42
  run_merge xdom_u_r2_local.json \
    "$OUT/xdom_r2_columbia.json" "$OUT/xdom_r2_coverage.json" "$OUT/xdom_r2_dso.json" \
    "$OUT/xdom_r2_nist16.json" "$OUT/xdom_r2_IMD2020.json"
fi

# ============================================ 第 2 组：R0 / A / Central / FedAvg / OPEN
if has 2; then
  hr "第 2 组  R0 / A / Central / FedAvg / OPEN（official 五域 + IMD split → merge）"
  declare -A CK=(
    [r0]="$OUT/u_c1q_in1k/pretrain.pth"
    [sd]="$OUT/u_c1q_sd/global.pth"
    [central]="$OUT/u_c1q_central/central.pth"
    [fedavg]="$OUT/u_c1q_fedavg/global.pth"
    [open]="$OUT/u_c1q_open/global.pth"
  )
  for k in r0 sd central fedavg open; do
    if [ "$DRY" != "1" ] && [ ! -f "${CK[$k]}" ]; then
      echo "!! 缺权重 ${CK[$k]}"; exit 1
    fi
    run_xdom "xdom_u_${k}_official.json" "${CK[$k]}" \
      --source official --domains columbia,coverage,casia,nist16,dso \
      --img-size 256 --batch-size 4 --seed 0
    run_xdom "xdom_imd_${k}.json" "${CK[$k]}" \
      --source split --domains IMD2020 --img-size 256 --batch-size 4 --seed 42
    run_merge "xdom_u_${k}.json" "$OUT/xdom_u_${k}_official.json" "$OUT/xdom_imd_${k}.json"
  done
fi

# ================================================================ 第 3 组：对账
if has 3; then
  hr "第 3 组  口径 sanity gate（A：xdom split iou_mean  vs  thr_arms_summary iou05）"
  run_xdom xdom_sd_split_check.json "$OUT/u_c1q_sd/global.pth" \
    --source split --domains columbia,Coverage,DSO,NIST16 --img-size 256 --batch-size 4 --seed 42
  if [ "$DRY" != "1" ]; then
    need python - "$OUT/xdom_sd_split_check.json" "$OUT/_diag/thr_arms_summary.json" <<'PY'
import json, sys
x = json.load(open(sys.argv[1], encoding="utf-8"))["domains"]
t = json.load(open(sys.argv[2], encoding="utf-8"))["A"]["per_dom"]
bad = []
print(f"{'域':12s} {'xdom_split':>10s} {'thr_iou05':>10s} {'|diff|':>8s}")
for dom in ["columbia", "Coverage", "DSO", "NIST16"]:
    a = x[dom]["iou_mean"]; b = t[dom]["iou05"]; d = abs(a - b)
    if d >= 0.01:
        bad.append(dom)
    print(f"{dom:12s} {a:10.4f} {b:10.4f} {d:8.4f}")
print("== 对账通过：同一批图、同一阈值、同一上采样，口径一致，可进表 =="
      if not bad else f"!! 对账超差（{', '.join(bad)}）：先查 loader 口径，数字别进表")
PY
  fi
fi

hr "完成 —— 同步回本机后生成论文表"
echo "  同步清单（全是小文件）："
echo "    runs_fed/xdom_u_r2_local.json  runs_fed/xdom_u_{r0,sd,central,fedavg,open}.json"
echo "    runs_fed/xdom_r2_*.json  runs_fed/xdom_u_*_official.json  runs_fed/xdom_imd_*.json"
echo "    runs_fed/xdom_sd_split_check.json"
echo "    runs_fed/$R2_TAG/   （如本机还没有这批 local_<域>.pth / local_upper.json）"
echo "  本机：python fed_tools/paper_table.py --spec fed_paper_spec.yaml --out-dir paper_tables"
