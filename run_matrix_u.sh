#!/usr/bin/env bash
# run_matrix_u.sh —— 新实验线（head=unet）正式矩阵，GPU 机一条命令跑完
#
# 与已废弃的 run_fl_matrix.sh 的差别
# ----------------------------------
#   1) 权重一律来自新头（legacy 头 ckpt 在新头上 strict 加载会直接报错，已全部删除）；
#   2) tag 统一 u_ 前缀，旧 tag 不再被任何脚本引用；
#   3) τ 每个 LODO run **各标一次**（`--admit-tau auto` 读该 run 自己的 calib.json）——
#      τ 是模型状态的函数，5 次 LODO 的客户端集合不同，抄一个数过去等于关掉准入门；
#   4) R2 不再单独跑：每次 FL 的 summary 里 `eval_local_upper` 就是它。
#
# 四行对照的分工（缺一行，结论就说不清）
#   R0  零样本：只测不训 → 唯一能与 TruFor/MVSS 基线并排的一行
#   R1  集中式 LODO：同等数据、不走联邦 → 唯一能减出"联邦机制净收益"的对照
#   R2  本地独训：各自为战的下限（自带）
#   R3  联邦 LODO：本文方法
#
# 用法
#   bash run_matrix_u.sh                  # 预训练 → R0 → R3×5 → R1×5 → 出表
#   DRY=1 bash run_matrix_u.sh            # 只打印命令
#   SKIP_PRETRAIN=1 bash run_matrix_u.sh  # 复用已有 runs_fed/u_pretrain_casia1/pretrain.pth
#   CENTRAL=0 bash run_matrix_u.sh        # 不跑 R1（省一半算力，但 T3 会缺一行）
#   ROUNDS=30 bash run_matrix_u.sh        # 看曲线是否还在涨
set -uo pipefail

CFG=${CFG:-fed_config_casia1_unet.yaml}
BASE=${BASE:-runs_fed/u_pretrain_casia1}
OUT=${OUT:-runs_fed}
EPOCHS=${EPOCHS:-400}
ROUNDS=${ROUNDS:-10}
DRY=${DRY:-0}
CENTRAL=${CENTRAL:-1}
SKIP_PRETRAIN=${SKIP_PRETRAIN:-0}
FORCE=${FORCE:-0}

run() {
  echo
  echo "=================================================================="
  echo "+ $*"
  echo "=================================================================="
  [ "$DRY" = "1" ] && return 0
  "$@" || { echo "!! 上一条失败（exit=$?）：后面照跑，但结果会缺行，别当没发生"; }
}

need() {   # 关键步骤：失败就停
  echo
  echo "=================================================================="
  echo "+ $*"
  echo "=================================================================="
  [ "$DRY" = "1" ] && return 0
  "$@" || { echo "!! 上一条失败（exit=$?）：这是关键步骤，停下"; exit 1; }
}

domains_lc() { echo "columbia Coverage DSO NIST16 IMD2020"; }

# ---------------------------------------------------------------- ⓪ 栏杆
if [ "$DRY" != "1" ]; then
  python - <<'PY' || exit 1
import sys, torch
if not torch.cuda.is_available():
    sys.exit("[env] 无 CUDA —— 正式矩阵必须在 GPU 机执行")
p = torch.cuda.get_device_properties(0)
print("[env] GPU %s | %.1f GB" % (p.name, p.total_memory / 1024 ** 3))
PY
  # 数据齐不齐先看：缺掩膜时后面会以"装配起 0/5 条业务线"退出，看着像代码坏了
  python fed_tools/check_version.py --config "$CFG" | tail -5
fi

# ---------------------------------------------------------------- ① 预训练（= R0 的权重来源）
if [ "$SKIP_PRETRAIN" = "1" ] || { [ -f "$BASE/pretrain.pth" ] && [ "$FORCE" != "1" ]; }; then
  echo "[skip] 复用 $BASE/pretrain.pth（要重训给 FORCE=1）"
else
  need python fed_train.py --config "$CFG" --stage pretrain \
      --tag "$(basename "$BASE")" --pretrain-epochs "$EPOCHS"
fi

# 训练完先看三条判据（拟合 / 拟合超报 / 同域留出），不达标就别烧后面 10 次训练
run python fed_tools/grid_report.py "$BASE"

# ---------------------------------------------------------------- ② R0 零样本五域
run python fed_tools/xdom_table.py --ckpt "$BASE/pretrain.pth" --config "$CFG" \
    --source official --domains NIST16,columbia,Coverage,DSO,IMD2020 \
    --img-size 256 --batch-size 4 --seed 0 --out "$OUT/xdom_u_r0.json"

# ---------------------------------------------------------------- ③ R3 联邦 LODO ×5
lodo() {
  local held=$1 clients=$2 tag="u_fl_lodo_${1,,}"
  if [ "$DRY" = "1" ]; then
    echo "[dry] mkdir -p $OUT/$tag && cp $BASE/pretrain.pth $OUT/$tag/pretrain.pth"
  else
    mkdir -p "$OUT/$tag"
    [ -f "$OUT/$tag/pretrain.pth" ] || cp "$BASE/pretrain.pth" "$OUT/$tag/pretrain.pth"
  fi
  # τ 必须本 run 自标：不同 LODO 的客户端集合不同，噪声底不同。
  # ⚠ 必须显式带 --config "$CFG"：calib_tau 的默认是 fed_config.yaml，不是本矩阵的配置
  #   （2026-12-15 主配置已改 soft_dice 判据，不带 --config 会拿旧配置的 bce_bal τ 标定）；
  #   --domains "$clients" 同理：τ 要和本 run 实际参与的业务线同集合标定，别把留出域算进去。
  need python fed_tools/calib_tau.py --config "$CFG" --tag "$tag" --domains "$clients"
  need python fed_train.py --config "$CFG" --stage fed --tag "$tag" \
      --clients "$clients" --rounds "$ROUNDS" --admit-tau auto
  run python fed_tools/xdom_table.py --ckpt "$OUT/$tag/global.pth" --config "$CFG" \
      --source official --domains "$held" --seed 0 --out "$OUT/xdom_$tag.json"
}

lodo columbia "Coverage,DSO,NIST16,IMD2020"
lodo Coverage "columbia,DSO,NIST16,IMD2020"
lodo DSO      "columbia,Coverage,NIST16,IMD2020"
lodo NIST16   "columbia,Coverage,DSO,IMD2020"
lodo IMD2020  "columbia,Coverage,DSO,NIST16"

# 5 份单域 json 并成一份：R3 的每一格都由"没见过该域的模型"给出。
# 不要改成"5 次各测 5 域再平均"—— 那会把 in-domain 高分混进均值。
run python fed_tools/merge_xdom.py --out "$OUT/xdom_u_r3_lodo.json" \
    "$OUT/xdom_u_fl_lodo_columbia.json" "$OUT/xdom_u_fl_lodo_coverage.json" \
    "$OUT/xdom_u_fl_lodo_dso.json" "$OUT/xdom_u_fl_lodo_nist16.json" \
    "$OUT/xdom_u_fl_lodo_imd2020.json"

# ---------------------------------------------------------------- ④ R1 集中式 LODO ×5
if [ "$CENTRAL" = "1" ]; then
  central() {
    local held=$1 clients=$2 tag="u_r1_central_lodo_${1,,}"
    # 曝光对齐：集中式轮数 = ROUNDS × local_epochs（默认 1），与 R3 的总训练量同量级
    run python fed_tools/train_central.py --config "$CFG" --tag "$tag" \
        --init "$BASE/pretrain.pth" --epochs "$ROUNDS" --clients "$clients"
    run python fed_tools/xdom_table.py --ckpt "$OUT/$tag/central.pth" --config "$CFG" \
        --source official --domains "$held" --seed 0 --out "$OUT/xdom_$tag.json"
  }
  central columbia "Coverage,DSO,NIST16,IMD2020"
  central Coverage "columbia,DSO,NIST16,IMD2020"
  central DSO      "columbia,Coverage,NIST16,IMD2020"
  central NIST16   "columbia,Coverage,DSO,IMD2020"
  central IMD2020  "columbia,Coverage,DSO,NIST16"
  run python fed_tools/merge_xdom.py --out "$OUT/xdom_u_r1_central_lodo.json" \
      "$OUT/xdom_u_r1_central_lodo_columbia.json" "$OUT/xdom_u_r1_central_lodo_coverage.json" \
      "$OUT/xdom_u_r1_central_lodo_dso.json" "$OUT/xdom_u_r1_central_lodo_nist16.json" \
      "$OUT/xdom_u_r1_central_lodo_imd2020.json"
else
  echo "[skip] CENTRAL=0：R1 未跑，T3 的『R3−R1』这一行不能引用"
fi

# ---------------------------------------------------------------- ⑤ 出表
run python fed_tools/paper_table.py --spec fed_paper_spec.yaml --out-dir paper_tables

echo
echo "全部结束。先看这几份："
echo "  $BASE/summary.json                     预训练：tr_iou_fg / 拟合 cover / iou_fg_t"
echo "  $OUT/xdom_u_r0.json                    R0 零样本（和基线并排的就这一行）"
echo "  $OUT/xdom_u_r3_lodo.json               R3 联邦 LODO（逐域 vs R0）"
echo "  paper_tables/paper_tables.md           T1/T2/T3"
echo
echo "判据（主干够用的定义）：同域留出 IoU ≥0.35 且 cover ∈[0.9,1.2]、同域 F1 ≥0.5。"
echo "没到这个量级时，任何联邦结论都会被『主干不行』解释掉 —— 先修主干，别急着加轮次。"
