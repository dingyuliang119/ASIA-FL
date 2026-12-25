#!/usr/bin/env bash
# run_fl_baselines.sh —— 联邦学习方法对比实验一键跑（论文 4.2 节补充，GPU 机执行）
#
# 跑什么（一条命令全部完成，断点续跑：已有产物自动跳过）
# ------------------------------------------------------
#   1. 五臂训练（fed_train_fl.py 独立入口，fed_train.py / fed/engine.py 一行未改）：
#        FEDAVG   u_c1q_fl_fedavg    纯 FedAvg 复跑（与四臂同源配置 + 逐轮曲线；
#                                    不碰原 u_c1q_fedavg 臂）
#        FEDPROX  u_c1q_fl_fedprox   近端项 μ=0.01（Karimireddy et al., ICML 2020）
#        SCAFFOLD u_c1q_fl_scaffold  控制变量（同上）；c_i 用真实梯度均值估计
#                                    （2026-12-23 修复：Adam 下位移公式量级失控致发散）；
#                                    β=0.1 阻尼（2026-12-23 二修：修正项与梯度同量级，
#                                    Adam 归一化下扭曲步进方向仍发散，β 压回梯度子量级）；
#                                    上行 2×（Δy+Δc，方法固有）
#        FEDDYN   u_c1q_fl_feddyn    动态正则 α0=0.1（Tian et al., ICLR 2021）；
#                                    2026-12-23 对照原论文修正实现（旧 hook 误加 −θ 项
#                                    且 h 符号反、服务端误减 mean(h)，与 α 取值无关地发散）；
#                                    忠实实现下 h 上界 = α×漂移累积 ≈ 梯度量级，α=0.1 可用
#        FEDMASK  u_c1q_fl_fedmask   幅度掩膜 ρ=0.2（Li et al., SenSys 2021）；
#                                    上行 ≈20% 整模型 + 1bit/参数掩膜
#      同一份预训练权重（sha1 校验）、同一份配置 $CFG、同预算 10 轮 × 5 客户端、seed=42；
#      每臂自动 --no-upper（不跑本地上限参照，省时）+ 逐轮公共指标（curve.json）。
#   2. 阈值扫描（thr_probe --split test，与表7 同口径；供 IoU@0.5 对账，非主表依赖）
#   3. 对比总表 fl_baselines_table.py：六方法公共指标
#      （IoU@0.5 / F1@0.5 / official 逐域 / 上行总量+倍数）+ 逐轮曲线聚合
#   4. 定性对比图 dump_qualitative.py：六方法列（已有 global.pth 的臂自动入列）
#
# 用法
# ----
#   bash run_fl_baselines.sh                          # 全部五臂 + 扫描 + 总表 + 定性图
#   ARMS="FEDPROX SCAFFOLD" bash run_fl_baselines.sh  # 只跑两臂
#   SWEEP=0 QUAL=0 bash run_fl_baselines.sh           # 只训练 + 总表
#   DRY=1 bash run_fl_baselines.sh                    # 只打印命令
#   FORCE=1 ARMS="FEDDYN" bash run_fl_baselines.sh    # 重跑单臂（旧目录挪 *_bak_*）
set -uo pipefail
export PYTHONUNBUFFERED=1

cd "$(dirname "$0")"

OUT=${OUT:-runs_fed}
CFG=${CFG:-fed_config_casia1_unet_quick.yaml}   # 与 FEDAVG 臂同一份配置（bce_bal；
                                                # 对比方法不走准入判据，判据配置无意义）
BASE_TAG=${BASE_TAG:-u_c1q_in1k}
PRETRAIN=${PRETRAIN:-$OUT/$BASE_TAG/pretrain.pth}
ROUNDS=${ROUNDS:-10}
ARMS_ALL="FEDAVG FEDPROX SCAFFOLD FEDDYN FEDMASK"
ARMS=${ARMS-$ARMS_ALL}
FORCE=${FORCE:-0}
if [ "$FORCE" = "1" ] && [ "$ARMS" = "$ARMS_ALL" ]; then
  echo "!! FORCE=1 但没有指定 ARMS —— 这会重跑全部五臂。确认请显式 ARMS=\"$ARMS_ALL\" FORCE=1"
  exit 1
fi
DRY=${DRY:-0}
SWEEP=${SWEEP:-1}
RESWEEP=${RESWEEP:-0}
SWEEP_DEVICE=${SWEEP_DEVICE:-cuda}
QUAL=${QUAL:-1}
QUAL_N=${QUAL_N:-2}
ASIA_TAG=${ASIA_TAG:-u_c1q_sd}                  # ASIA-FL 行直接读现有主实验臂
TAG_FEDAVG=${TAG_FEDAVG:-u_c1q_fl_fedavg}
TAG_FEDPROX=${TAG_FEDPROX:-u_c1q_fl_fedprox}
TAG_SCAFFOLD=${TAG_SCAFFOLD:-u_c1q_fl_scaffold}
TAG_FEDDYN=${TAG_FEDDYN:-u_c1q_fl_feddyn}
TAG_FEDMASK=${TAG_FEDMASK:-u_c1q_fl_fedmask}

hr() { echo; echo "=================================================================="; echo "$*"; echo "=================================================================="; }

need() {
  if [ "$DRY" = "1" ]; then echo "[dry] $*"; else echo "[run] $*"; "$@" || exit 1; fi
}

rounds_done() {
  local tag=$1 prog="$OUT/$tag/fed_progress.json"
  if [ -f "$prog" ]; then
    python - "$prog" <<'PY'
import json, sys
try:
    print(int(json.load(open(sys.argv[1], encoding="utf-8")).get("round", 0)))
except Exception:
    print(0)
PY
  else
    echo 0
  fi
}

# 单臂：$1=arm名 $2=tag $3=方法 $4...=fed_train_fl 额外参数
run_one() {
  local arm=$1 tag=$2 method=$3; shift 3
  local dir="$OUT/$tag" done_n
  done_n=$(rounds_done "$tag")
  if [ "$done_n" -ge "$ROUNDS" ] && [ "$FORCE" != "1" ]; then
    echo "[skip] $arm / $tag 已完成 $done_n/$ROUNDS 轮（FORCE=1 可重跑）"
    return 0
  fi
  hr "[$arm] $tag ｜$(basename "$CFG") ｜${ROUNDS} 轮 ｜--fed-baseline $method"
  if [ "$FORCE" = "1" ] && [ -d "$dir" ]; then
    local bak="${dir}_bak_$(date +%m%d_%H%M%S)"
    mv "$dir" "$bak"
    echo "[force] 旧目录已挪到 $bak"
    done_n=0
  fi
  mkdir -p "$dir"
  if [ -f "$dir/pretrain.pth" ]; then
    local s1 s2
    s1=$(sha1sum "$PRETRAIN" | cut -d' ' -f1)
    s2=$(sha1sum "$dir/pretrain.pth" | cut -d' ' -f1)
    if [ "$s1" != "$s2" ]; then
      echo "!! $dir/pretrain.pth 与 $PRETRAIN 不是同一份（sha1 ${s2:0:12} vs ${s1:0:12}）"
      exit 1
    fi
  else
    cp "$PRETRAIN" "$dir/pretrain.pth"
    echo "[pretrain] 复制 $PRETRAIN → $dir/pretrain.pth"
  fi
  local -a cmd=(python fed_train_fl.py --config "$CFG" --stage fed --tag "$tag"
                --rounds "$ROUNDS" --fed-protocol fedavg --fed-baseline "$method"
                --no-upper "$@")
  [ "$done_n" -gt 0 ] && cmd+=(--resume)
  need "${cmd[@]}"
  echo "[$arm] 完成：$dir/summary.json（+ summary_fl.json / curve.json）"
}

# ---------------- 1. 五臂训练 ----------------
if [[ " $ARMS " == *" FEDAVG "* ]];   then run_one FEDAVG   "$TAG_FEDAVG"   none; fi
if [[ " $ARMS " == *" FEDPROX "* ]];  then run_one FEDPROX  "$TAG_FEDPROX"  fedprox  --fedprox-mu 0.01; fi
if [[ " $ARMS " == *" SCAFFOLD "* ]]; then run_one SCAFFOLD "$TAG_SCAFFOLD" scaffold --scaffold-beta 0.1; fi
if [[ " $ARMS " == *" FEDDYN "* ]];   then run_one FEDDYN   "$TAG_FEDDYN"   feddyn   --feddyn-alpha 0.1; fi
if [[ " $ARMS " == *" FEDMASK "* ]];  then run_one FEDMASK  "$TAG_FEDMASK"  fedmask  --fedmask-rho 0.2; fi

# ---------------- 2. 阈值扫描（与表7 同口径，供对账） ----------------
if [ "$SWEEP" = "1" ]; then
  hr "阈值扫描（thr_probe --split test）"
  for tag in "$TAG_FEDAVG" "$TAG_FEDPROX" "$TAG_SCAFFOLD" "$TAG_FEDDYN" "$TAG_FEDMASK"; do
    ck="$OUT/$tag/global.pth"
    [ -f "$ck" ] || { echo "[sweep] 跳过 $tag（无 global.pth）"; continue; }
    for dom in columbia Coverage DSO NIST16 IMD2020; do
      js="$OUT/_diag/thr_${tag}_${dom}.json"
      if [ -f "$js" ] && [ "$RESWEEP" != "1" ]; then
        echo "[sweep] 已有 $js（RESWEEP=1 重算）"; continue
      fi
      need python fed_tools/thr_probe.py --ckpt "$ck" --config "$CFG" --domain "$dom" \
            --split test --out "$js" --device "$SWEEP_DEVICE"
    done
  done
fi

# ---------------- 3. 对比总表（六方法公共指标 + 逐轮曲线聚合） ----------------
hr "对比总表：FedAvg / FedProx / SCAFFOLD / FedDyn / FedMask / ASIA-FL"
if [ "$DRY" = "1" ]; then
  echo "[dry] python fed_tools/fl_baselines_table.py --out $OUT"
else
  python fed_tools/fl_baselines_table.py --out "$OUT" || \
    echo "!! 总表失败，可稍后单独跑：python fed_tools/fl_baselines_table.py --out $OUT"
fi

# ---------------- 4. 定性对比图（六方法列，缺哪臂自动跳过哪列） ----------------
if [ "$QUAL" = "1" ]; then
  hr "定性对比图（paper/figures/qualitative_fl）"
  local_models=()
  for pair in "FedAvg:$TAG_FEDAVG" "FedProx:$TAG_FEDPROX" "SCAFFOLD:$TAG_SCAFFOLD" \
              "FedDyn:$TAG_FEDDYN" "FedMask:$TAG_FEDMASK" "ASIA-FL:$ASIA_TAG"; do
    nm=${pair%%:*}; tg=${pair##*:}
    ck="$OUT/$tg/global.pth"
    [ -f "$ck" ] && local_models+=("$nm=$ck")
  done
  if [ ${#local_models[@]} -lt 2 ]; then
    echo "[qual] 可用模型列不足 2 个，跳过定性图（先跑训练）"
  else
    models_arg=$(IFS=,; echo "${local_models[*]}")
    if [ "$DRY" = "1" ]; then
      echo "[dry] python fed_tools/dump_qualitative.py --config $CFG --out paper/figures/qualitative_fl --per-domain $QUAL_N --models $models_arg"
    else
      python fed_tools/dump_qualitative.py --config "$CFG" \
        --out paper/figures/qualitative_fl --per-domain "$QUAL_N" \
        --r2-dir __skip_r2__ \
        --models "$models_arg" || \
        echo "!! 定性图失败，可稍后单独跑（不影响定量结果）"
    fi
  fi
fi

hr "全部完成"
echo "  五臂产物：\$OUT/{u_c1q_fl_fedavg,u_c1q_fl_fedprox,u_c1q_fl_scaffold,u_c1q_fl_feddyn,u_c1q_fl_fedmask}/"
echo "    summary.json          主实验口径评估（eval / eval_official，公共指标来源）"
echo "    summary_fl.json       方法级汇总（超参 / 逐轮上行 / 通信总量）"
echo "    curve.json            逐轮 IoU@0.5 / F1@0.5（收敛曲线图数据）"
echo "  \$OUT/_diag/fl_compare_table.md    对比总表（论文 4.2 直接引用）"
echo "  \$OUT/_diag/fl_compare_table.json  同内容 json（含逐轮曲线，画图用）"
echo "  paper/figures/qualitative_fl/     六方法定性对比面板"
echo "同步回本机：以上 summary/curve/json/md + qualitative_fl 目录"
