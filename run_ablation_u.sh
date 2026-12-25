#!/usr/bin/env bash
# run_ablation_u.sh —— 消融（A/B/C/D）+ 追加实验 + 多阈值扫描，一键跑完（GPU 机执行）
#
# ══════════════════════════════════════════════════════════════════════════
# 第一批：四臂消融（2026-12-15 已跑完；默认自动跳过，FORCE=1 才重跑）
# ──────────────────────────────────────────────────────────────────────────
#   base  u_c1q_in1k  基线：bce_bal 准入 + agg=sum + 无 dice
#   A     u_c1q_sd    admit_metric: bce_bal → soft_dice  ★ 结论最优，已定为新默认
#   B     u_c1q_B     只留 columbia 单客户端（参照，不能当方法：混淆了去跨域与少步长）
#   C     u_c1q_C     --agg mean（多份载荷按通道计数平均）
#   D     u_c1q_D     --lambda-dice 0.5（image 模式）
#
# 第二批：分析后追加（ARMS 默认包含，这次要跑的）
# ──────────────────────────────────────────────────────────────────────────
#   A41   u_c1q_sd_s41   A + seed=41      ┐ 稳健性：τ 固定为 A 的标定值，
#   A43   u_c1q_sd_s43   A + seed=43      ┘ 只变训练随机性（shuffle/增强/对照载荷种子）
#   AC    u_c1q_sdC      A 的准入 + --agg mean      （两个"有用"的开关能否叠加）
#   AD    u_c1q_sdD      A 的准入 + --lambda-dice 0.5（准入判据 + 本地区域项）
#   A20   u_c1q_sd20     A 的准入，跑 20 轮（cover 仍 2.46 时继续跑会不会再漂回去）
#
# 第三批：业务线多阈值扫描（SWEEP=1，自动跑）
# ──────────────────────────────────────────────────────────────────────────
#   每个臂的 global.pth × 业务线 **test 分片**（thr_probe.py --split test，与 summary.eval
#   同一批图、同样不做增强），扫 0.2→0.95 所有阈值：
#     iou@0.5（论文主表口径） | 该臂全量最优阈值 IoU | oracle（逐图最优阈值，诊断上界）
#   用来回答"就 A 只是把判决点挪对了？"—— 若 A 在最优阈值下仍领先，就不是纯阈值问题。
#   产物：runs_fed/_diag/thr_<tag>_<domain>.json  +  thr_arms_summary.json
#
# 第四批：终稿必补对照（2026-12-15 评估；默认包含，已完成的自动跳过）
# ──────────────────────────────────────────────────────────────────────────
#   FEDAVG  u_c1q_fedavg   u_c1q_fedavg/  标准 FedAvg：整模型上传 + 按 train 样本数
#                         加权平均（fed_train.py --fed-protocol fedavg；无准入、无 Δ 注入）
#                         ★ 回答"比 FedAvg 好在哪"的必补对照
#   OPEN    u_c1q_open     A 的 soft_dice 配置 + --admit-gate off（全收对照：gain 照记
#                         但不设门槛）★ 隔离"筛查本身"的贡献
#   ZERO    u_c1q_zero     official 口径零样本基线：pretrain.pth 直接 --stage eval
#                         （纯评估，无训练；补齐 official 表的零样本行）
#   CENTRAL u_c1q_central  集中式上界：五域 train 池化后同轮数训练（fed_tools/train_central.py）
#                         仅 test 分片评估，结果在 central.json，不进 summary 总表
#   SWEEP 列表同步加入 FEDAVG / OPEN / CENTRAL（CENTRAL 读 central.pth）
#
# ══════════════════════════════════════════════════════════════════════════
# 约定（脚本强制，不靠记性）
#   * 所有权重逐臂 sha1 一致（必须同一份 pretrain.pth，不一致直接停）；
#   * τ 不可乱复用：A 系列（A/A41/A43/AC/AD/A20）全用 u_c1q_sd/calib.json —— 它们改的
#     seed / agg / lambda_dice / rounds 都不影响准入判据与 admit 集，τ 必须一致才能把差异
#     归到那个开关上；B 按 columbia 单域重标；C/D 复用 bce_bal 基线的 calib；
#   * 每臂 calib.json 都核对 metric 与 yaml 一致，不符就停；
#   * 已跑完的臂跳过，跑到一半的自动 --resume；FORCE=1 重跑时旧目录挪到 *_bak_<时间戳>。
#
# 用法
# ----
#   bash run_ablation_u.sh                  # 预检 → 新臂(A41 A43 AC AD A20) → 阈值扫描 → 总表
#   DRY=1 bash run_ablation_u.sh            # 只打印命令，不动文件
#   ARMS="A41 A43" bash run_ablation_u.sh   # 只跑其中几个臂
#   ARMS="" SWEEP=1 bash run_ablation_u.sh  # 不跑训练、只补阈值扫描 + 总表
#   SWEEP=0 bash run_ablation_u.sh          # 不跑阈值扫描
#   RESWEEP=1 bash run_ablation_u.sh        # 已有扫描 json 也重算
#   FORCE=1 ARMS="AC" bash run_ablation_u.sh
#   SEED1=41 SEED2=43 A20_ROUNDS=20 DICE=0.5 CLIP=0 bash run_ablation_u.sh
#   PRETRAIN=runs_fed/其它/pretrain.pth bash run_ablation_u.sh
#
# 产出（每臂一个目录）：runs_fed/<tag>/{summary.json,global.pth,calib.json,config_used.json}
set -uo pipefail
export PYTHONUNBUFFERED=1

cd "$(dirname "$0")"

OUT=${OUT:-runs_fed}
CFG=${CFG:-fed_config_casia1_unet_quick.yaml}          # bce_bal 基线（B/C/D 复现用）
CFG_SD=${CFG_SD:-fed_config_casia1_unet_quick_sd.yaml} # A 系列（soft_dice）
BASE_TAG=${BASE_TAG:-u_c1q_in1k}
PRETRAIN=${PRETRAIN:-$OUT/$BASE_TAG/pretrain.pth}
BASE_CALIB=${BASE_CALIB:-$OUT/$BASE_TAG/calib.json}
ROUNDS=${ROUNDS:-10}
A20_ROUNDS=${A20_ROUNDS:-20}
SEED1=${SEED1:-41}
SEED2=${SEED2:-43}
# 注意用 ${ARMS-...}（不带冒号）：这样 ARMS="" 才是"一个臂都不跑"（只做扫描/总表）
ARMS_ALL="A B C D A41 A43 AC AD A20 FEDAVG OPEN ZERO CENTRAL R2LOCAL"
ARMS=${ARMS-$ARMS_ALL}
FORCE=${FORCE:-0}
# 保险丝：FORCE=1 + 默认全臂列表 = 把 13 个臂全部重训（数小时），几乎从不
# 是你想要的。真要全量重跑请显式 ARMS="$ARMS_ALL" FORCE=1，这里直接拒绝。
if [ "$FORCE" = "1" ] && [ "$ARMS" = "$ARMS_ALL" ]; then
  echo "!! FORCE=1 但没有指定 ARMS —— 这会重跑全部 $(echo $ARMS | wc -w) 个臂（旧结果挪 *_bak_*，数小时）。"
  echo "   你想要的多半是单臂重跑，例如："
  echo "     ARMS=\"R2LOCAL\" FORCE=1 bash run_ablation_u.sh"
  echo "   确认要全量重跑：ARMS=\"\$ARMS_ALL\" FORCE=1 bash run_ablation_u.sh"
  exit 1
fi
DRY=${DRY:-0}
RECALIB=${RECALIB:-0}
CLIP=${CLIP:-0}
DICE=${DICE:-0.5}
B_CLIENTS=${B_CLIENTS:-columbia}
SWEEP=${SWEEP:-1}
RESWEEP=${RESWEEP:-0}
SWEEP_DEVICE=${SWEEP_DEVICE:-cuda}
TAG_A=${TAG_A:-u_c1q_sd}
TAG_B=${TAG_B:-u_c1q_B}
TAG_C=${TAG_C:-u_c1q_C}
TAG_D=${TAG_D:-u_c1q_D}
TAG_A41=${TAG_A41:-u_c1q_sd_s41}
TAG_A43=${TAG_A43:-u_c1q_sd_s43}
TAG_AC=${TAG_AC:-u_c1q_sdC}
TAG_AD=${TAG_AD:-u_c1q_sdD}
TAG_A20=${TAG_A20:-u_c1q_sd20}
TAG_FEDAVG=${TAG_FEDAVG:-u_c1q_fedavg}
TAG_OPEN=${TAG_OPEN:-u_c1q_open}
TAG_ZERO=${TAG_ZERO:-u_c1q_zero}
TAG_CENTRAL=${TAG_CENTRAL:-u_c1q_central}
TAG_R2LOCAL=${TAG_R2LOCAL:-u_c1q_sd_r2}

hr() {
  echo
  echo "=================================================================="
  echo "$*"
  echo "=================================================================="
}

# 关键步骤：失败就停（别让后面的臂在一半的工况上继续烧卡）
need() {
  echo
  echo "+ $*"
  echo
  [ "$DRY" = "1" ] && return 0
  "$@" || {
    rc=$?
    echo "!! 失败（exit=$rc）：$*"
    echo "   已完成的臂结果保留；修好后重跑本脚本，已完成的臂会自动跳过、跑到一半的会自动 --resume"
    exit 1
  }
}

# 该 tag 已经完成多少轮（没有 fed_progress.json 就是 0）
rounds_done() {
  python - "$OUT/$1/fed_progress.json" <<'PY'
import json, os, sys
p = sys.argv[1]
if not os.path.isfile(p):
    print(0); raise SystemExit
try:
    d = json.load(open(p, encoding="utf-8"))
except Exception:
    print(0); raise SystemExit
print(int(d.get("round", 0)))
PY
}

# 从 yaml 里取本次真正会用的准入判据（不是猜的 bce_bal）
# 注意：load_config 会往 stdout 打 [config] 横幅 —— 必须转去 stderr，否则
#       want_metric=$(cfg_metric ...) 会拿到一大串文本（曾导致 check_calib 误判）。
cfg_metric() {
  python - "$1" <<'PY'
import io, sys
sys.path.insert(0, ".")
from fed import config as C
_buf, _old = io.StringIO(), sys.stdout
sys.stdout = _buf
try:
    cfg = C.load_config(C.resolve(sys.argv[1]))
    m = C.get(cfg, "delta.admit_metric", "bce_bal")
finally:
    sys.stdout = _old
sys.stderr.write(_buf.getvalue())
print(m)
PY
}

# 标定核对：metric 必须与配置一致；打印 τ 与 ckpt 方便事后追溯
check_calib() {
  local tag=$1 want=$2
  python - "$OUT/$tag/calib.json" "$want" <<'PY' || exit 1
import json, sys
p, want = sys.argv[1], sys.argv[2]
try:
    d = json.load(open(p, encoding="utf-8"))
except Exception as e:
    sys.exit("[calib] 读不了 %s：%s" % (p, e))
got = d.get("metric")
tau = d.get("tau", d.get("tau_suggest", float("nan")))
ck = (d.get("setup") or {}).get("ckpt", "?")
print("[calib] 核对 %s：metric=%s | tau=%.6f | 权重=%s" % (p, got, float(tau), ck))
if got != want:
    sys.exit("[calib] !! 判据不符：calib.json 是 %r，本次配置要 %r —— τ 不可跨判据复用，删掉该 calib.json 重标" % (got, want))
PY
}

# ---------------------------------------------------------------- 单臂执行
# run_arm <臂名> <tag> <yaml> <calib模式> <轮数> <extra args...>
#   calib模式：fresh           用本 yaml 重标
#              domain          按 B_CLIENTS 单域重标
#              base            复用 $BASE_CALIB（bce_bal 基线）
#              from:<tag>      复用 $OUT/<tag>/calib.json（A 系列共用 u_c1q_sd 的 τ）
run_arm() {
  local arm=$1 tag=$2 cfg=$3 calib_mode=$4 rounds=$5
  shift 5
  local -a extra=("$@")
  local dir="$OUT/$tag"
  local done_n
  done_n=$(rounds_done "$tag")

  if [ "$done_n" -ge "$rounds" ] && [ "$FORCE" != "1" ]; then
    echo "[skip] $arm / $tag 已完成 $done_n/$rounds 轮（FORCE=1 可重跑）"
    return 0
  fi

  hr "[$arm] $tag ｜配置 $(basename "$cfg") ｜${rounds} 轮 ｜额外参数：${extra[*]:-无}"
  echo "[$arm] 状态：$([ "$done_n" -gt 0 ] && echo "续跑（已有 $done_n 轮）" || echo "从头跑")"

  if [ "$DRY" = "1" ]; then
    echo "[dry] mkdir -p $dir && cp $PRETRAIN $dir/pretrain.pth"
    case "$calib_mode" in
      fresh)     echo "[dry] python fed_tools/calib_tau.py --config $cfg --tag $tag   # 判据变了，必须重标" ;;
      domain)    echo "[dry] python fed_tools/calib_tau.py --config $cfg --tag $tag --domains $B_CLIENTS   # 单客户端按该域重标" ;;
      base)      echo "[dry] cp $BASE_CALIB $dir/calib.json   # 同判据同工况，复用基线 τ" ;;
      from:*)    echo "[dry] cp $OUT/${calib_mode#from:}/calib.json $dir/calib.json   # 同判据（soft_dice）同 admit 集，复用该臂 τ" ;;
    esac
    local res=""
    [ "$done_n" -gt 0 ] && res=" --resume"
    echo "[dry] python fed_train.py --config $cfg --stage fed --tag $tag --rounds $rounds --admit-tau auto$res ${extra[*]:-}"
    return 0
  fi

  # 重跑：旧目录不删，挪到带时间戳的备份里（结果永远可追溯）
  if [ "$FORCE" = "1" ] && [ -d "$dir" ]; then
    local bak="${dir}_bak_$(date +%m%d_%H%M%S)"
    mv "$dir" "$bak"
    echo "[force] 旧目录已挪到 $bak"
    done_n=0
  fi
  mkdir -p "$dir"

  # ① 预训练：必须与其它臂逐位同一份
  if [ -f "$dir/pretrain.pth" ]; then
    local s1 s2
    s1=$(sha1sum "$PRETRAIN" | cut -d' ' -f1)
    s2=$(sha1sum "$dir/pretrain.pth" | cut -d' ' -f1)
    if [ "$s1" != "$s2" ]; then
      echo "!! $dir/pretrain.pth 与 $PRETRAIN 不是同一份（sha1 ${s2:0:12} vs ${s1:0:12}）"
      echo "   所有臂必须从同一份预训练出发 —— 把该目录挪走（或改 PRETRAIN）后重跑"
      exit 1
    fi
  else
    cp "$PRETRAIN" "$dir/pretrain.pth"
    echo "[pretrain] 复制 $PRETRAIN → $dir/pretrain.pth"
  fi

  # ② τ 标定 / 复用
  local want_metric
  want_metric=$(cfg_metric "$cfg")
  if [ ! -f "$dir/calib.json" ] || [ "$RECALIB" = "1" ]; then
    case "$calib_mode" in
      fresh)
        echo "[calib] 判据=$want_metric：与基线（bce_bal）不同，必须用本配置重标"
        need python fed_tools/calib_tau.py --config "$cfg" --tag "$tag"
        ;;
      domain)
        echo "[calib] 单客户端臂：只用 $B_CLIENTS 这一域重标（域集合不同，噪声底不同）"
        need python fed_tools/calib_tau.py --config "$cfg" --tag "$tag" --domains "$B_CLIENTS"
        ;;
      base)
        if [ -f "$BASE_CALIB" ]; then
          cp "$BASE_CALIB" "$dir/calib.json"
          echo "[calib] 复用 $BASE_CALIB（判据 $want_metric、local_epochs 同基线 → τ 与 $BASE_TAG 一致）"
        else
          echo "[calib] 没找到 $BASE_CALIB → 用本配置自标"
          need python fed_tools/calib_tau.py --config "$cfg" --tag "$tag"
        fi
        ;;
      from:*)
        local src="$OUT/${calib_mode#from:}/calib.json"
        if [ -f "$src" ]; then
          cp "$src" "$dir/calib.json"
          echo "[calib] 复用 $src（同判据 $want_metric、同 admit 集 → τ 固定，只变本臂那个开关）"
        else
          echo "[calib] 没找到 $src → 用本配置自标（建议按顺序先跑 A 再跑它）"
          need python fed_tools/calib_tau.py --config "$cfg" --tag "$tag"
        fi
        ;;
      *)
        echo "!! 未知 calib_mode=$calib_mode"; exit 1 ;;
    esac
  else
    echo "[calib] 已有 $dir/calib.json（RECALIB=1 可重标）"
  fi
  check_calib "$tag" "$want_metric"

  # ③ 联邦训练（--admit-tau auto 读 $dir/calib.json）
  local -a cmd=(python fed_train.py --config "$cfg" --stage fed --tag "$tag"
                --rounds "$rounds" --admit-tau auto)
  [ "$done_n" -gt 0 ] && cmd+=(--resume)
  cmd+=("${extra[@]}")
  need "${cmd[@]}"
  echo "[$arm] 完成：$dir/summary.json"
}

# ---------------------------------------------------------------- 第四批：终稿必补对照
# FEDAVG：标准 FedAvg（整模型上传 + 按 train 样本数加权平均；无准入、无 τ）
run_fedavg() {
  local arm=FEDAVG tag=$TAG_FEDAVG cfg=$CFG
  local dir="$OUT/$tag" done_n
  done_n=$(rounds_done "$tag")
  if [ "$done_n" -ge "$ROUNDS" ] && [ "$FORCE" != "1" ]; then
    echo "[skip] $arm / $tag 已完成 $done_n/$ROUNDS 轮（FORCE=1 可重跑）"
    return 0
  fi
  hr "[$arm] $tag ｜配置 $(basename "$cfg") ｜${ROUNDS} 轮 ｜标准 FedAvg（整模型平均，无准入）"
  if [ "$DRY" = "1" ]; then
    echo "[dry] mkdir -p $dir && cp $PRETRAIN $dir/pretrain.pth"
    echo "[dry] python fed_train.py --config $cfg --stage fed --tag $tag --rounds $ROUNDS --fed-protocol fedavg$([ "$done_n" -gt 0 ] && echo ' --resume')"
    return 0
  fi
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
  local -a cmd=(python fed_train.py --config "$cfg" --stage fed --tag "$tag"
                --rounds "$ROUNDS" --fed-protocol fedavg)
  [ "$done_n" -gt 0 ] && cmd+=(--resume)
  need "${cmd[@]}"
  echo "[$arm] 完成：$dir/summary.json"
}

# ZERO：official 口径零样本基线（pretrain.pth 直接 --stage eval，纯评估无训练）
run_zero() {
  local arm=ZERO tag=$TAG_ZERO dir="$OUT/$TAG_ZERO"
  if [ -f "$dir/summary.json" ] && [ "$FORCE" != "1" ]; then
    echo "[skip] $arm / $tag 已有 summary.json（FORCE=1 可重跑）"
    return 0
  fi
  hr "[$arm] $tag ｜official 口径零样本（pretrain 权重直接评估，不训练）"
  if [ "$DRY" = "1" ]; then
    echo "[dry] mkdir -p $dir"
    echo "[dry] python fed_train.py --config $CFG_SD --stage eval --tag $tag --ckpt $PRETRAIN"
    return 0
  fi
  if [ "$FORCE" = "1" ] && [ -d "$dir" ]; then
    local bak="${dir}_bak_$(date +%m%d_%H%M%S)"
    mv "$dir" "$bak"
    echo "[force] 旧目录已挪到 $bak"
  fi
  mkdir -p "$dir"
  need python fed_train.py --config "$CFG_SD" --stage eval --tag "$tag" --ckpt "$PRETRAIN"
  echo "[$arm] 完成：$dir/summary.json（仅 eval / eval_official 两块）"
}

# CENTRAL：集中式（池化五域 train）上界，非联邦；结果在 central.json（不在 summary 总表）
run_central() {
  local arm=CENTRAL tag=$TAG_CENTRAL dir="$OUT/$TAG_CENTRAL"
  if [ -f "$dir/central.json" ] && [ "$FORCE" != "1" ]; then
    echo "[skip] $arm / $tag 已有 central.json（FORCE=1 可重跑）"
    return 0
  fi
  hr "[$arm] $tag ｜集中式上界（池化五域 train，不联邦；fed_tools/train_central.py）"
  if [ "$DRY" = "1" ]; then
    echo "[dry] mkdir -p $dir"
    echo "[dry] python fed_tools/train_central.py --config $CFG_SD --tag $tag --init $PRETRAIN --epochs $ROUNDS --batch-size 8 --decay-step 160 --seed 42"
    return 0
  fi
  if [ "$FORCE" = "1" ] && [ -d "$dir" ]; then
    local bak="${dir}_bak_$(date +%m%d_%H%M%S)"
    mv "$dir" "$bak"
    echo "[force] 旧目录已挪到 $bak"
  fi
  mkdir -p "$dir"
  # 口径与 A 臂对齐：同 10 epoch 总曝光（轮数×local_epochs）、bs=8、faithful 阶梯 160；
  # 用 task_central 的 test 分片评估（不跑 official；official 留给 ZERO/fed 臂）。
  need python fed_tools/train_central.py --config "$CFG_SD" --tag "$tag" --init "$PRETRAIN" \
       --epochs "$ROUNDS" --batch-size 8 --decay-step 160 --seed 42
  python - "$dir/central.json" <<'PY'
import json, math, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
ev = d.get("eval") or {}
def m(k):
    vs = [v.get(k) for v in ev.values() if isinstance(v.get(k), (int, float))]
    return sum(vs) / len(vs) if vs else float("nan")
print("[CENTRAL] test 分片五域均值：iou_fg %.4f | f1_fg %.4f | img_auc %.4f | best_epoch %s"
      % (m("iou_fg"), m("f1_fg"), m("img_auc"), d.get("best_epoch")))
PY
  echo "[$arm] 完成：$dir/central.json"
}

# ---------------------------------------------------------------- R2 素材：local-only
# R2LOCAL：R2『local-only (no aggregation)』行的评估素材 —— --stage local：
#   每域从同一份 pretrain 纯本地连训 ROUNDS 个 epoch、不聚合、不上行，
#   模型存 <dir>/local_<域>.pth（server.save 口径，xdom_table 可直接 --ckpt 加载）。
#   只写 local_upper.json，不写 summary.json —— 绝不碰任何已完成臂的产物。
#   R2 的 MVSS 口径 xdom（逐域模型×逐域测试集）见
#   paper/外部基线同口径对比_待补清单_2026-12-16.md 第二节的 ⑤⑥ 步。
run_r2local() {
  local arm=R2LOCAL tag=$TAG_R2LOCAL
  local dir="$OUT/$tag"
  if [ -f "$dir/local_upper.json" ] && [ "$FORCE" != "1" ]; then
    echo "[skip] $arm / $tag 已有 local_upper.json（FORCE=1 可重跑）"
    return 0
  fi
  hr "[$arm] $tag ｜R2 local-only 素材（每域纯本地 ${ROUNDS} epoch，不聚合不上行）"
  if [ "$DRY" = "1" ]; then
    echo "[dry] mkdir -p $dir"
    echo "[dry] python fed_train.py --config $CFG_SD --stage local --tag $tag --ckpt $PRETRAIN"
    return 0
  fi
  if [ "$FORCE" = "1" ] && [ -d "$dir" ]; then
    local bak="${dir}_bak_$(date +%m%d_%H%M%S)"
    mv "$dir" "$bak"
    echo "[force] 旧目录已挪到 $bak"
  fi
  mkdir -p "$dir"
  # 权重同源：--ckpt 直接指公共 pretrain.pth（不复制，天然无 sha1 风险）
  need python fed_train.py --config "$CFG_SD" --stage local --tag "$tag" --ckpt "$PRETRAIN"
  echo "[$arm] 完成：$dir/local_upper.json + local_<域>.pth ×5"
  echo "[$arm] R2 的 MVSS 口径评估（逐域模型×逐域 official 测试集 + IMD 留出分片）："
  echo "    columbia/NIST16/DSO/Coverage → xdom_table --ckpt local_<域>.pth --source official --domains <该域>"
  echo "    IMD2020 → xdom_table --ckpt local_IMD2020.pth --source split --domains IMD2020"
  echo "    然后 merge_xdom.py 合并成 xdom_u_r2_local.json"
}

# ---------------------------------------------------------------- 预检
if [ "$DRY" != "1" ]; then
  hr "预检"
  python - <<'PY' || exit 1
import sys, torch
if not torch.cuda.is_available():
    sys.exit("[env] 无 CUDA —— 消融必须在 GPU 机执行（本机参数/开关先用 DRY=1 检查）")
p = torch.cuda.get_device_properties(0)
print("[env] GPU %s | %.1f GB" % (p.name, p.total_memory / 1024 ** 3))
PY
  python -m py_compile fed_train.py fed/delta.py fed/server.py fed/config.py fed_tools/thr_probe.py || exit 1
  python fed_tools/check_version.py --config "$CFG" | tail -3
  [ -f "$CFG" ] || { echo "!! 缺配置 $CFG"; exit 1; }
  [ -f "$CFG_SD" ] || { echo "!! 缺配置 $CFG_SD"; exit 1; }
  [ -f "$PRETRAIN" ] || {
    echo "!! 缺预训练权重 $PRETRAIN"
    echo "   所有臂必须从同一份预训练出发；先跑："
    echo "   python fed_train.py --config $CFG --stage pretrain --tag $BASE_TAG --pretrain-epochs 60"
    exit 1
  }
  echo "[env] 预训练权重：$PRETRAIN（sha1 $(sha1sum "$PRETRAIN" | cut -c1-12)）"
  [ -f "$BASE_CALIB" ] || echo "[env] 注意：没有 $BASE_CALIB，C/D 会各自重标 τ（更慢但不算错）"
  [ -f "$OUT/$TAG_A/calib.json" ] || echo "[env] 注意：没有 $OUT/$TAG_A/calib.json，A41/A43/AC/AD/A20 会退化为自行重标（建议先跑 A）"
  if [ "$SWEEP" = "1" ]; then
    python fed_tools/thr_probe.py --help | grep -q -- "--split" || {
      echo "!! thr_probe.py 没有 --split（同步不全：需要支持 test 分片扫描的版本）"; exit 1; }
  fi
fi

# ---------------------------------------------------------------- 各臂
arm_selected() {
  local a
  for a in $ARMS; do
    [ "$a" = "$1" ] && return 0
  done
  return 1
}

# 第一批（已完成）
if arm_selected A;   then run_arm A   "$TAG_A"   "$CFG_SD" fresh "$ROUNDS"; fi
if arm_selected B;   then run_arm B   "$TAG_B"   "$CFG"    domain "$ROUNDS" --clients "$B_CLIENTS"; fi
if arm_selected C;   then
  if [ "$CLIP" != "0" ]; then
    run_arm C "$TAG_C" "$CFG" base "$ROUNDS" --agg mean --commit-clip "$CLIP"
  else
    run_arm C "$TAG_C" "$CFG" base "$ROUNDS" --agg mean
  fi
fi
if arm_selected D;   then run_arm D   "$TAG_D"   "$CFG"    base "$ROUNDS" --lambda-dice "$DICE"; fi

# 第二批（分析后追加；τ 一律沿用 A 的 soft_dice 标定）
if arm_selected A41; then run_arm A41 "$TAG_A41" "$CFG_SD" "from:$TAG_A" "$ROUNDS" --seed "$SEED1"; fi
if arm_selected A43; then run_arm A43 "$TAG_A43" "$CFG_SD" "from:$TAG_A" "$ROUNDS" --seed "$SEED2"; fi
if arm_selected AC;  then run_arm "A+C" "$TAG_AC" "$CFG_SD" "from:$TAG_A" "$ROUNDS" --agg mean; fi
if arm_selected AD;  then run_arm "A+D" "$TAG_AD" "$CFG_SD" "from:$TAG_A" "$ROUNDS" --lambda-dice "$DICE"; fi
if arm_selected A20; then run_arm A20 "$TAG_A20" "$CFG_SD" "from:$TAG_A" "$A20_ROUNDS"; fi

# 第四批（终稿必补）：FedAvg 基线 / 无准入对照 / official 零样本 / 集中式上界
if arm_selected FEDAVG;  then run_fedavg; fi
if arm_selected OPEN;    then run_arm "OPEN" "$TAG_OPEN" "$CFG_SD" "from:$TAG_A" "$ROUNDS" --admit-gate off; fi
if arm_selected ZERO;    then run_zero; fi
if arm_selected CENTRAL; then run_central; fi
if arm_selected R2LOCAL; then run_r2local; fi

# ---------------------------------------------------------------- 多阈值扫描
if [ "$SWEEP" = "1" ]; then
  hr "业务线多阈值扫描（test 分片，逐图 IoU 均值）"
  SWEEP_LIST=(
    "base:$BASE_TAG:$CFG"
    "A:$TAG_A:$CFG_SD"
    "B:$TAG_B:$CFG"
    "C:$TAG_C:$CFG"
    "D:$TAG_D:$CFG"
    "A41:$TAG_A41:$CFG_SD"
    "A43:$TAG_A43:$CFG_SD"
    "A+C:$TAG_AC:$CFG_SD"
    "A+D:$TAG_AD:$CFG_SD"
    "A20:$TAG_A20:$CFG_SD"
    "FedAvg:$TAG_FEDAVG:$CFG"
    "Open:$TAG_OPEN:$CFG_SD"
    "Central:$TAG_CENTRAL:$CFG_SD"
  )
  mkdir -p "$OUT/_diag"
  for spec in "${SWEEP_LIST[@]}"; do
    IFS=':' read -r slab stag scfg <<< "$spec"
    ck="$OUT/$stag/global.pth"
    [ "$slab" = "Central" ] && ck="$OUT/$stag/central.pth"
    if [ ! -f "$ck" ]; then
      echo "[sweep] 跳过 $slab（缺 $ck）"
      continue
    fi
    if [ "$slab" = "B" ]; then doms="$B_CLIENTS"; else doms="columbia Coverage DSO NIST16 IMD2020"; fi
    for dom in $doms; do
      js="$OUT/_diag/thr_${stag}_${dom}.json"
      if [ -f "$js" ] && [ "$RESWEEP" != "1" ]; then
        echo "[sweep] 已有 $(basename "$js")"
        continue
      fi
      if [ "$DRY" = "1" ]; then
        echo "[dry] python fed_tools/thr_probe.py --ckpt $ck --config $scfg --domain $dom --split test --out $js --device $SWEEP_DEVICE"
        continue
      fi
      need python fed_tools/thr_probe.py --ckpt "$ck" --config "$scfg" --domain "$dom" \
           --split test --out "$js" --device "$SWEEP_DEVICE"
    done
  done
fi

# ---------------------------------------------------------------- 总表
if [ "$DRY" != "1" ]; then
  hr "对比表（读各臂的 summary.json）"
  python - "$OUT" \
      "base=$BASE_TAG" "A=$TAG_A" "B=$TAG_B" "C=$TAG_C" "D=$TAG_D" \
      "A41=$TAG_A41" "A43=$TAG_A43" "A+C=$TAG_AC" "A+D=$TAG_AD" "A20=$TAG_A20" \
      "FedAvg=$TAG_FEDAVG" "OPEN=$TAG_OPEN" "ZERO=$TAG_ZERO" <<'PY'
import json, math, os, sys

out = sys.argv[1]
pairs = [x.split("=", 1) for x in sys.argv[2:]]


def avg(dd, key):
    vs = [m.get(key) for m in dd.values()
          if isinstance(m, dict) and isinstance(m.get(key), (int, float))
          and not (isinstance(m.get(key), float) and math.isnan(m.get(key)))]
    return sum(vs) / len(vs) if vs else float("nan")


def f(x, n=3):
    return ("%." + str(n) + "f") % x if isinstance(x, (int, float)) and not math.isnan(x) else "  -"


rows = []
for arm, tag in pairs:
    p = os.path.join(out, tag, "summary.json")
    if not os.path.isfile(p):
        rows.append((arm, tag, None))
        continue
    d = json.load(open(p, encoding="utf-8"))
    fed = d.get("federated") or {}
    rds = fed.get("rounds") or []
    cfg = fed.get("config") or {}
    n_acc = sum(int(r.get("n_accepted", 0) or 0) for r in rds)
    n_cli = sum(int(r.get("n_clients", 0) or 0) for r in rds)
    ev = d.get("eval") or {}
    ez = d.get("eval_zero") or {}
    eo = d.get("eval_official") or {}
    # seed 不在 summary.federated.config 里，要读同目录的 config_used.json
    seed = "?"
    pu = os.path.join(out, tag, "config_used.json")
    if os.path.isfile(pu):
        try:
            seed = ((json.load(open(pu, encoding="utf-8")).get("federated") or {})
                    .get("seed", "?"))
        except Exception:
            pass
    rows.append((arm, tag, dict(
        metric=cfg.get("metric") or "?",
        agg=cfg.get("agg", "sum") if cfg else "?",
        gate=(cfg.get("admit_gate", "on") or "on")
             if (cfg.get("protocol") in (None, "", "delta")) else "-",
        clip=cfg.get("commit_clip", 0) or 0,
        dice=cfg.get("lambda_dice", 0) or 0,
        tau=cfg.get("tau", float("nan")),
        seed=seed,
        nrd=len(rds), n_acc=n_acc, n_cli=n_cli,
        iou=avg(ev, "iou_fg"), iou0=avg(ez, "iou_fg"),
        f1=avg(ev, "f1_fg"), f10=avg(ez, "f1_fg"),
        cov=avg(ev, "cover_ratio"), c0=avg(ez, "cover_ratio"),
        bce=avg(ev, "bce_bal"), bce0=avg(ez, "bce_bal"),
        off=avg(eo, "iou_fg") if eo else float("nan"),
        ndom=len(ev),
        doms=",".join(sorted(ev.keys())),
    )))

base_iou = rows[0][2]["iou"] if rows and rows[0][2] else float("nan")
base_off = rows[0][2]["off"] if rows and rows[0][2] else float("nan")

hdr = "%-4s %-12s %-9s %-4s %-4s %-5s %-4s %-4s %3s %7s %8s %8s %8s %8s %7s %8s %8s"
print(hdr % ("arm", "tag", "metric", "agg", "gate", "clip", "dice", "seed", "rd", "acc",
             "iou_fg", "d_iou0", "d_ioub", "f1_fg", "cover", "bce_bal", "off_iou"))
print("-" * 132)
for arm, tag, r in rows:
    if r is None:
        print("%-4s %-12s  (没有 summary.json，未跑或失败)" % (arm, tag))
        continue
    acc = "%d/%d" % (r["n_acc"], r["n_cli"]) if r["n_cli"] else "-"
    print(hdr % (
        arm, tag, r["metric"], str(r["agg"]), str(r["gate"]),
        f(r["clip"], 3), f(r["dice"], 2), str(r["seed"]),
        r["nrd"], acc,
        f(r["iou"]), f(r["iou"] - r["iou0"]), f(r["iou"] - base_iou),
        f(r["f1"]), f(r["cov"]), f(r["bce"]), f(r["off"])))
    if r["ndom"] != 5:
        print("     ^ 只含 %d 个域（%s），均值不可与五域均值直接相减" % (r["ndom"], r["doms"]))

print()
print("读法：iou_fg/f1_fg/cover 取各臂 summary.eval 的域均值；d_iou0 = eval − eval_zero（该臂净效果）；")
print("      d_ioub = 相对基线 u_c1q_in1k；off_iou = official 四域（columbia/Coverage/DSO/NIST16）均值；")
print("      rd = 联邦轮数（A20 是 20，其余 10）。iou 差 <0.03、cover 差 <0.35 视为噪声。")
print("      gate=准入开关（on/off 对照；FedAvg 无准入显示 -）；ZERO 没有 eval_zero，d_iou0 显示 -。")
print("      注意：ZERO 行的 iou_fg 是零样本 test 分片均值，可直接与各臂 eval 对表。")
PY

  if [ "$SWEEP" = "1" ]; then
    hr "多阈值扫描汇总（test 分片，逐图 IoU 均值；与 summary.eval 口径不同，别混着比）"
    python - "$OUT" \
        "base=$BASE_TAG" "A=$TAG_A" "B=$TAG_B" "C=$TAG_C" "D=$TAG_D" \
        "A41=$TAG_A41" "A43=$TAG_A43" "A+C=$TAG_AC" "A+D=$TAG_AD" "A20=$TAG_A20" \
        "FedAvg=$TAG_FEDAVG" "Open=$TAG_OPEN" "Central=$TAG_CENTRAL" <<'PY'
import json, math, os, sys

out = sys.argv[1]
pairs = [x.split("=", 1) for x in sys.argv[2:]]
DOMS = ["columbia", "Coverage", "DSO", "NIST16", "IMD2020"]
CORE = ("base", "A", "B", "C", "D")


def num(x):
    return isinstance(x, (int, float)) and not math.isnan(x)


def f(x, n=3):
    return ("%." + str(n) + "f") % x if num(x) else "  -"


merged, rows = {}, []
for lab, tag in pairs:
    per = {}
    for dom in DOMS:
        p = os.path.join(out, "_diag", "thr_%s_%s.json" % (tag, dom))
        if not os.path.isfile(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        thr_map = {round(float(r["thr"]), 3): r for r in d.get("thrs", [])}
        r05 = thr_map.get(0.5)
        bt = round(float(d.get("best_thr", float("nan"))), 3)
        rb = thr_map.get(bt)
        per[dom] = dict(n=d.get("n"), split=d.get("split", "?"),
                        iou05=r05["iou_mean"] if r05 else float("nan"),
                        cover05=r05["cover"] if r05 else float("nan"),
                        best_thr=bt,
                        iou_best=rb["iou_mean"] if rb else float("nan"),
                        oracle=float(d.get("oracle_iou", float("nan"))))
    merged[lab] = dict(tag=tag, per_dom=per)
    if per:
        rows.append((lab, tag, per))

if not rows:
    print("(还没有任何 thr_*.json —— 先跑扫描)")
    raise SystemExit

print("== 核心五臂 逐域（n = 有掩膜的图数；iou@.5 / best_thr→iou_best / oracle）")
print("%-5s %-9s %4s %8s %9s %10s %8s" % ("arm", "domain", "n", "iou@.5", "best_thr", "iou@best", "oracle"))
for lab, tag, per in rows:
    if lab not in CORE:
        continue
    for dom in DOMS:
        if dom not in per:
            continue
        r = per[dom]
        print("%-5s %-9s %4s %8s %9s %10s %8s" % (
            lab, dom, r["n"], f(r["iou05"]), f(r["best_thr"], 3), f(r["iou_best"]), f(r["oracle"])))
    print()

print("== 所有臂：域均值（B 只有 columbia 一域）")
print("%-5s %-12s %8s %9s %10s %8s %8s" % ("arm", "tag", "iou@.5", "d(best-.5)", "iou@best", "oracle", "cover@.5"))
for lab, tag, per in rows:
    m05 = sum(r["iou05"] for r in per.values()) / len(per)
    mb = sum(r["iou_best"] for r in per.values()) / len(per)
    mo = sum(r["oracle"] for r in per.values()) / len(per)
    mc = sum(r["cover05"] for r in per.values()) / len(per)
    print("%-5s %-12s %8s %9s %10s %8s %8s" % (
        lab, tag, f(m05), f(mb - m05), f(mb), f(mo), f(mc, 2)))

print()
print("读法：iou@.5 是主表口径（固定 0.5）；iou@best 用该臂全量最优的单一阈值；oracle 是逐图各自最优阈值")
print("      的均值（不可部署，仅诊断上界）。若 A 的 iou@best 仍高、d(best-.5) 小 → 不是靠挪判决点。")
print("      thr_probe 会跳过空掩膜真图，n 小于 summary.eval 的 n（Coverage 尤甚）。")

p = os.path.join(out, "_diag", "thr_arms_summary.json")
with open(p, "w", encoding="utf-8") as fh:
    json.dump(merged, fh, ensure_ascii=False, indent=1)
print("\n写出 %s" % p)
PY
  fi
fi

# ---------------------------------------------------------------- 收尾
echo
echo "全部结束（ARMS=\"$ARMS\"  SWEEP=$SWEEP）。逐臂看这几处："
echo "  \$OUT/<tag>/summary.json   federated.rounds[*].records：每轮谁被收、gain 多少"
echo "  \$OUT/<tag>/config_used.json  该臂真实生效的开关（agg/commit_clip/lambda_dice/metric/tau/seed）"
echo "  \$OUT/<tag>/calib.json      该臂用的 τ 标定明细（metric、ckpt、noise_max）"
echo "  \$OUT/_diag/thr_arms_summary.json  多阈值扫描汇总（iou@.5 / best / oracle）"
echo "  \$OUT/$TAG_FEDAVG/summary.json    FedAvg 对照（config.protocol=fedavg，无准入）"
echo "  \$OUT/$TAG_OPEN/summary.json     无准入对照（admit_gate=off，gain 照记）"
echo "  \$OUT/$TAG_ZERO/summary.json     official 零样本（仅 eval / eval_official）"
echo "  \$OUT/$TAG_CENTRAL/central.json  集中式上界（test 分片，不进 summary 总表）"
echo
echo "提醒：A 系列换了判据，准入增益不能与基线按数值硬比；跨判据只比最终 eval（注意噪声底）。"
echo "      第四批对照按需裁剪：ARMS=\"FEDAVG OPEN ZERO CENTRAL\" bash run_ablation_u.sh"
echo "      B 只含 $B_CLIENTS 一域。C 想叠加 trust region：FORCE=1 CLIP=0.02 ARMS=C bash run_ablation_u.sh"
echo "      （旧目录会挪到 \$OUT/<tag>_bak_<时间戳>，不覆盖历史结果）"
