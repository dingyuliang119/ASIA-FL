#!/usr/bin/env bash
# run_unet_smoke.sh —— 新解码头（head=unet）结构可用性冒烟，一条命令跑完
#
# 要回答的唯一问题：**UNetDecoderHead 能不能用作训练 + 联邦的起点。**
# 不追求任何精度数字（96px / 24 张 / 1 epoch 的指标全是噪声）。
#
# 6 条硬判据（前 3 条本机 CPU 已过，见 fed_tools/probe_head.py 的输出）
#   ① 形状   96/128/256/512 → (1,1,H,W)，logit 在 1/refine 网格上
#   ② 规模   28.85M，头部 0.70M（2.4%），110 MB
#   ③ 梯度   309/309 个**可训练**张量拿到非零梯度（SRMWeights 冻结不算死分支）
#   ④ 存取   新 ckpt strict round-trip；旧 legacy ckpt 必须报错
#   ⑤ 注入面 ΔW 100 张量 / 576 通道 全在 i_net；注入后头部 0 变动、回滚残差 0
#   ⑥ 确定   同输入两次前向逐位相同
#   ↓ 下面两条只能在 GPU 机验（本机 mask/ 目录是空的，装配不出业务线）
#   ⑦ 训练   1 epoch pretrain 跑完，bce_bal 在动、summary.recipe.head == unet
#   ⑧ 联邦   --stage fed 2 轮跑完，每轮有准入记录，上行仍是 4.64 MB
#
# 用法
# ----
#   bash run_unet_smoke.sh                  # 全跑（体检 + 预训练冒烟 + 联邦冒烟）
#   DRY=1 bash run_unet_smoke.sh            # 只打印命令
#   SKIP_FED=1 bash run_unet_smoke.sh       # 只体检 + 预训练（省时间）
#   TAG=unet_smoke IMGS=96,128 bash run_unet_smoke.sh
set -uo pipefail

CFG=${CFG:-fed_config_casia1_unet.yaml}
TAG=${TAG:-unet_smoke}
OUT=${OUT:-runs_fed}
IMGS=${IMGS:-96,128,256}          # 512 在 GPU 上也能测，但会被显存放大 ~4 倍，默认略过
DRY=${DRY:-0}
SKIP_FED=${SKIP_FED:-0}

run() {
  echo
  echo "=================================================================="
  echo "+ $*"
  echo "=================================================================="
  [ "$DRY" = "1" ] && return 0
  "$@" || { echo "!! 上一条失败（exit=$?）：结构问题就停在这里查，后面的不再跑"; exit 1; }
}

soft() {   # 诊断类命令：失败只提示，不中断（它本来就会因为数据问题返回非零）
  echo
  echo "=================================================================="
  echo "+ $*"
  echo "=================================================================="
  [ "$DRY" = "1" ] && return 0
  "$@" || echo "!! 上一条返回非零（诊断信息，继续）"
}

# ---------------------------------------------------------------- ⓪ 环境
if [ "$DRY" != "1" ]; then
  python - <<'PY' || exit 1
import sys, torch
if not torch.cuda.is_available():
    sys.exit("[env] 无 CUDA —— 训练冒烟必须在 GPU 机执行（体检那步可以 CPU）")
p = torch.cuda.get_device_properties(0)
print("[env] GPU %s | %.1f GB | torch %s" % (p.name, p.total_memory / 1024 ** 3, torch.__version__))
PY
fi

# ---------------------------------------------------------------- ① 数据先体检
# 装配不起 5 条业务线时，后面 fed 会以"0/5"退出，看着像结构坏了，其实是缺掩膜。
soft python fed_tools/check_data.py

# ---------------------------------------------------------------- ② 结构体检
# 与训练无关，纯 fwd/bwd/存取/注入面。任何一项 FAIL 就别往下跑。
run python fed_tools/probe_head.py --config "$CFG" --imgs "$IMGS"

# ---------------------------------------------------------------- ③ 预训练冒烟
run python fed_train.py --config "$CFG" --stage pretrain --tag "$TAG" \
    --smoke --pretrain-epochs 1

# ---------------------------------------------------------------- ④ 联邦冒烟
if [ "$SKIP_FED" != "1" ]; then
  run python fed_train.py --config "$CFG" --stage fed --tag "$TAG" --smoke
else
  echo "[skip] SKIP_FED=1，联邦冒烟未跑（⑦ 过了、⑧ 未验）"
fi

# ---------------------------------------------------------------- ⑤ 汇总
if [ "$DRY" != "1" ]; then
  echo
  echo "=================================================================="
  echo "汇总（自动读 $OUT/$TAG/summary.json）"
  echo "=================================================================="
  python - <<PY
import json, os, sys
p = os.path.join("$OUT", "$TAG", "summary.json")
if not os.path.isfile(p):
    sys.exit("[汇总] 找不到 %s —— 预训练那步失败了" % p)
d = json.load(open(p, encoding="utf-8"))
pre = d.get("pretrain") or {}
rec = pre.get("recipe") or {}
hist = pre.get("history") or []
print("recipe.head      = %s   （期望 unet）" % rec.get("head"))
print("recipe.dec_dim   = %s / refine %s" % (rec.get("dec_dim"), rec.get("head_refine")))
print("recipe.select_by = %s" % rec.get("select_by"))
print("n_params         = %.2fM  full_bytes %.1f MB"
      % ((pre.get("n_params") or 0) / 1e6, (pre.get("full_bytes") or 0) / 1048576.0))
if hist:
    h = hist[-1]
    print("末轮            = ep%s | bce_bal %.4f | tr_iou_fg %.4f | cover %s"
          % (h.get("epoch"), h.get("tr_bce_bal") or float("nan"),
             h.get("tr_iou_fg") or float("nan"),
             round((h.get("tr_pred_frac") or 0) / (h.get("tr_gt_frac") or 1), 2)))
fed = (d.get("federated") or {})
rounds = fed.get("rounds") or []
sync = [r for r in rounds if r.get("sync")]
if rounds:
    print("联邦轮次        = %d 条记录（同步 %d 轮，upload_every>1 时才有非同步记录）"
          % (len(rounds), len(sync)))
    for r in sync[:3]:
        recs = r.get("records") or []
        gains = [x.get("gain") for x in recs if isinstance(x.get("gain"), (int, float))]
        print("  round %s | 接受 %s/%s | 上行 %.2f MB | 本轮最大 gain %s | %.0fs"
              % (r.get("round"), r.get("n_accepted"), r.get("n_clients"),
                 r.get("payload_mb") or 0.0,
                 ("%.2e" % max(gains)) if gains else "—", r.get("sec") or 0))
else:
    print("联邦轮次        = 无记录（fed 那步没跑或失败）")
print()
ok = (str(rec.get("head")).lower() == "unet")
print("判定：头部登记%s；%s" % (
    "正确" if ok else " **不对**（recipe.head 不是 unet）",
    "⑧ 有同步轮记录 = 联邦链路通" if sync else "⑧ 联邦链路未验"))
PY
fi

echo
echo "读法："
echo "  形态不对（形状/梯度/注入面） → 改 network/ours_ding.py 的 UNetDecoderHead，别训"
echo "  形态对、训练不降 loss        → 是初始化/学习率/数据的事，不是结构"
echo "  训练通、联邦装配 0/5         → 缺掩膜，跑 fed_tools/check_data.py 看是哪一类"
echo "  全通                         → 换成 head=unet 正式预训练（先定 epochs，别直接 --stage all）"
echo
echo "⚠ 换头后通信量口径要改口：整模型 270.69 MB → 110.05 MB 后，"
echo "  同样 4.64 MB 上行从『省 58 倍』变成『省 23.7 倍』——论文里这句得跟着改。"
