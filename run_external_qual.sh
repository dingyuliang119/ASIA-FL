#!/usr/bin/env bash
# 已发表方法（TruFor / IML-ViT / Relay-ViT / SparseViT）定性对比图流水线。
#
# 数据流：
#   export  -> <EXP>/samples_flat/*.png + <EXP>/gt/*.png + <EXP>/probs/ASIA-FL/*.npy
#              导出候选池（CANDIDATES_PER_DOMAIN=8 个/域）
#   外部推理 -> 各方法官方代码对 samples_flat 推理，输出放 <EXP>/raw/<方法>/
#   collect -> <EXP>/probs/<方法>/<id>.npy（统一为与 GT 同尺寸的 0-1 图）
#   select  -> <EXP>/selection.json + manifest.selected_ids：逐域挑出“ASIA-FL 相对
#              已收集外部方法更优”的样例（优先全胜，其次最小/平均领先幅度最大），
#              每域取 PER_DOMAIN 个作为定性展示样例
#   render  -> 只渲染 select 选中的展示样例（--all-candidates 可渲染全部候选），
#              输出 <EXP>/fig_external_qual.png + fig_external_qual_heat.png + metrics.json
#
# 用法（GPU 机仓库根目录）：
#   bash run_external_qual.sh env             # 查看自动识别的仓库/权重；有 MISSING 时自动 setup
#   bash run_external_qual.sh setup           # 自动创建目录并克隆/下载缺失的仓库与权重
#   bash run_external_qual.sh export          # 导出候选样例（需要本仓库 torch 环境）
#   bash run_external_qual.sh external        # 需配合 EXEC_*=1 才会调用对应外部方法
#   bash run_external_qual.sh collect         # 收集 raw/ 下已有输出
#   bash run_external_qual.sh status          # 查看四种外部方法各自 raw/已收集 probs 数量
#   bash run_external_qual.sh select          # 挑出 ASIA-FL 相对更优的展示样例
#   bash run_external_qual.sh render          # 合成论文图
#   bash run_external_qual.sh all             # 导出 + 收集 + 筛选 + 合成（不含外部推理）
#
# 模型默认根目录（GPU 机）：EXT_ROOT=/home/qibing/文档/ding/FL
#   在该目录下自动识别四个官方仓库与权重，也可用 TRUFOR_DIR/TRUFOR_WEIGHT、
#   RELAY_DIR/RELAY_WEIGHT、IMLVIT_DIR/IMLVIT_CKPT、SPARSEVIT_DIR/SPARSEVIT_CKPT
#   显式覆盖。运行 `bash run_external_qual.sh env` 可打印识别结果（OK/MISSING）；
#   发现 MISSING 会自动执行 setup（创建目录、git clone 仓库、下载权重），
#   也可单独运行 `bash run_external_qual.sh setup`；NO_AUTO_SETUP=1 可关闭自动下载。
#   自动创建/下载规则（候选目录/文件名按顺序优先）：
#     TruFor    仓库 https://github.com/grip-unina/TruFor -> $EXT_ROOT/TruFor-main
#               权重 TruFor_weights.zip（trufor.pth.tar）-> $EXT_ROOT/weights/trufor.pth.tar
#     Relay-ViT 仓库 https://github.com/WenOOI/RelayFormer -> $EXT_ROOT/RelayFormer
#               权重 HF Wenn11/RelayFormer image-only.pth -> $EXT_ROOT/weights/image-only.pth
#     IML-ViT   仓库 https://github.com/SunnyHaze/IML-ViT -> $EXT_ROOT/IML-ViT
#               权重 Google Drive iml-vit_checkpoint.pth -> $EXT_ROOT/weights/
#               （IMLVIT_VARIANT=casiav2|trufor 可选另外两个官方权重）
#     SparseViT 仓库 https://github.com/scu-zjz/SparseViT -> $EXT_ROOT/SparseViT
#               权重 Google Drive checkpoint.pth -> $EXT_ROOT/weights/sparsevit_checkpoint.pth
#   网络不通时的兜底：git clone 直连失败会自动尝试 gh-proxy.com / ghproxy.cn 镜像；
#   HF 权重失败会自动尝试 hf-mirror.com；也可用 GH_PROXY、HF_ENDPOINT、https_proxy；
#   或显式提供权重直链 TRUFOR_WEIGHT_URL / RELAY_WEIGHT_URL / IMLVIT_URL / SPARSEVIT_URL。
#   自动查找规则（目录标记文件/权重模式）：
#     TruFor   目录含 test_docker/src/trufor_test.py（TruFor-main/TruFor），权重 trufor*.pth*
#     Relay-ViT 目录含 infer.py（RelayFormer），权重 image-only*.pth* / *relay*.pth*
#     IML-ViT  目录含 iml_vit_model.py（IML-ViT），权重 iml*vit*.pth*
#     SparseViT 目录含 SparseViT_Mul.py（SparseViT），权重 *sparsevit*.pth* / checkpoint.pth
# 四种外部方法的官方推理（GPU 机；模型已放在 EXT_ROOT 时可直接运行）：
#   EXEC_TRUFOR=1 bash run_external_qual.sh external       # 官方 trufor_test.py
#   EXEC_RELAY=1 bash run_external_qual.sh external        # 官方 infer.py
#   EXEC_IMLVIT=1 bash run_external_qual.sh external       # 适配器 infer_imlvit.py
#   EXEC_SPARSEVIT=1 bash run_external_qual.sh external    # 适配器 infer_sparsevit.py
#   四个 EXEC_* 可同时设为 1：EXEC_TRUFOR=1 EXEC_RELAY=1 EXEC_IMLVIT=1 EXEC_SPARSEVIT=1 \
#       bash run_external_qual.sh external
#   （设备可用 EXT_DEVICE=cuda 指定，默认 cuda。）
#   然后依次：collect（收集归一化到 probs/<方法>/）→ status（核对四种均已收集）→
#   select（按 ASIA-FL 相对更优挑展示样例）→ render（出图）。
# 注意：export/collect/select/render/all 均不会自动跑外部模型推理；all 只完成本仓库侧
# 步骤（export→external→collect→select→render），其中 external 需要上述 EXEC_*=1 才会
# 真正调用模型。四种方法都未收集时 collect/select/render 会直接报错退出（设
# ALLOW_NO_EXTERNAL=1 可跳过检查）。collect 会自动匹配文件名并把输出 resize 到 GT 尺寸
# （npz 默认按 map/prob/pred/logits 键序取图）。
# 可用环境变量：EXT_ROOT（模型根目录，默认 /home/qibing/文档/ding/FL）、
#   PER_DOMAIN（每域展示数，默认 2）、CANDIDATES_PER_DOMAIN（每域候选数，
#   默认 8，export 导出、供 select 择优）、METHODS（渲染列顺序与对比方法）。
set -euo pipefail
cd "$(dirname "$0")"

STAGE=${1:-all}
CFG=${CFG:-fed_config_casia1_unet_quick_sd.yaml}
CKPT=${CKPT:-runs_fed/u_c1q_sd/global.pth}
EXP=${EXP:-paper/figures/qualitative_external}
case "$EXP" in /*) EXP_ABS="$EXP" ;; *) EXP_ABS="$(pwd)/$EXP" ;; esac
PER_DOMAIN=${PER_DOMAIN:-2}
CANDIDATES_PER_DOMAIN=${CANDIDATES_PER_DOMAIN:-8}
SEED=${SEED:-42}
GPU=${GPU:-0}
DEVICE=${DEVICE:-auto}
EXT_ROOT=${EXT_ROOT:-/home/qibing/文档/ding/FL}
WEIGHTS_DIR=${WEIGHTS_DIR:-$EXT_ROOT/weights}
METHODS=${METHODS:-ASIA-FL,TruFor,IML-ViT,Relay-ViT,SparseViT}

do_export() {
  # 导出候选池（每域 CANDIDATES_PER_DOMAIN 个，按 ASIA-FL 逐图 IoU 取前 K），
  # 由 select 在外部结果收集后挑出最终 PER_DOMAIN 个展示样例
  python fed_tools/external_qual.py export \
      --config "$CFG" --ckpt "$CKPT" --out "$EXP_ABS" \
      --per-domain "$PER_DOMAIN" --candidates-per-domain "$CANDIDATES_PER_DOMAIN" \
      --seed "$SEED" --device "$DEVICE"
}

# 自动查找辅助：在 EXT_ROOT 下按“候选目录名 → 标记文件（可含相对路径）”定位官方仓库
_find_marker_dir() {
  local root="$1" marker="$2" c all hit suffix
  shift 2
  for c in "$@"; do
    if [ -f "$root/$c/$marker" ]; then
      printf '%s\n' "$root/$c"
      return 0
    fi
  done
  all=$(find "$root" -maxdepth 6 \
      \( -type d \( -name data_dir -o -name .git -o -name paper -o -name output \
          -o -name archive -o -name runs_fed -o -name __pycache__ \) -prune \) -o \
      \( -type f -path "*/$marker" -print \) 2>/dev/null | sort || true)
  if [ -n "$all" ]; then
    hit="${all%%$'\n'*}"
    suffix="/$marker"
    printf '%s\n' "${hit%$suffix}"
  fi
  return 0
}

# 自动查找辅助：按文件名模式在 root 下找权重（返回排序后的第一个）
_find_weight() {
  local root="$1" pat all hit
  shift
  for pat in "$@"; do
    all=$(find "$root" -maxdepth 3 \
        \( -type d \( -name data_dir -o -name .git -o -name paper -o -name output \
            -o -name archive -o -name runs_fed -o -name __pycache__ \) -prune \) -o \
        \( -type f -iname "$pat" -print \) 2>/dev/null | sort || true)
    if [ -n "$all" ]; then
      hit="${all%%$'\n'*}"
      printf '%s\n' "$hit"
      return 0
    fi
  done
  return 0
}

# 在 EXT_ROOT（默认 /home/qibing/文档/ding/FL）下自动识别仓库与权重；
# 用户已显式设置的变量不覆盖。识别失败时保持为空，由 do_external/do_env 报错提示。
resolve_external_paths() {
  EXT_ROOT=${EXT_ROOT:-/home/qibing/文档/ding/FL}
  if [ ! -d "$EXT_ROOT" ]; then
    return 0
  fi
  if [ -z "${TRUFOR_DIR:-}" ]; then
    TRUFOR_DIR=$(_find_marker_dir "$EXT_ROOT" "test_docker/src/trufor_test.py" "TruFor-main" "TruFor")
  fi
  if [ -z "${RELAY_DIR:-}" ]; then
    RELAY_DIR=$(_find_marker_dir "$EXT_ROOT" "infer.py" "RelayFormer" "RelayFormer-main")
  fi
  if [ -z "${IMLVIT_DIR:-}" ]; then
    IMLVIT_DIR=$(_find_marker_dir "$EXT_ROOT" "iml_vit_model.py" "IML-ViT" "IML-ViT-main" "iml-vit")
  fi
  if [ -z "${SPARSEVIT_DIR:-}" ]; then
    SPARSEVIT_DIR=$(_find_marker_dir "$EXT_ROOT" "SparseViT_Mul.py" "SparseViT" "SparseViT-main" "sparsevit")
  fi

  if [ -z "${TRUFOR_WEIGHT:-}" ]; then
    if [ -n "${TRUFOR_DIR:-}" ]; then
      TRUFOR_WEIGHT=$(_find_weight "$TRUFOR_DIR" "trufor*.pth*" "*.pth*")
    fi
    if [ -z "${TRUFOR_WEIGHT:-}" ]; then
      TRUFOR_WEIGHT=$(_find_weight "$EXT_ROOT" "trufor*.pth*" "TruFor*.pth*")
    fi
  fi
  if [ -z "${RELAY_WEIGHT:-}" ]; then
    if [ -n "${RELAY_DIR:-}" ]; then
      RELAY_WEIGHT=$(_find_weight "$RELAY_DIR" "image-only*.pth*" "image_only*.pth*" "*relay*.pth*" "*.pth*")
    fi
    if [ -z "${RELAY_WEIGHT:-}" ]; then
      RELAY_WEIGHT=$(_find_weight "$EXT_ROOT" "image-only*.pth*" "image_only*.pth*" "*relay*.pth*")
    fi
  fi
  if [ -z "${IMLVIT_CKPT:-}" ]; then
    if [ -n "${IMLVIT_DIR:-}" ]; then
      IMLVIT_CKPT=$(_find_weight "$IMLVIT_DIR" "iml*vit*.pth*" "iml_vit*.pth*" "*.pth*")
    fi
    if [ -z "${IMLVIT_CKPT:-}" ]; then
      IMLVIT_CKPT=$(_find_weight "$EXT_ROOT" "iml*vit*.pth*" "imlvit*.pth*")
    fi
  fi
  if [ -z "${SPARSEVIT_CKPT:-}" ]; then
    if [ -n "${SPARSEVIT_DIR:-}" ]; then
      SPARSEVIT_CKPT=$(_find_weight "$SPARSEVIT_DIR" "*sparsevit*.pth*" "checkpoint*.pth*" "*.pth*")
    fi
    if [ -z "${SPARSEVIT_CKPT:-}" ]; then
      SPARSEVIT_CKPT=$(_find_weight "$EXT_ROOT" "*sparsevit*.pth*" "checkpoint.pth")
    fi
  fi
  return 0
}

_env_report() {
  # 打印 EXT_ROOT 下自动识别结果，并设置全局 ENV_MISS（未就绪项数量）
  local st ok miss=0
  echo "[env] EXT_ROOT=$EXT_ROOT  WEIGHTS_DIR=$WEIGHTS_DIR"
  if [ ! -d "$EXT_ROOT" ]; then
    echo "  [MISSING] EXT_ROOT 目录不存在（执行 setup 会自动创建）"
  fi
  for item in \
      "TRUFOR_DIR|${TRUFOR_DIR:-}|test_docker/src/trufor_test.py" \
      "TRUFOR_WEIGHT|${TRUFOR_WEIGHT:-}|" \
      "RELAY_DIR|${RELAY_DIR:-}|infer.py" \
      "RELAY_WEIGHT|${RELAY_WEIGHT:-}|" \
      "IMLVIT_DIR|${IMLVIT_DIR:-}|iml_vit_model.py" \
      "IMLVIT_CKPT|${IMLVIT_CKPT:-}|" \
      "SPARSEVIT_DIR|${SPARSEVIT_DIR:-}|SparseViT_Mul.py" \
      "SPARSEVIT_CKPT|${SPARSEVIT_CKPT:-}|"; do
    IFS='|' read -r _name _val _marker <<<"$item"
    if [ -z "$_val" ]; then
      st="MISSING"; ok=""
    elif [ -n "$_marker" ]; then
      if [ -f "$_val/$_marker" ]; then st="OK"; else st="BAD(${_marker}不存在)"; fi
    else
      if [ -f "$_val" ]; then st="OK"; else st="MISSING(文件不存在)"; fi
    fi
    printf "  %-16s %-4s %s\n" "$_name" "[$st]" "${_val:-（未识别）}"
    case "$st" in OK) ;; *) miss=$((miss + 1)) ;; esac
  done
  echo "[env] 未就绪项：$miss/8（可用 TRUFOR_DIR=... 等环境变量显式覆盖）"
  ENV_MISS=$miss
  return 0
}

_repo_url() {
  local path="$1"
  local base="${GITHUB_MIRROR:-https://github.com}"
  base="${base%/}"
  printf '%s/%s\n' "$base" "$path"
}

# 确保官方仓库存在：已就绪跳过；目标为空则 git clone（先克隆到临时目录，失败不污染目标）
_ensure_repo() {
  local name="$1" target="$2" url="$3" marker="$4" tmp u i=0
  local urls=("$url")
  if [ -f "$target/$marker" ]; then
    echo "[setup] $name 仓库已就绪: $target"
    return 0
  fi
  if [ -d "$target" ] && [ -n "$(ls -A "$target" 2>/dev/null || true)" ]; then
    echo "[setup][错误] $name 目录已存在但缺少标记文件 $marker: $target" >&2
    echo "              请确认该目录是否为 $name 官方仓库，或设置对应 *_DIR 变量指向正确路径" >&2
    return 1
  fi
  if ! command -v git >/dev/null 2>&1; then
    echo "[setup][错误] 未找到 git，无法克隆 $name（请先安装 git）" >&2
    return 1
  fi
  mkdir -p "$(dirname "$target")"
  # 指定了 GH_PROXY 时优先走代理前缀；否则直连失败后自动尝试可用镜像
  if [ -n "${GH_PROXY:-}" ]; then
    urls=("${GH_PROXY%/}/$url" "$url")
  elif [ -z "${GITHUB_MIRROR:-}" ]; then
    urls+=("https://gh-proxy.com/$url" "https://ghproxy.cn/$url")
  fi
  for u in "${urls[@]}"; do
    i=$((i + 1))
    tmp="${target}.clone_tmp.$$.${i}"
    echo "[setup] 克隆 $name: $u -> $target"
    if git clone --depth 1 "$u" "$tmp" && [ -f "$tmp/$marker" ]; then
      if [ -d "$target" ]; then rmdir "$target" 2>/dev/null || true; fi
      mv "$tmp" "$target"
      echo "[setup] $name 仓库就绪: $target"
      return 0
    fi
    echo "[setup] 该源克隆失败: $u"
    if [ -d "$tmp" ]; then rm -rf "$tmp"; fi
  done
  echo "[setup][错误] 克隆 $name 失败（已尝试: ${urls[*]}；可设 https_proxy 或 GH_PROXY）" >&2
  return 1
}

# 通用下载：curl 断点续传；失败则清掉 .part 重下一次
_dl_curl() {
  local url="$1" out="$2" label="$3" tmp
  tmp="${out}.part"
  mkdir -p "$(dirname "$out")"
  echo "[setup] 下载 $label: $url"
  if curl -fL --retry 3 --retry-delay 3 -C - -o "$tmp" "$url" && [ -s "$tmp" ]; then
    mv -f "$tmp" "$out"
    return 0
  fi
  echo "[setup] 断点续传失败，重新下载 $label ..."
  rm -f "$tmp"
  if curl -fL --retry 3 --retry-delay 3 -o "$tmp" "$url" && [ -s "$tmp" ]; then
    mv -f "$tmp" "$out"
    return 0
  fi
  rm -f "$tmp"
  echo "[setup][错误] 下载失败: $label" >&2
  return 1
}

# Hugging Face 下载（优先 HF_ENDPOINT，其次官方与 hf-mirror）
_dl_hf() {
  local path="$1" out="$2" label="$3" base
  local bases=()
  if [ -n "${HF_ENDPOINT:-}" ]; then bases+=("${HF_ENDPOINT%/}"); fi
  bases+=("https://huggingface.co" "https://hf-mirror.com")
  for base in "${bases[@]}"; do
    if _dl_curl "$base/$path" "$out" "$label"; then
      return 0
    fi
    echo "[setup] 从 $base 下载失败，尝试下一个源..."
  done
  echo "[setup][错误] $label 所有源均失败（可设 HF_ENDPOINT=https://hf-mirror.com 或代理）" >&2
  return 1
}

# Google Drive 单文件下载：先直链，校验失败再自动安装/使用 gdown
_dl_gdrive() {
  local id="$1" out="$2" label="$3" tmp url sz
  tmp="${out}.part"
  if [ "${FORCE_DOWNLOAD:-0}" != "1" ] && [ -s "$out" ]; then
    echo "[setup] $label 已存在，跳过: $out"
    return 0
  fi
  mkdir -p "$(dirname "$out")"
  rm -f "$tmp"
  echo "[setup] 下载 $label (Google Drive id=$id)"
  url="https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t"
  if curl -fL --retry 3 --retry-delay 3 -o "$tmp" "$url" && [ -s "$tmp" ]; then
    sz=$(wc -c < "$tmp" | tr -d ' ')
    if [ "$sz" -gt 5000000 ] && [ "$(head -c 2 "$tmp" 2>/dev/null | tr -cd '[:print:]')" = "PK" ]; then
      mv -f "$tmp" "$out"
      return 0
    fi
    echo "[setup] 直链返回的不是有效权重（大小=${sz}B），改用 gdown..."
  fi
  rm -f "$tmp"
  if ! python -c "import gdown" >/dev/null 2>&1; then
    echo "[setup] 未检测到 gdown，尝试安装：python -m pip install gdown"
    if ! python -m pip install -q gdown; then
      echo "[setup][错误] gdown 安装失败，无法下载 $label（可手动下载放到 $out）" >&2
      return 1
    fi
  fi
  if python -m gdown "$id" -O "$tmp" && [ -s "$tmp" ]; then
    mv -f "$tmp" "$out"
    return 0
  fi
  rm -f "$tmp"
  # 兼容旧版 gdown 的 --id 写法
  if python -m gdown --id "$id" -O "$tmp" && [ -s "$tmp" ]; then
    mv -f "$tmp" "$out"
    return 0
  fi
  rm -f "$tmp"
  echo "[setup][错误] Google Drive 下载失败: $label（id=$id；可手动下载放到 $out，或设 IMLVIT_URL/SPARSEVIT_URL 直链）" >&2
  return 1
}

_setup_trufor_weight() {
  local out="$WEIGHTS_DIR/trufor.pth.tar" zip="$WEIGHTS_DIR/.cache/TruFor_weights.zip" tmpd got
  local zip_url="${TRUFOR_WEIGHT_URL:-https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip}"
  if [ "${FORCE_DOWNLOAD:-0}" != "1" ] && [ -s "$out" ]; then
    echo "[setup] TruFor 权重已存在，跳过: $out"
    return 0
  fi
  if [ "${FORCE_DOWNLOAD:-0}" = "1" ] || [ ! -s "$zip" ]; then
    mkdir -p "$(dirname "$zip")"
    _dl_curl "$zip_url" "$zip" "TruFor_weights.zip (260MB)" || return 1
  else
    echo "[setup] 使用已缓存的 TruFor_weights.zip: $zip"
  fi
  if command -v md5sum >/dev/null 2>&1; then
    got=$(md5sum "$zip" | awk '{print $1}')
    if [ "$got" != "7bee48f3476c75616c3c5721ab256ff8" ]; then
      echo "[setup][警告] TruFor_weights.zip MD5=$got 与官方 7bee48f3476c75616c3c5721ab256ff8 不一致，继续尝试解压..." >&2
    fi
  fi
  tmpd=$(mktemp -d)
  if command -v unzip >/dev/null 2>&1; then
    if ! unzip -o -q "$zip" "weights/trufor.pth.tar" -d "$tmpd"; then
      echo "[setup][错误] 解压 TruFor_weights.zip 失败（可能下载损坏，删除 $zip 后重试）" >&2
      rm -rf "$tmpd"
      return 1
    fi
  else
    if ! python - "$zip" "$tmpd" <<'PY'
import os
import sys
import zipfile

z = zipfile.ZipFile(sys.argv[1])
names = [n for n in z.namelist() if n.endswith("trufor.pth.tar")]
if not names:
    raise SystemExit("zip 内未找到 trufor.pth.tar")
z.extract(names[0], sys.argv[2])
PY
    then
      echo "[setup][错误] 解压 TruFor_weights.zip 失败（可能下载损坏，删除 $zip 后重试）" >&2
      rm -rf "$tmpd"
      return 1
    fi
  fi
  mkdir -p "$WEIGHTS_DIR"
  mv "$tmpd/weights/trufor.pth.tar" "$out"
  rm -rf "$tmpd"
  echo "[setup] TruFor 权重就绪: $out"
  return 0
}

_setup_imlvit_weight() {
  local variant="${IMLVIT_VARIANT:-default}" id fname out
  case "$variant" in
    default|"")
      id="1xXJGJPW1i5j9Pc1JKd7fJmIAQkvt9jY7"; fname="iml-vit_checkpoint.pth" ;;
    casiav2|20231014)
      id="1Rs9gsg6vZmzKOcwx4udB3-A0FwjfFenb"; fname="iml-vit_checkpoint_casiav2_20231014.pth" ;;
    trufor|20231104)
      id="1jlXw97GkyBbY4u5-e_liuhahKSQWCAFu"; fname="iml-vit_checkpoint_trufor_20231104.pth" ;;
    *)
      echo "[setup][错误] 未知 IMLVIT_VARIANT=$variant（可选 default/casiav2/trufor）" >&2
      return 1 ;;
  esac
  out="$WEIGHTS_DIR/$fname"
  if [ -n "${IMLVIT_URL:-}" ]; then
    if [ "${FORCE_DOWNLOAD:-0}" != "1" ] && [ -s "$out" ]; then
      echo "[setup] $fname 已存在，跳过: $out"
      return 0
    fi
    _dl_curl "$IMLVIT_URL" "$out" "IML-ViT 权重 $fname"
  else
    _dl_gdrive "$id" "$out" "IML-ViT 权重 $fname (350MB)"
  fi
}

_setup_sparsevit_weight() {
  local out="$WEIGHTS_DIR/sparsevit_checkpoint.pth"
  if [ -n "${SPARSEVIT_URL:-}" ]; then
    if [ "${FORCE_DOWNLOAD:-0}" != "1" ] && [ -s "$out" ]; then
      echo "[setup] SparseViT 权重已存在，跳过: $out"
      return 0
    fi
    _dl_curl "$SPARSEVIT_URL" "$out" "SparseViT 权重 checkpoint.pth"
  else
    _dl_gdrive "104BPPvLXkxuPu_NHaxjesdcdZ-ln92-G" "$out" "SparseViT 权重 checkpoint.pth"
  fi
}

do_setup() {
  # 按规则创建 EXT_ROOT/WEIGHTS_DIR，克隆缺失仓库并下载缺失权重
  resolve_external_paths
  WEIGHTS_DIR=${WEIGHTS_DIR:-$EXT_ROOT/weights}
  if ! mkdir -p "$EXT_ROOT" "$WEIGHTS_DIR"; then
    echo "[setup][错误] 无法创建目录: $EXT_ROOT / $WEIGHTS_DIR" >&2
    return 1
  fi
  local fails=0
  echo "[setup] 目标目录：EXT_ROOT=$EXT_ROOT  WEIGHTS_DIR=$WEIGHTS_DIR"

  # ---------- 仓库 ----------
  if [ -z "${TRUFOR_DIR:-}" ]; then
    _ensure_repo "TruFor" "$EXT_ROOT/TruFor-main" "$(_repo_url "grip-unina/TruFor.git")" "test_docker/src/trufor_test.py" || fails=$((fails + 1))
  else
    echo "[setup] TruFor 仓库已就绪: $TRUFOR_DIR"
  fi
  if [ -z "${RELAY_DIR:-}" ]; then
    _ensure_repo "RelayFormer" "$EXT_ROOT/RelayFormer" "$(_repo_url "WenOOI/RelayFormer.git")" "infer.py" || fails=$((fails + 1))
  else
    echo "[setup] RelayFormer 仓库已就绪: $RELAY_DIR"
  fi
  if [ -z "${IMLVIT_DIR:-}" ]; then
    _ensure_repo "IML-ViT" "$EXT_ROOT/IML-ViT" "$(_repo_url "SunnyHaze/IML-ViT.git")" "iml_vit_model.py" || fails=$((fails + 1))
  else
    echo "[setup] IML-ViT 仓库已就绪: $IMLVIT_DIR"
  fi
  if [ -z "${SPARSEVIT_DIR:-}" ]; then
    _ensure_repo "SparseViT" "$EXT_ROOT/SparseViT" "$(_repo_url "scu-zjz/SparseViT.git")" "SparseViT_Mul.py" || fails=$((fails + 1))
  else
    echo "[setup] SparseViT 仓库已就绪: $SPARSEVIT_DIR"
  fi

  # ---------- 权重 ----------
  if [ -z "${TRUFOR_WEIGHT:-}" ]; then
    _setup_trufor_weight || fails=$((fails + 1))
  else
    echo "[setup] TruFor 权重已就绪: $TRUFOR_WEIGHT"
  fi
  if [ -z "${RELAY_WEIGHT:-}" ]; then
    if [ -n "${RELAY_WEIGHT_URL:-}" ]; then
      _dl_curl "$RELAY_WEIGHT_URL" "$WEIGHTS_DIR/image-only.pth" "RelayFormer image-only.pth (1.1GB)" || fails=$((fails + 1))
    else
      _dl_hf "Wenn11/RelayFormer/resolve/main/image-only.pth" "$WEIGHTS_DIR/image-only.pth" "RelayFormer image-only.pth (1.1GB)" || fails=$((fails + 1))
    fi
  else
    echo "[setup] RelayFormer 权重已就绪: $RELAY_WEIGHT"
  fi
  if [ -z "${IMLVIT_CKPT:-}" ]; then
    _setup_imlvit_weight || fails=$((fails + 1))
  else
    echo "[setup] IML-ViT 权重已就绪: $IMLVIT_CKPT"
  fi
  if [ -z "${SPARSEVIT_CKPT:-}" ]; then
    _setup_sparsevit_weight || fails=$((fails + 1))
  else
    echo "[setup] SparseViT 权重已就绪: $SPARSEVIT_CKPT"
  fi

  resolve_external_paths
  # 若 WEIGHTS_DIR 位于 EXT_ROOT 之外，resolve 扫不到时用刚下载的固定路径兜底
  if [ -z "${TRUFOR_WEIGHT:-}" ] && [ -s "$WEIGHTS_DIR/trufor.pth.tar" ]; then TRUFOR_WEIGHT="$WEIGHTS_DIR/trufor.pth.tar"; fi
  if [ -z "${RELAY_WEIGHT:-}" ] && [ -s "$WEIGHTS_DIR/image-only.pth" ]; then RELAY_WEIGHT="$WEIGHTS_DIR/image-only.pth"; fi
  if [ -z "${IMLVIT_CKPT:-}" ]; then
    for f in "$WEIGHTS_DIR"/iml-vit_checkpoint*.pth; do [ -s "$f" ] && { IMLVIT_CKPT="$f"; break; }; done
  fi
  if [ -z "${SPARSEVIT_CKPT:-}" ] && [ -s "$WEIGHTS_DIR/sparsevit_checkpoint.pth" ]; then SPARSEVIT_CKPT="$WEIGHTS_DIR/sparsevit_checkpoint.pth"; fi

  if [ "$fails" -gt 0 ]; then
    echo "[setup] 完成，但有 $fails 项失败（详见上方错误；修复网络后重跑本命令即可续传/跳过已完成项）" >&2
  else
    echo "[setup] 全部仓库与权重已就绪"
  fi
  return 0
}

do_env() {
  # 打印识别结果；若有 MISSING 则自动执行 setup，然后复查
  resolve_external_paths
  _env_report
  if [ "$ENV_MISS" -gt 0 ] && [ "${NO_AUTO_SETUP:-0}" != "1" ]; then
    echo "[env] 发现 $ENV_MISS 项 MISSING，自动创建目录并下载仓库/权重（NO_AUTO_SETUP=1 可关闭）..."
    do_setup
    resolve_external_paths
    echo "[env] setup 后复查："
    _env_report
  fi
  return 0
}

do_external() {
  resolve_external_paths
  # 若已启用的 EXEC_* 对应仓库/权重缺失，先自动 setup（创建目录 + clone + 下载）
  local need_setup=0
  if [ "${EXEC_TRUFOR:-0}" = "1" ]; then
    if [ -z "${TRUFOR_DIR:-}" ] || [ ! -f "$TRUFOR_DIR/test_docker/src/trufor_test.py" ] || \
       [ -z "${TRUFOR_WEIGHT:-}" ] || [ ! -f "$TRUFOR_WEIGHT" ]; then
      need_setup=1
    fi
  fi
  if [ "${EXEC_RELAY:-0}" = "1" ]; then
    if [ -z "${RELAY_DIR:-}" ] || [ ! -f "$RELAY_DIR/infer.py" ] || \
       [ -z "${RELAY_WEIGHT:-}" ] || [ ! -f "$RELAY_WEIGHT" ]; then
      need_setup=1
    fi
  fi
  if [ "${EXEC_IMLVIT:-0}" = "1" ]; then
    if [ -z "${IMLVIT_DIR:-}" ] || [ ! -f "$IMLVIT_DIR/iml_vit_model.py" ] || \
       [ -z "${IMLVIT_CKPT:-}" ] || [ ! -f "$IMLVIT_CKPT" ]; then
      need_setup=1
    fi
  fi
  if [ "${EXEC_SPARSEVIT:-0}" = "1" ]; then
    if [ -z "${SPARSEVIT_DIR:-}" ] || [ ! -f "$SPARSEVIT_DIR/SparseViT_Mul.py" ] || \
       [ -z "${SPARSEVIT_CKPT:-}" ] || [ ! -f "$SPARSEVIT_CKPT" ]; then
      need_setup=1
    fi
  fi
  if [ "$need_setup" = "1" ] && [ "${NO_AUTO_SETUP:-0}" != "1" ]; then
    echo "[external] 检测到缺失的模型仓库/权重，自动执行 setup..."
    do_setup
    resolve_external_paths
  fi
  if [ ! -d "$EXT_ROOT" ]; then
    echo "[错误] EXT_ROOT 不存在: $EXT_ROOT（可用 EXT_ROOT=/path 覆盖）" >&2
    exit 1
  fi
  # 外部推理需要待测样例：若 export 尚未产出 samples_flat，则先自动导出一次
  if { [ "${EXEC_TRUFOR:-0}" = "1" ] || [ "${EXEC_RELAY:-0}" = "1" ] || \
       [ "${EXEC_IMLVIT:-0}" = "1" ] || [ "${EXEC_SPARSEVIT:-0}" = "1" ]; } && \
     [ ! -d "$EXP_ABS/samples_flat" -o -z "$(ls -A "$EXP_ABS/samples_flat" 2>/dev/null || true)" ]; then
    if [ "${NO_AUTO_EXPORT:-0}" = "1" ]; then
      echo "[错误] 未找到样例目录 $EXP/samples_flat（请先运行 bash run_external_qual.sh export，或去掉 NO_AUTO_EXPORT=1）" >&2
      exit 1
    fi
    echo "[external] 未找到样例目录 $EXP/samples_flat，先自动执行 export..."
    if [ ! -f "$CKPT" ]; then
      echo "[错误] export 需要检查点但文件不存在: $CKPT（可用 CKPT=... 指定 ASIA-FL 权重）" >&2
      exit 1
    fi
    do_export
    if [ ! -d "$EXP_ABS/samples_flat" ] || [ -z "$(ls -A "$EXP_ABS/samples_flat" 2>/dev/null || true)" ]; then
      echo "[错误] export 后仍未生成样例 $EXP/samples_flat，请检查 export 输出/CKPT 路径" >&2
      exit 1
    fi
    echo "[external] EXP_ABS=$EXP_ABS（样例 $(find "$EXP_ABS/samples_flat" -maxdepth 1 -type f 2>/dev/null | wc -l) 张）"
  fi
  # ---------- TruFor（官方 test_docker；权重下载：https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip） ----------
  if [ "${EXEC_TRUFOR:-0}" = "1" ]; then
    if [ -z "${TRUFOR_DIR:-}" ] || [ ! -f "$TRUFOR_DIR/test_docker/src/trufor_test.py" ]; then
      echo "[错误] 未找到 TruFor 仓库（找 $EXT_ROOT 下含 test_docker/src/trufor_test.py 的目录；可用 TRUFOR_DIR=... 指定）" >&2
      exit 1
    fi
    if [ -z "${TRUFOR_WEIGHT:-}" ] || [ ! -f "$TRUFOR_WEIGHT" ]; then
      echo "[错误] 未找到 TruFor 权重（找 trufor*.pth*；可用 TRUFOR_WEIGHT=... 指定；下载 https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip 解压）" >&2
      exit 1
    fi
    mkdir -p "$EXP_ABS/raw/TruFor"
    ( cd "$TRUFOR_DIR/test_docker/src" && \
      python trufor_test.py -gpu "$GPU" -in "$EXP_ABS/samples_flat" \
          -out "$EXP_ABS/raw/TruFor" TEST.MODEL_FILE "$TRUFOR_WEIGHT" )
  fi
  # ---------- IML-ViT（官方仓库 SunnyHaze/IML-ViT；适配器 infer_imlvit.py） ----------
  if [ "${EXEC_IMLVIT:-0}" = "1" ]; then
    if [ -z "${IMLVIT_DIR:-}" ] || [ ! -f "$IMLVIT_DIR/iml_vit_model.py" ]; then
      echo "[错误] 未找到 IML-ViT 仓库（找 $EXT_ROOT 下含 iml_vit_model.py 的目录；可用 IMLVIT_DIR=... 指定）" >&2
      exit 1
    fi
    if [ -z "${IMLVIT_CKPT:-}" ] || [ ! -f "$IMLVIT_CKPT" ]; then
      echo "[错误] 未找到 IML-ViT 权重（找 iml*vit*.pth*；可用 IMLVIT_CKPT=... 指定）" >&2
      exit 1
    fi
    mkdir -p "$EXP_ABS/raw/IML-ViT"
    python fed_tools/ext_infer/infer_imlvit.py \
        --repo "$IMLVIT_DIR" --ckpt "$IMLVIT_CKPT" \
        --input_dir "$EXP_ABS/samples_flat" --out_dir "$EXP_ABS/raw/IML-ViT" \
        --device "${EXT_DEVICE:-cuda}"
  fi
  # ---------- SparseViT（官方仓库 scu-zjz/SparseViT；适配器 infer_sparsevit.py） ----------
  if [ "${EXEC_SPARSEVIT:-0}" = "1" ]; then
    if [ -z "${SPARSEVIT_DIR:-}" ] || [ ! -f "$SPARSEVIT_DIR/SparseViT_Mul.py" ]; then
      echo "[错误] 未找到 SparseViT 仓库（找 $EXT_ROOT 下含 SparseViT_Mul.py 的目录；可用 SPARSEVIT_DIR=... 指定）" >&2
      exit 1
    fi
    if [ -z "${SPARSEVIT_CKPT:-}" ] || [ ! -f "$SPARSEVIT_CKPT" ]; then
      echo "[错误] 未找到 SparseViT 权重（找 *sparsevit*.pth* / checkpoint.pth；可用 SPARSEVIT_CKPT=... 指定）" >&2
      exit 1
    fi
    mkdir -p "$EXP_ABS/raw/SparseViT"
    python fed_tools/ext_infer/infer_sparsevit.py \
        --repo "$SPARSEVIT_DIR" --ckpt "$SPARSEVIT_CKPT" \
        --input_dir "$EXP_ABS/samples_flat" --out_dir "$EXP_ABS/raw/SparseViT" \
        --device "${EXT_DEVICE:-cuda}"
  fi
  # ---------- RelayFormer（论文中的 Relay-ViT；官方 infer.py 只存二值 mask，collect 用 --mode mask） ----------
  if [ "${EXEC_RELAY:-0}" = "1" ]; then
    if [ -z "${RELAY_DIR:-}" ] || [ ! -f "$RELAY_DIR/infer.py" ]; then
      echo "[错误] 未找到 RelayFormer 仓库（找 $EXT_ROOT 下含 infer.py 的目录；可用 RELAY_DIR=... 指定）" >&2
      exit 1
    fi
    if [ -z "${RELAY_WEIGHT:-}" ] || [ ! -f "$RELAY_WEIGHT" ]; then
      echo "[错误] 未找到 RelayFormer 权重（找 image-only*.pth*；可用 RELAY_WEIGHT=... 指定；https://huggingface.co/Wenn11/RelayFormer 的 image-only.pth）" >&2
      exit 1
    fi
    mkdir -p "$EXP_ABS/raw/Relay-ViT"
    python fed_tools/ext_infer/infer_relayvit.py \
        --repo "$RELAY_DIR" --ckpt "$RELAY_WEIGHT" \
        --input_dir "$EXP_ABS/samples_flat" --out_dir "$EXP_ABS/raw/Relay-ViT" \
        --device "${EXT_DEVICE:-cuda}" --input_size "${RELAY_INPUT_SIZE:-1024}" \
        --grid_size "${RELAY_GRID_SIZE:-0}"
  fi
}

_collect_one() {
  local m="$1" mode="$2"
  if [ ! -d "$EXP_ABS/raw/$m" ]; then
    return 0
  fi
  if [ -z "$(find "$EXP_ABS/raw/$m" -type f -print -quit 2>/dev/null || true)" ]; then
    echo "[collect][跳过] $EXP/raw/$m 为空（$m 推理未运行/失败，未产出任何文件）" >&2
    return 0
  fi
  python fed_tools/external_qual.py collect --exp "$EXP_ABS" --method "$m" --src "$EXP_ABS/raw/$m" --mode "$mode"
}

do_collect() {
  # 仅对存在且非空的 raw/<方法>/ 收集；空目录跳过并提示，避免一个方法失败阻断其余方法
  _collect_one "TruFor"    "auto"
  _collect_one "IML-ViT"   "auto"
  _collect_one "Relay-ViT" "mask"
  _collect_one "SparseViT" "auto"
  do_status
  require_external
  return 0
}

do_status() {
  # 检查四种外部方法的原始输出与已收集预测；发现缺失时给出明确指引
  local n_samples miss=0 r p
  n_samples=$(find "$EXP_ABS/samples_flat" -maxdepth 1 -type f 2>/dev/null | wc -l | tr -d ' ')
  echo "[status] EXP=$EXP  候选样例=$n_samples"
  for m in TruFor IML-ViT Relay-ViT SparseViT; do
    r=0; p=0
    if [ -d "$EXP_ABS/raw/$m" ]; then
      r=$(find "$EXP_ABS/raw/$m" -type f 2>/dev/null | wc -l | tr -d ' ')
    fi
    if [ -d "$EXP_ABS/probs/$m" ]; then
      p=$(find "$EXP_ABS/probs/$m" -maxdepth 1 -name '*.npy' 2>/dev/null | wc -l | tr -d ' ')
    fi
    printf "  %-10s raw文件=%-4s 已收集probs=%s\n" "$m" "$r" "$p"
    if [ "$p" -eq 0 ]; then miss=$((miss + 1)); fi
  done
  echo "[status] 未就绪外部方法数：$miss/4"
  if [ "$miss" -gt 0 ]; then
    echo "[提示] 缺少预测的外部方法不会出现在对比图中（图里对应列显示 N/A）。"
    echo "       $EXP/raw/<方法>/ 为空说明还没有用该方法的官方代码对 samples_flat 推理；"
    echo "       export/collect 不会自动执行外部推理（ALL 也不含），需先按脚本头部说明逐方法推理。"
  fi
  return 0
}

require_external() {
  # select/render 前确认至少收集到 1 个外部方法，避免静默退化为只比较 ASIA-FL 自己
  local n=0 m
  for m in TruFor IML-ViT Relay-ViT SparseViT; do
    if [ "$(find "$EXP_ABS/probs/$m" -maxdepth 1 -name '*.npy' 2>/dev/null | wc -l | tr -d ' ')" -gt 0 ] 2>/dev/null; then
      n=$((n + 1))
    fi
  done
  if [ "$n" -eq 0 ] && [ "${ALLOW_NO_EXTERNAL:-0}" != "1" ]; then
    echo "[错误] 未收集到任何外部方法预测，无法做相对比较。" >&2
    echo "       请先用官方代码对 $EXP/samples_flat 推理，输出放入 $EXP/raw/<方法>/ 后重跑 collect；" >&2
    echo "       TruFor/Relay/IML-ViT/SparseViT 可设 EXEC_TRUFOR/EXEC_RELAY/EXEC_IMLVIT/EXEC_SPARSEVIT=1 由本脚本调用。" >&2
    echo "       仅想按 ASIA-FL 结果出图可显式设 ALLOW_NO_EXTERNAL=1。" >&2
    exit 1
  fi
  return 0
}

do_select() {
  require_external
  # 逐域挑出 ASIA-FL 相对已收集外部方法更优的样例用于定性展示（结果写 selection.json）
  python fed_tools/external_qual.py select --exp "$EXP_ABS" --methods "$METHODS" --per-domain "$PER_DOMAIN"
}

do_render() {
  require_external
  python fed_tools/external_qual.py render --exp "$EXP_ABS" --methods "$METHODS"
}

case "$STAGE" in
  env)     do_env ;;
  setup)   do_setup ;;
  export)  do_export ;;
  external) do_external ;;
  collect) do_collect ;;
  status)  do_status ;;
  select)  do_select ;;
  render)  do_render ;;
  all)     do_export; do_external; do_collect; do_select; do_render ;;
  *) echo "用法: bash run_external_qual.sh {env|setup|export|external|collect|status|select|render|all}"; exit 1 ;;
esac

echo "[done] $STAGE -> $EXP"
