"""业务线数据：命名规则/增强/多尺度掩膜全部沿用原仓库，只有"数据来源"可配。

与原实现逐条对齐的地方
----------------------
* 8 旋转增强：直接调用 `utils.load_tdata.data_aug`，同一函数对象。
* 多尺度掩膜：直接调用 `utils.load_tdata.generate_4masks`，返回 (m1,m2,m3,m4)。
* 掩膜命名：Columbia/CASIA2 `.tif→_gt.png`；COVERAGE `13t.tif→13forged.tif`；
  DSO `.png→_gt.png`；IMD2020/AutoSplice `→_mask.png`；NIST16 用 `alllist.txt`
  第二列。全部走同一套 `_mask_candidates()` 候选名，见文件末尾的 `KINDS` 声明。
* **掩膜极性**：原 `Finetune_TrainData` / `ValNIST16` 对 NIST16 的掩膜做了
  `torch.abs(mask-1)`（注释"nist16 mask 需要翻转"）。实测 NIST16 的掩膜
  白区占比 0.94（白=未篡改），必须翻；Columbia/COVERAGE/DSO 白区就是篡改区，
  不翻。翻转与否由 `KINDS[kind]['flip']` 决定，和原代码一致。
* 归一化：`torch.from_numpy(x.astype(np.float32)/255)`，与原来同式。

与原实现的必要差异（都写在注释里）
----------------------------------
1. 原 `Finetune_TrainData` 把 `path='./data_dir'`、`cls_fl=4`(NIST16) 写死，
   而且 `__getitem__` 忽略传入的 index（内部 `randrange` 重抽）→ 一个 epoch
   固定 160000 步。联邦需要"每条业务线自己的一份"，所以这里按业务线实例化；
   采样仍是有放回随机，epoch 长度用 `epoch_len` 显式给。
2. 原实现对 `image.shape` 直接三元解包，遇到灰度图/2 通道图会抛异常
   （本机 DSO 有 5 张这种图）。这里补齐成 3 通道，属读取兼容，不改任何口径。
3. 原实现要求 image/mask 尺寸严格相等否则抛异常；这里尺寸不等时把 mask
   缩到 image 尺寸并计数，避免一条脏数据打断整个联邦轮次。
"""

from __future__ import annotations

import os
import random
import re
from typing import Dict, List, Optional, Sequence, Tuple

import imageio.v2 as imageio
import numpy as np
import torch
import torch.utils.data as tud
from PIL import Image

from . import origapi
from .utils import ensure_dir

# ------------------------------------------------------------------ 布局声明
# 一个 kind = 一份"这个数据集的目录长什么样"的声明。读取逻辑只有**一套**：
# 按声明找目录 → 按文件名配对 → 配不上就剔除。加新数据集只需在下面加一行。
#
# 与实际磁盘（data_dir/）的对应关系：
#   data_dir/columbia   { fake/, mask/ }                    掩膜 <stem>_gt.png
#   data_dir/Coverage   { fake/, mask/ }                    fake/ 里 13t.tif 是篡改图，
#                                                           13.tif 是它的原图；掩膜 <stem>forged.tif
#   data_dir/DSO        { fake/, mask/ }                    掩膜 <stem>_gt.png
#   data_dir/NIST16     { fake/, mask/ }                    掩膜 <stem>_*_gt.png（极性翻转）
#   data_dir/IMD2020    { temper/, mask/ }                  掩膜 <stem>_mask.png，<stem>_orig 是原图
#   data_dir/AutoSplice { fake/ Forged_JPEG*/ Mask/ Caption/ Authentic/ }
#                                                           掩膜 <stem>_mask.png
#   data_dir/CASIA2     { fake/, Authentic/, mask/ }         掩膜 <stem>_gt.png
#
# 键含义：
#   pos     篡改图所在子目录（**按优先级**）。同一个 stem 出现在多个目录时取靠前的：
#           AutoSplice 的 fake / Forged_JPEG100 / 90 / 75 是同一批图的不同压缩质量，
#           不去重会把同一张图算三遍，等于给它 3 倍权重。
#   neg     真图所在子目录（掩膜记 None → 全 0 标签）。CASIA2/AutoSplice 的 Authentic/。
#   mask    掩膜所在子目录（**大小写不敏感**：AutoSplice 是 `Mask`，其余是 `mask`）。
#   flip    掩膜极性是否翻转（原代码只对 NIST16 做 `torch.abs(mask-1)`）。
#   manifest  老数据（G:/project/dataset/testdata）是清单形态；**有清单优先用清单**，
#           因为清单是作者圈定的样本集，比目录扫描更精确（Coverage 的 fake/ 里同时
#           躺着原图和篡改图，只有清单知道哪些是样本）。
#   two_col   清单每行两列（图 掩膜），NIST16 的 alllist.txt 是这种。
#   orig_sibling_t  COVERAGE：`13.tif` 是 `13t.tif` 的原图 → 当真图，
#                   不报"缺掩膜"（否则 Coverage 一半样本会被误报成缺掩膜）
#   orig_only       只收 `<stem>_orig` 这类原图（当纯真图源用）
KINDS: Dict[str, dict] = {
    "columbia": {"pos": ["fake"], "neg": [], "mask": ["mask"],
                 "flip": False, "manifest": "fake.txt"},
    "coverage": {"pos": ["fake", "image"], "neg": [], "mask": ["mask"],
                 "flip": False, "manifest": "fake.txt", "orig_sibling_t": True},
    "dso": {"pos": ["fake"], "neg": [], "mask": ["mask"],
            "flip": False, "manifest": "fake.txt"},
    "nist16": {"pos": ["fake", "probe"], "neg": [], "mask": ["mask"],
               "flip": True, "manifest": "alllist.txt", "two_col": True},
    # CASIA2（data_dir/CASIA2）：fake/ + Authentic/ + mask/。
    # 老形态 CASIA/CASIA1、CASIA/CASIA2 也在 pos 里列着，靠递归走下去。
    "casia": {"pos": ["fake", "CASIA1", "CASIA2"], "neg": ["Authentic", "Au"],
              "mask": ["mask"], "flip": False, "manifest": "fake.txt"},
    "imd2020": {"pos": ["temper", "fake", "fake_img"], "neg": [], "mask": ["mask"],
                "flip": False, "manifest": ""},
    "autosplice": {"pos": ["fake", "Forged_JPEG100", "Forged_JPEG90", "Forged_JPEG75"],
                   "neg": ["Authentic"], "mask": ["Mask", "mask"],
                   "flip": False, "manifest": ""},
    # 纯真图源（服务端）：目录里全是真图，掩膜全 0。
    # 注意不能翻！翻了就成"全是篡改"。
    "authentic": {"pos": [], "neg": ["."], "mask": [], "flip": False, "manifest": ""},
    # 从 IMD2020 里只抽 `<stem>_orig` 那批当纯真图源
    "imd2020_orig": {"pos": [], "neg": ["."], "mask": [], "flip": False,
                     "manifest": "", "orig_only": True},
}

_IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")# 同一 stem 有多种后缀的掩膜时按这个顺序取（png 最常见，tif 其次）
_EXT_RANK = {e: i for i, e in enumerate((".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"))}
# 这些目录名放的不是"待检图"，扫描时整枝跳过（大小写不敏感）
_NON_IMG_DIRS = {"mask", "masks", "gt", "ground_truth", "caption", "captions",
                 "json", "txt", "list", "lists", "label", "labels"}
# 原图标记：`c8zymv9_0_orig.jpg` 是 `c8zymv9_0.jpg` 的原始底图（真图，不该配掩膜）
_ORIG_MARKS = ("_orig", "_original", "_clean", "_pristine")

# 掩膜名里可能夹的"类型词"（NIST16 的 `<stem>_remove_gt.png` / `_splice_gt.png`）
_TYPE_TOKENS = ("remove", "splice", "mani", "manipulation", "copy_move", "copymove",
                "forged", "fake", "gt", "mask", "msk")

# 目录名 → kind 的别名（目录叫 CASIA2/AutoSplice 时也要能对上声明）
_KIND_ALIAS = {"casia2": "casia", "casia1": "casia",
               "autosplice": "autosplice", "imd2020": "imd2020"}


def normalize_kind(kind: str) -> str:
    """把目录名/配置里写的 kind 归一（`CASIA2` → `casia`，大小写不敏感）。"""
    k = str(kind or "").strip().lower()
    return _KIND_ALIAS.get(k, k)


def mask_to_255(mask: np.ndarray) -> np.ndarray:
    """把二值掩膜统一到 0/255 尺度（原实现只认 0/255）。

    原 `load_tdata.generate_4masks` 是 `mask.astype(float32) / 255` 再 `> 0.5` 判正，
    也就是**假定掩膜取值域是 0~255**。但常见数据集里 gt 图有两种写法：

    - `0/255` 灰度 PNG（本仓库原配数据就是这种）；
    - `0/1` 二值 PNG，或 PIL `mode='1'` 的 1-bit 图（imageio 读出来是 bool → 0/1）。

    第二种如果不归一到 0/255，整张掩膜会被判成全 0：训练照跑、loss 照降，
    但学的是"处处没有篡改"。全黑掩膜乘 255 仍是全黑，所以这一步没有副作用。
    """
    if mask.size and int(mask.max()) <= 1:
        return (mask > 0).astype(np.uint8) * 255
    return mask.astype(np.uint8, copy=False)


def read_mask(path: str) -> np.ndarray:
    """读掩膜并归一化到 0/255。

    多通道掩膜有两种常见写法，必须都能读成前景：

    * 灰度图被存成 RGB（三通道完全相同，如 CASIA2 的 `_gt.png`）；
    * 彩色掩膜（不同篡改类型用红/绿区分，如部分 NIST16/IMD2020 派生版本）。

    第一种取任一通道即可；第二种若只取通道 0，绿色掩膜会被整张读成 0
    （`(0,255,0)` 的 R 通道全是 0），症状与"掩膜全黑"一模一样。
    所以三通道互不相同就取前 3 通道的最大值；相同就取通道 0。
    **不看 alpha 通道**——RGBA 的 alpha 常是 255，取全局 max 会把整张图变成全白。
    """
    mk = imageio.imread(path)
    if mk.ndim == 3:
        if mk.shape[-1] >= 3:
            c0, c1, c2 = mk[..., 0], mk[..., 1], mk[..., 2]
            if np.array_equal(c0, c1) and np.array_equal(c0, c2):
                mk = c0                                  # 灰度复制的 RGB
            else:
                mk = np.max(mk[..., :3], axis=2)          # 彩色掩膜
        else:
            mk = mk[..., 0]
    if mk.dtype != np.uint8:
        mk = np.clip(mk, 0, 255).astype(np.uint8)
    return mask_to_255(mk)


# --------------------------------------------------------------------- 扫描
def _is_mask_like(name: str) -> bool:
    """这个文件名像不像掩膜（而不是待检图）。"""
    stem, ext = os.path.splitext(name.lower())
    if ext not in _EXT_RANK:
        return False
    return (stem.endswith("_mask") or stem.endswith("_gt")
            or stem.endswith("forged") or stem in ("mask", "masks", "gt"))


def _is_orig(stem: str) -> bool:
    s = stem.lower()
    return any(s.endswith(m) for m in _ORIG_MARKS)


def _subdirs_ci(ddir: str, names: Sequence[str]) -> List[str]:
    """按给定顺序找子目录，**大小写不敏感**。

    `Coverage` / `Mask` / `CASIA2` 这些写法在不同机器上大小写并不统一（Windows 上
    写错也能打开，Linux 的 GPU 机上就直接"目录不存在"）。这里统一按真实名字返回。
    `"."` 表示目录本身。
    """
    if not names:
        return []
    try:
        entries = os.listdir(ddir)
    except OSError:
        return []
    low = {e.lower(): e for e in entries}
    out = []
    for n in names:
        if n in (".", ""):
            out.append(ddir)
            continue
        e = low.get(str(n).lower())
        if e and os.path.isdir(os.path.join(ddir, e)):
            out.append(os.path.join(ddir, e))
    return out


def _walk_images(root: str, prune: Sequence[str] = (), want_masks: bool = False
                 ) -> List[str]:
    """递归取图；`prune` 里的目录名**整枝**跳过（掩膜 / 真图 / 标注 / 说明文件目录）。

    只剪枝不剪根：`prune` 里即使有 root 自己的名字也不影响（否则 `Authentic/`
    作真图目录时会把自己剪掉）。

    `want_masks=True` 时**不**过滤 `_mask`/`_gt` 这类文件名——索引掩膜目录时必须这样，
    否则掩膜会被"掩膜不像图"这条规则全部滤掉，索引恒为空、所有样本都报缺掩膜。
    """
    skip = {str(p).lower() for p in prune}
    out: List[str] = []
    for cur, subdirs, files in os.walk(root):
        subdirs[:] = sorted(s for s in subdirs if s.lower() not in skip)
        for fn in sorted(files):
            low = fn.lower()
            if not low.endswith(_IMG_EXT):
                continue
            if not want_masks and _is_mask_like(low):
                continue
            out.append(os.path.join(cur, fn))
    return out


def _mask_candidates(stem: str) -> List[str]:
    """图 stem → 掩膜 stem 的候选（**按优先级**，第一个命中即用）。

    覆盖的实际命名（都已在 data_dir 里核对过）：
      <stem>_gt.png      Columbia / CASIA2 / DSO
      <stem>_mask.png    IMD2020 / AutoSplice
      <stem>forged.tif   COVERAGE（图是 13t.tif）
      <stem>.jpg         Columbia 的测试副本（图是 .tif，掩膜是 .jpg）
    """
    s = stem.lower()
    keys = ["%s_gt" % s, "%s_mask" % s, "%s_forged" % s, "%sforged" % s]
    if s.endswith("t"):                    # COVERAGE：13t.tif → 13forged.tif
        keys.append("%sforged" % s[:-1])
        keys.append("%s_forged" % s[:-1])
    keys.append(s)                         # 同名不同后缀
    return keys


def _norm_stem(stem: str) -> str:
    """把掩膜 stem 归一成"图的 stem"：去掉 `_gt` / `_mask` / 类型词。

    NIST16 的掩膜是 `NC2016_0016_remove_gt.png`、`..._splice_gt.png`：
    图 stem `NC2016_0016` 与掩膜 stem 之间多了一个**类型词**，靠拼候选名永远拼不出来。
    归一化之后两边都落到 `nc2016_0016`，一次查表就对上（掩膜目录名、后缀都不用管）。
    """
    s = str(stem).lower()
    changed = True
    while changed:
        changed = False
        for t in _TYPE_TOKENS:
            for sep in ("_", ""):
                suf = sep + t
                if s.endswith(suf) and len(s) > len(suf):
                    s = s[:-len(suf)]
                    changed = True
                    break
            if changed:
                break
    return s


def _index_masks(roots: Sequence[Tuple[str, bool]], prune: Sequence[str] = ()
                 ) -> Tuple[Dict[str, Dict[str, bool]], Dict[str, Dict[str, bool]]]:
    """把候选掩膜目录建成两级索引，返回 `(按原名, 按归一化名)`。

    为什么要建索引：数据集之间的差异几乎全在命名上（`_gt` / `_mask` / `forged` /
    同名不同后缀 / 中间夹类型词）。逐张图去 `isfile` 七八种拼法是 O(8N) 次系统调用，
    几万张的目录上很肉；建一次索引是 O(N)，而且"到底有哪些候选"一目了然。

    为什么要记 `是否来自掩膜目录`：扁平布局（图与掩膜同目录）必须把图目录也索引
    进去，可那里放的是**待检图**。不区分的话，`<stem>` 这一档会把另一张同名的待检图
    当成掩膜配回来（`fake/x.jpg` 配 `Forged_JPEG75/x.jpg`），训练信号直接反了。
    """
    by_key: Dict[str, Dict[str, bool]] = {}
    by_norm: Dict[str, Dict[str, bool]] = {}
    for root, is_mask_root in roots:
        if not root or not os.path.isdir(root):
            continue
        for p in _walk_images(root, prune, want_masks=True):
            stem = os.path.splitext(os.path.basename(p))[0].lower()
            for table, key in ((by_key, stem), (by_norm, _norm_stem(stem))):
                d = table.setdefault(key, {})
                d[p] = bool(d.get(p, False) or is_mask_root)
    return by_key, by_norm


def _cands(idx: Dict[str, Dict[str, bool]], key: str, img_path: str
           ) -> List[Tuple[str, bool]]:
    """取某个候选 key 下的路径（按后缀优先级排序，去掉图自己）。"""
    d = idx.get(key)
    if not d:
        return []
    items = sorted(d.items(),
                   key=lambda kv: _EXT_RANK.get(os.path.splitext(kv[0])[1].lower(), 9))
    me = os.path.normcase(img_path)
    return [(p, from_mask) for p, from_mask in items if os.path.normcase(p) != me]


def _find_mask(img_path: str, idx, nidx=None) -> Optional[str]:
    """按候选名在索引里找掩膜；找不到返回 None。

    两轮：① 按"后缀公式"精确查（`_gt`/`_mask`/`forged`/同名不同后缀）；
    ② 归一化查（掩膜中间夹了 `_remove` 这类类型词，如 NIST16）。
    """
    by_key, by_norm = idx if nidx is None else (idx, nidx)
    stem = os.path.splitext(os.path.basename(img_path))[0]
    ext = os.path.splitext(img_path)[1].lower()
    keys = _mask_candidates(stem)
    for key in keys[:-1]:                  # 带明确后缀的候选
        for p, _ in _cands(by_key, key, img_path):
            return p
    for p, from_mask in _cands(by_key, keys[-1], img_path):
        # 最后一档是"同名不同后缀"：必须来自掩膜目录，或至少有不同后缀，
        # 否则就是把同批的另一张待检图当掩膜。
        if from_mask or os.path.splitext(p)[1].lower() != ext:
            return p
    for p, _ in _cands(by_norm, _norm_stem(stem), img_path):
        return p
    return None


def probe_mask(img_path: str) -> Optional[str]:
    """不建索引、直接按候选名附近找一次掩膜（探测目录性质用，`check_loss.py` 调）。

    只在"图的同目录 + 兄弟 mask/ 目录 + 父目录的 mask/"这三处找，够判定一个目录
    是篡改图目录还是真图目录，不用把几万张的目录整个走一遍。
    """
    stem = os.path.splitext(os.path.basename(img_path))[0]
    d = os.path.dirname(img_path)
    dirs = [d]
    dirs += _subdirs_ci(d, ["mask", "masks", "Mask", "Masks", "gt"])
    dirs += _subdirs_ci(os.path.dirname(d), ["mask", "masks", "Mask", "Masks"])
    me = os.path.normcase(img_path)
    for key in _mask_candidates(stem):
        for dd in dirs:
            for ext in _EXT_RANK:
                p = os.path.join(dd, key + ext)
                if os.path.normcase(p) != me and os.path.isfile(p):
                    return p
    want = _norm_stem(stem)                 # 归一化兜底（`_remove_gt` 这类）
    for dd in dirs:
        try:
            names = os.listdir(dd)
        except OSError:
            continue
        for fn in names:
            if _norm_stem(os.path.splitext(fn)[0]) != want:
                continue
            p = os.path.join(dd, fn)
            if os.path.normcase(p) != me and fn.lower().endswith(_IMG_EXT):
                return p
    return None


def _resolve_rel(tok: str, bases: Sequence[str]) -> Optional[str]:
    """把清单里的一列当成"相对某个目录的路径"逐个试，返回第一个存在的文件。"""
    tok = tok.strip().strip('"').replace("\\", "/")
    if not tok:
        return None
    for b in bases:
        if not b:
            continue
        p = os.path.join(b, tok)
        if os.path.isfile(p):
            return os.path.normpath(p)
    return None


def _scan_manifest(ddir: str, spec: dict, mpath: str, keep_missing: bool = False,
                   include_auth: bool = True):
    """清单形态：`fake.txt` / `alllist.txt` 说哪几张是样本，就是哪几张。

    列数**逐行自动判断**，不靠 kind 里的声明：
    * 整行能解析成一个存在的图（如 `splicing-01.png`，文件名里带空格也行）→ 单列，
      掩膜按 `_find_mask` 的候选名去找；
    * 整行解析不出来、但第一列是图、剩下的列是存在的掩膜（如
      `NC2016_0016.jpg NC2016_0016_remove_gt.png`）→ 两列，掩膜以清单为准。

    这样同一份代码既吃原仓库手写的单列清单，也吃本模块自动生成的
    `图 掩膜` 对应关系（IMD2020 / AutoSplice 那种没有官方清单的数据集）。
    """
    pos_dirs = _subdirs_ci(ddir, spec.get("pos") or [])
    pos_dir = pos_dirs[0] if pos_dirs else ddir
    mask_dirs = _subdirs_ci(ddir, spec.get("mask") or [])
    mask_dir = mask_dirs[0] if mask_dirs else ddir
    idx, nidx = _index_masks([(mask_dir, True), (ddir, True)], _NON_IMG_DIRS)

    with open(mpath, encoding="utf-8", errors="replace") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    img_bases = [pos_dir, ddir]
    msk_bases = [mask_dir, ddir, pos_dir]

    pairs: List[Tuple[str, Optional[str]]] = []
    missing: List[str] = []
    n_missing = 0
    n_no_image = 0
    for ln in lines:
        img = _resolve_rel(ln, img_bases)              # ① 整行就是一个图名
        msk = None
        if img is None:                               # ② 两列：图 掩膜
            toks = ln.split()
            if len(toks) >= 2:
                cand = _resolve_rel(toks[0], img_bases)
                if cand is not None:
                    img = cand
                    msk = _resolve_rel(" ".join(toks[1:]), msk_bases)
        if img is None:
            n_no_image += 1                    # 清单里有、磁盘上没这个文件
            if len(missing) < 8:
                missing.append(ln.split()[0] if ln.split() else ln)
            continue
        if msk is None:
            msk = _find_mask(img, idx, nidx)   # 单列：按候选名/归一化名找掩膜
        if msk is None:
            n_missing += 1                            # 有图没掩膜：不能当空掩膜训练
            if len(missing) < 8:
                missing.append(os.path.basename(img))
            if not keep_missing:
                continue
        pairs.append((img, msk))

    n_auth = 0
    n_orig = 0
    if include_auth:
        for d in _subdirs_ci(ddir, spec.get("neg") or []):
            for p in _walk_images(d, _NON_IMG_DIRS):
                pairs.append((p, None))
                n_auth += 1
        # 清单里只列"篡改图 ↔ 掩膜"，但目录里往往还躺着真图（`<stem>_orig`
        # 原始底图、COVERAGE 的 `<stem>.tif` 原图）。不补进来的话，同一份数据
        # "有清单"和"没清单"两种读法会得到不同的样本集——训练结果没法对齐。
        listed = {os.path.normcase(i) for i, _ in pairs}
        for d in pos_dirs:
            for p in _walk_images(d, _NON_IMG_DIRS):
                if os.path.normcase(p) in listed:
                    continue
                stem, fn = os.path.splitext(os.path.basename(p))
                if _is_orig(stem):
                    n_orig += 1
                elif spec.get("orig_sibling_t") and os.path.isfile(
                        os.path.join(os.path.dirname(p), stem + "t" + fn)):
                    n_orig += 1
                else:
                    continue
                pairs.append((p, None))

    return pairs, {"n": len(pairs), "n_missing_mask": n_missing, "n_auth": n_auth,
                   "n_orig": n_orig, "n_dup": 0, "n_no_image": n_no_image, "dir": ddir,
                   "manifest": os.path.basename(mpath),
                   "list": os.path.basename(mpath),
                   "pos_dirs": [os.path.basename(d) for d in pos_dirs],
                   "mask_dirs": [os.path.basename(d) for d in mask_dirs],
                   "missing_examples": missing}


def _scan_layout(ddir: str, spec: dict, keep_missing: bool = False,
                 include_auth: bool = True):
    """结构形态（GPU 机上的 data_dir）：按 `KINDS` 声明找目录，按文件名配对。

    流程只有四步：找目录 → 列图（去重）→ 配掩膜 → 配不上的剔除。
    真图（`Authentic/`、`<stem>_orig`、COVERAGE 的 `<stem>.tif`）以 mask=None
    进同一份 pairs，这样每个客户端的训练集都同时有正负两类。
    """
    pos_dirs = _subdirs_ci(ddir, spec.get("pos") or [])
    neg_dirs = _subdirs_ci(ddir, spec.get("neg") or []) if include_auth else []
    mask_dirs = _subdirs_ci(ddir, spec.get("mask") or [])

    # 声明的 pos 一个都不存在 → 退回"数据集目录本身就是图目录"的扁平形态
    if spec.get("pos") and not pos_dirs:
        pos_dirs = [ddir]
    if spec.get("pos") and not mask_dirs:
        mask_dirs = _subdirs_ci(ddir, ["mask", "Mask"])

    prune = set(_NON_IMG_DIRS) | {os.path.basename(d).lower() for d in neg_dirs}

    # ---- ① 列图：按 pos 优先级，同 stem 只保留第一次出现的（AutoSplice 三种 JPEG 质量）
    pos_imgs: List[str] = []
    seen, n_dup = set(), 0
    for d in pos_dirs:
        for p in _walk_images(d, prune):
            stem = os.path.splitext(os.path.basename(p))[0].lower()
            if stem in seen:
                n_dup += 1
                continue
            seen.add(stem)
            pos_imgs.append(p)

    # ---- ② 掩膜索引：显式 mask 目录 + 各 pos 目录下的 mask/ + pos 目录本身（扁平形态）
    roots: List[Tuple[str, bool]] = [(d, True) for d in mask_dirs]
    for d in pos_dirs:
        for sub in _subdirs_ci(d, ["mask", "Mask"]):
            if all(os.path.normcase(sub) != os.path.normcase(x) for x, _ in roots):
                roots.append((sub, True))
    for d in pos_dirs:                     # 图与掩膜同目录：索引进去，但标记"非掩膜目录"
        if all(os.path.normcase(d) != os.path.normcase(x) for x, _ in roots):
            roots.append((d, False))
    idx, nidx = _index_masks(roots, prune) if (pos_imgs or neg_dirs) else ({}, {})

    # ---- ③ 配对
    pairs: List[Tuple[str, Optional[str]]] = []
    missing: List[str] = []
    n_missing = n_orig = n_auth = 0
    for p in pos_imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        if _is_orig(stem):                 # `<stem>_orig`：篡改图的原始底图 = 真图
            n_orig += 1
            pairs.append((p, None))
            continue
        if spec.get("orig_sibling_t"):     # COVERAGE：13.tif 是 13t.tif 的原图
            d, fn = os.path.split(p)
            b, e = os.path.splitext(fn)
            if os.path.isfile(os.path.join(d, b + "t" + e)):
                n_orig += 1
                pairs.append((p, None))
                continue
        msk = _find_mask(p, idx, nidx)
        if msk is None:
            n_missing += 1
            if len(missing) < 8:
                missing.append(os.path.relpath(p, ddir))
            if not keep_missing:
                continue                   # 空掩膜 = "这张图没有篡改"，不能拿去训练
        pairs.append((p, msk))

    # ---- ④ 真图目录（Authentic/Au）：掩膜记 None → 全 0 标签
    for d in neg_dirs:
        for p in _walk_images(d, {os.path.basename(x).lower() for x in pos_dirs}):
            stem = os.path.splitext(os.path.basename(p))[0]
            if spec.get("orig_only") and not _is_orig(stem):
                continue
            n_auth += 1
            pairs.append((p, None))

    return pairs, {"n": len(pairs), "n_missing_mask": n_missing, "n_auth": n_auth,
                   "n_orig": n_orig, "n_dup": n_dup, "n_no_image": 0,
                   "dir": ddir, "list": "layout",
                   "pos_dirs": [os.path.basename(d) for d in pos_dirs],
                   "mask_dirs": [os.path.basename(d) for d in mask_dirs],
                   "missing_examples": missing}


def scan_domain(root: str, name: str, kind: str,
                keep_missing: bool = False, ddir: Optional[str] = None,
                include_auth: bool = True
                ) -> Tuple[List[Tuple[str, Optional[str]]], dict]:
    """返回 [(image, mask|None)] 与统计信息。

    `keep_missing=False`（默认）会把"配不上掩膜"的样本**剔除**，而不是当成空掩膜：
    空掩膜在 `mask_balance` 下等价于一条"这张图没有篡改"的强标签，
    用它训练就是在教模型漏检。需要看看到底缺哪些，就跑 `keep_missing=True`
    或看返回里的 `missing_examples`。

    两条读法（**有清单就一定用清单，没有就纯按目录结构，不写任何文件**）：
    1. 目录下有 `fake.txt` / `alllist.txt` → 清单形态，清单说哪些是样本就是哪些；
    2. 没有清单 → 按 `KINDS` 声明扫目录结构（只读，绝不落盘）。
    """
    from . import config as C
    kind = normalize_kind(kind)
    if kind not in KINDS:
        return [], {"n": 0, "n_missing_mask": 0, "n_auth": 0, "n_orig": 0, "n_dup": 0,
                    "dir": ddir or "", "error": "未知 kind %r（可选 %s）"
                    % (kind, sorted(KINDS)), "missing_examples": []}
    spec = KINDS[kind]
    if ddir is None:                 # 显式给了目录就不拼（允许数据分散在两处）
        ddir = root if (kind == "authentic" and not name) else os.path.join(root, name)
    ddir = C.casefix(ddir)
    if not os.path.isdir(ddir):
        return [], {"n": 0, "n_missing_mask": 0, "n_auth": 0, "n_orig": 0, "n_dup": 0,
                    "dir": ddir, "error": "目录不存在", "missing_examples": []}

    # ① 有清单就用清单（`alllist.txt` 优先于 `fake.txt`：两列更精确）
    cands = []
    for fn in (spec.get("manifest") or "", "alllist.txt", "fake.txt"):
        if fn and fn not in cands:
            cands.append(fn)
    for fn in cands:
        mpath = os.path.join(ddir, fn)
        if os.path.isfile(mpath):
            pairs, st = _scan_manifest(ddir, spec, mpath, keep_missing, include_auth)
            if pairs:
                return pairs, st
    if not (spec.get("pos") or spec.get("neg")):
        return [], {"n": 0, "n_missing_mask": 0, "n_auth": 0, "n_orig": 0, "n_dup": 0,
                    "dir": ddir, "error": "kind %s 没有声明 pos/neg" % kind,
                    "missing_examples": []}
    # ② 没有清单（或清单一条都配不上）：按目录结构扫，纯只读
    return _scan_layout(ddir, spec, keep_missing, include_auth)


# --------------------------------------------------------------------- 读图
def _to_three_channel(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return np.stack([img] * 3, axis=-1)
    if img.shape[-1] == 4:
        rgba = img.astype(np.float32)
        a = (rgba[..., 3:4] / 255.0)
        rgb = rgba[..., :3] * a + (1.0 - a) * 255.0
        return rgb.astype(np.uint8)
    if img.shape[-1] == 1:
        return np.repeat(img, 3, axis=-1)
    return img


class DomainDataset(tud.Dataset):
    """一条业务线的本地数据集（含增强 / 极性 / 多尺度掩膜）。"""

    def __init__(self, pairs: Sequence[Tuple[str, Optional[str]]],
                 crop_size: Sequence[int] = (256, 256), aug: bool = False,
                 flip: bool = False, epoch_len: int = 0, seed: int = 0,
                 tag: str = ""):
        self.pairs = list(pairs)
        self.crop = (int(crop_size[0]), int(crop_size[1]))
        self.aug = bool(aug)
        self.flip = bool(flip)
        self.epoch_len = int(epoch_len) if epoch_len else len(self.pairs)
        self.seed = int(seed)
        self.tag = tag
        self._warned = set()
        self.checked_epochs = 0

    # 原实现的 __len__ 是固定采样数（160000），这里同样允许"一个 epoch 抽多少张"
    def __len__(self) -> int:
        return max(1, self.epoch_len)

    def _read(self, i: int):
        img_path, mask_path = self.pairs[i % len(self.pairs)]
        img = imageio.imread(img_path)
        img = _to_three_channel(img)

        ch, cw = self.crop
        if img.shape[0] != ch or img.shape[1] != cw:
            img = np.asarray(Image.fromarray(img).resize((cw, ch), resample=Image.BICUBIC))

        if mask_path is None:
            mask = np.zeros((ch, cw), dtype=np.uint8)
        else:
            mask = read_mask(mask_path)          # 0/1 或 1-bit 的掩膜会在这里归一化到 0/255
            if mask.shape[0] != ch or mask.shape[1] != cw:
                # 原实现会 raise；这里先对齐尺寸，计数后继续
                mask = np.asarray(Image.fromarray(mask).convert("L")
                                  .resize((cw, ch), resample=Image.BICUBIC))
                if self.tag not in self._warned:
                    self._warned.add(self.tag)
        return img, mask

    def __getitem__(self, index: int):
        m = origapi.orig()
        img, mask = self._read(index)

        # 原实现：同一个 aug_index 同时作用于图与掩膜，8 种旋转/翻转
        aug_index = random.randrange(0, 8) if self.aug else 0
        img = m["data_aug"](img, aug_index)
        mask = m["data_aug"](mask, aug_index)

        img = torch.from_numpy(img.astype(np.float32) / 255).permute(2, 0, 1)
        mask, m2, m3, m4 = m["generate_4masks"](mask)

        if self.flip:                       # NIST16：原代码 `torch.abs(mask-1)`
            mask = torch.abs(mask - 1)
            m2, m3, m4 = torch.abs(m2 - 1), torch.abs(m3 - 1), torch.abs(m4 - 1)

        return img, [mask, m2, m3, m4], 1


# --------------------------------------------------------------------- 切分
def three_way(n: int, train_frac: float = 0.7, admit_frac: float = 0.15,
              min_test: int = 20, seed: int = 0) -> Dict[str, List[int]]:
    """train / admit / test 三分。admit 只用于准入判定，test 只用于报告。

    为什么必须分开：准入判据（δW 注入后是否变好）如果和最终报告的集合是同一批
    样本，就等于"用测试集选模型"，federated 里的接受率会虚高。
    """
    idx = list(range(int(n)))
    rng = random.Random(int(seed))
    rng.shuffle(idx)

    n_test = max(int(min_test), int(round(n * max(0.0, 1.0 - train_frac - admit_frac))))
    # min_test 在小数据集上会吃掉整个训练集（limit=24 时 train 只剩 1 张），所以封顶
    n_test = min(n_test, max(1, int(round(n * 0.30))), max(0, n - 2))
    n_admit = max(1, int(round(n * admit_frac))) if n - n_test > 2 else 0
    n_admit = min(n_admit, max(0, n - n_test - 1))
    n_train = max(1, n - n_test - n_admit)
    if n_train + n_admit + n_test > n:                  # 小数据集兜底
        n_train = max(1, n - n_test - n_admit)

    te = sorted(idx[:n_test])
    ad = sorted(idx[n_test:n_test + n_admit])
    tr = sorted(idx[n_test + n_admit:n_test + n_admit + n_train])
    return {"train": tr, "admit": ad, "test": te}


def subset(pairs, ids):
    return [pairs[i] for i in ids]


def inspect_masks(pairs, n_sample: int = 32) -> dict:
    """抽样看掩膜极性与覆盖度——极性搞反是"训练效果差"的头号原因。

    真图（mask=None）**不计入** `gt_frac_mean`：现在每个客户端都会混进
    `Authentic/` 与 `_orig` 那批真图，把它们算进去会把均值稀释到看不出极性
    （真图本来就该是 0）。真图数量单列 `n_auth`。
    """
    if not pairs:
        return {"n_sample": 0, "gt_frac_mean": 0.0, "n_all_empty": 0,
                "n_auth": 0, "n_masked": 0}
    masked = [(i, m) for i, m in pairs if m]
    if not masked:
        return {"n_sample": 0, "gt_frac_mean": 0.0, "n_all_empty": 0,
                "n_auth": len(pairs), "n_masked": 0}
    step = max(1, len(masked) // max(1, n_sample))
    fr, empty = [], 0
    for _img, mask_path in masked[::step][:n_sample]:
        try:
            mk = read_mask(mask_path)
        except Exception:
            continue
        f = float((mk > 127).mean())
        fr.append(f)
        if f <= 1e-6:
            empty += 1
    return {"n_sample": len(fr), "gt_frac_mean": float(np.mean(fr)) if fr else 0.0,
            "n_all_empty": empty, "n_auth": len(pairs) - len(masked),
            "n_masked": len(masked)}


# --------------------------------------------------------------------- 装配
def _crop(cfg, img: int):
    return (int(img), int(img))


def build_domains(cfg: dict, img: int, limit: int = 0, verbose: bool = True) -> Dict[str, dict]:
    """每条业务线 = 一个客户端：本地 train / admit / test 三分。"""
    from . import config as C
    root = C.resolve(C.get(cfg, "project.data_root"))
    if not os.path.isdir(root):
        raise SystemExit("数据根目录不存在：%s" % root)

    names = list(C.get(cfg, "data.domains") or [])
    if not names:
        # 自动发现：带 fake/（或 Forged_*/temper/）子目录的就是一条业务线
        names = sorted(d for d in os.listdir(root)
                       if os.path.isdir(os.path.join(root, d))
                       and (_subdirs_ci(os.path.join(root, d), ["fake"])
                            or _subdirs_ci(os.path.join(root, d),
                                           ["Forged_JPEG100", "Forged_JPEG90",
                                            "Forged_JPEG75", "temper"])))
    if not names:
        raise SystemExit("在 %s 下没找到任何带 fake/（或 Forged_*/temper/）的数据集" % root)

    seed0 = int(C.get(cfg, "data.seed", 42))
    inc_auth = bool(C.get(cfg, "data.include_authentic", True))
    crop = _crop(cfg, img)
    out: Dict[str, dict] = {}
    for i, name in enumerate(names):
        # 路径：先按 data_root 解析，不存在再按项目根解析（`data_dir/autosplice` 这种
        # 跟着项目走的数据在外部 data_root 下是拼不出来的）。
        # kind 由**解析后目录的 basename** 决定，不是整串——否则写绝对路径就识别不出 kind。
        ddir = C.resolve_any(str(name), base=root)
        base = os.path.basename(ddir.rstrip("/\\"))
        kind = normalize_kind(base or str(name))
        if kind not in KINDS:
            print("[数据] !! 未知数据集 %r（解析到 %s；可选 kind %s），跳过"
                  % (name, ddir, sorted(KINDS)))
            continue
        if not os.path.isdir(ddir):
            alt = C.resolve(str(name))
            tried = (ddir if os.path.normcase(alt) == os.path.normcase(ddir)
                     else "%s 或 %s" % (ddir, alt))
            print("[数据] !! %s 目录不存在（试过 %s），跳过" % (name, tried))
            continue
        pairs, st = scan_domain(root, name, kind, ddir=ddir, include_auth=inc_auth)
        if not pairs:
            why = st.get("error") or ("扫到 %d 条但都没有可用掩膜"
                                      % int(st.get("n_missing_mask", 0)))
            print("[数据] !! %s 没扫到可用配对（%s），跳过" % (name, why))
            continue
        # 只有真图、没有一张篡改图（掩膜目录还没同步）→ 这个客户端只会把模型往
        # "处处无篡改"推，没有参与联邦的价值，直接跳过并说清楚。
        if not any(m for _i, m in pairs):
            print("[数据] !! %s 一条篡改图都没有（只有 %d 张真图）：%s 是空的？"
                  "该业务线跳过——只喂真图会让模型学成 处处无篡改。"
                  % (name, len(pairs), "/".join(KINDS[kind].get("pos") or ["-"])))
            continue
        if st.get("n_no_image", 0):
            print("[数据] %s：清单里有 %d 条图在磁盘上不存在（只同步了目录结构？），"
                  "已跳过。示例：%s"
                  % (name, st["n_no_image"],
                     "、".join(st.get("missing_examples", [])[:3]) or "-"))
        if st.get("n_missing_mask", 0):
            print("[数据] %s：剔除 %d 条缺掩膜样本（当空掩膜训练等于教模型漏检）"
                  % (name, st["n_missing_mask"]))
        if st.get("n_dup", 0):
            print("[数据] %s：跳过 %d 张同 stem 的重复图（同一张图在不同质量目录里）"
                  % (name, st["n_dup"]))
        if limit:
            rng = random.Random(seed0 + i)
            pairs = rng.sample(pairs, min(limit, len(pairs)))
            pairs.sort()
        sp = three_way(len(pairs), float(C.get(cfg, "data.train_frac", 0.7)),
                       float(C.get(cfg, "data.admit_frac", 0.15)),
                       int(C.get(cfg, "data.min_test", 20)), seed=seed0 + i)
        flip = bool(KINDS[kind]["flip"])
        tr_pairs = subset(pairs, sp["train"])
        out[name] = {
            "name": name, "kind": kind, "root": os.path.join(root, name), "pairs": pairs,
            "split": sp, "scan": st, "flip": flip,
            "train": DomainDataset(tr_pairs, crop, aug=True, flip=flip,
                                   epoch_len=len(tr_pairs), seed=seed0 + i, tag=name + "/train"),
            "admit": DomainDataset(subset(pairs, sp["admit"]), crop, aug=False, flip=flip,
                                   tag=name + "/admit"),
            "test": DomainDataset(subset(pairs, sp["test"]), crop, aug=False, flip=flip,
                                  tag=name + "/test"),
            # 极性与白区占比是"整条业务线"的属性，必须在全量 pairs 上抽样；
            # 只看 test 分片会在小数据集上抽到全是真图，误报"掩膜为 0"。
            "mask_info": inspect_masks(pairs, n_sample=min(64, max(1, len(pairs)))),
            "n_pos": sum(1 for _i, m in pairs if m),
            "n_neg": sum(1 for _i, m in pairs if not m),
        }

    if len(out) < len(names):
        print("[数据] !! 只装配起 %d/%d 条业务线（%s）：先跑 "
              "`python fed_tools/check_data.py` 看缺的是清单、还是图/掩膜文件"
              % (len(out), len(names), "、".join(n for n in names if n not in out)),
              flush=True)

    if verbose and out:
        from .utils import f, hr, table
        hr("业务线（客户端）数据")
        rows = []
        for n, d in out.items():
            sp = d["split"]
            mi = d["mask_info"]
            rows.append([n, d["kind"], len(d["pairs"]), d["n_pos"], d["n_neg"],
                         len(sp["train"]), len(sp["admit"]),
                         len(sp["test"]), f(mi["gt_frac_mean"], 4),
                         "yes" if d["flip"] else "no",
                         d["scan"]["n_missing_mask"],
                         "+".join(d["scan"].get("pos_dirs", [])) or "-"])
        for line in table(["业务线", "kind", "总数", "篡改图", "真图", "train", "admit",
                           "test", "掩膜白区占比", "翻转", "缺掩膜", "来源目录"], rows,
                          rights=[False, False, True, True, True, True, True, True,
                                  True, False, True, False]):
            print(line)
        nopos = [n for n, d in out.items() if not d["n_pos"]]
        if nopos:
            print("[数据] !! 这些业务线一张篡改图都没配上掩膜（%s）：只剩真图，"
                  "训练会退化成\"处处无篡改\"。查 pos/mask 目录声明。" % nopos)
        bad = [n for n, d in out.items()
               if d["n_pos"] and d["mask_info"]["gt_frac_mean"] <= 1e-6]
        if bad:
            print("[数据] !! 这些业务线的掩膜白区占比为 0：%s —— 极性/配对有问题，"
                  "先跑 `python fed_tools/check_data.py`，别急着训练" % bad)
        hi = [n for n, d in out.items() if d["mask_info"]["gt_frac_mean"] > 0.8]
        if hi:
            print("[数据] 注意：%s 的白区占比 > 0.8，说明掩膜白=未篡改（原代码对 NIST16 做翻转）。"
                  "已按 kind 规则自动处理。" % hi)
    return out


class SourceMixSampler(torch.utils.data.Sampler):
    """多源按配额混采：每步按 source 权重抽源，再在源内均匀抽样本。

    为什么需要：预训练集常是"少量篡改图 + 大量真图"（本机 CASIA 920 : CASIA2/Au 7491
    ≈ 1:8）。纯随机采样下，一个 batch 8 张全是真图的概率 ~0.4，这些 batch 里一个
    正像素都没有，平衡 BCE 直接退化成 0.5 常数的回归，模型学不到定位。
    """

    def __init__(self, sizes: Sequence[int], weights: Sequence[float],
                 length: int = 0, seed: int = 0):
        self.sizes = [int(s) for s in sizes]
        self.offsets = []
        off = 0
        for s in self.sizes:
            self.offsets.append(off)
            off += s
        w = np.asarray([float(x) for x in weights], dtype=np.float64)
        if w.size != len(self.sizes) or w.sum() <= 0:
            w = np.asarray(self.sizes, dtype=np.float64)
        self.prob = w / w.sum()
        self.length = int(length) if length else int(sum(self.sizes))
        self.seed = int(seed)

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + getattr(self, "_epoch", 0))
        self._epoch = getattr(self, "_epoch", 0) + 1
        src = torch.multinomial(torch.as_tensor(self.prob, dtype=torch.double),
                                self.length, replacement=True, generator=g)
        out = []
        for s in src.tolist():
            k = int(torch.randint(0, self.sizes[s], (1,), generator=g))
            out.append(self.offsets[s] + k)
        return iter(out)

    def __len__(self):
        return self.length


class ConcatDataset(tud.Dataset):
    """把多个源拼起来（配合 SourceMixSampler 用）。"""

    def __init__(self, datasets: Sequence[tud.Dataset]):
        self.datasets = list(datasets)
        self.offsets, off = [], 0
        for d in self.datasets:
            self.offsets.append(off)
            off += len(d)
        self.n = off

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        # 取模：`samples_per_epoch` 可能大于数据集本身（原 train.py 的 train_num=160000
        # 就是这么干的——一个 epoch 是对同一批图有放回地抽 160000 次）。不取模时
        # 采样器给出的全局下标会越界，报的是 IndexError，看起来像数据坏了。
        i = int(i) % self.n
        for d, off in zip(reversed(self.datasets), reversed(self.offsets)):
            if i >= off:
                return d[i - off]
        raise IndexError(i)


# --------------------------------------------------- 原图分组（防近似重复泄漏）
# CASIA v2 的文件名形如
#     Tp_D_CND_M_N_art00076_art00077_10289.tif
#     Tp_D_CND_M_N_art00077_art00076_10290.tif   ← 同一对原图，角色互换
# 中间那串编号（art00076 / ani00018 / sec00096 …）是**原始照片**的 id。
# 一张原图会被反复拼接成好几张篡改图，所以"图"不是独立样本、"原图"才是。
# 按图切分时，同一原图的不同变体会同时落进 train 和 val —— 验证集分数会被
# 训练集里的近邻撑高，这是医学/取证数据集里最常见的隐性泄漏。
#
# ⚠ 2026-12-11：位数从"固定 5 位"放宽到 4~5 位。
#   CASIA **v1** 的编号只有 4 位：
#       Sp_D_CND_A_pla0005_pla0023_0281.jpg   ← pla0005 是 3 字母+**4** 位数字
#   旧正则 `\d{5}` 在 v1 上**一条都匹配不到**（实测 920/920 返回空元组），
#   后果是 `_src_groups` 把每张图各当一组 → `val_split: group` 实际退化成
#   随机切分、"源图不相交"这句承诺完全不成立，而且**不会报错**。
#   放宽到 4~5 位后：v1 920/920 命中 2 个编号（717 组），v2 5123/5123 命中
#   （3457 组），两组都保持原行为。
_SRC_ID_RE = re.compile(r"([A-Za-z]{2,5}\d{4,5})")


def _src_ids(path) -> tuple:
    """从文件名里抽出原图编号。抽不到（如 `39436.jpg` 这类真图）返回空元组。"""
    stem = os.path.splitext(os.path.basename(str(path)))[0]
    return tuple(sorted(set(_SRC_ID_RE.findall(stem))))


def _src_groups(pairs, idx=None) -> Dict[tuple, List[int]]:
    """按**同一组原图编号**分组。返回 {源图组合: [样本下标]}。

    注意不能做"共享任一编号"的传递闭包：CASIA2 的拼接关系近似随机二分图，
    连通分量会把 5000 多张图并成一个组件（实测整个验证集只剩 1 组），分组就失去意义。
    这里用**精确的源图组合**（角色互换算同一组）作 key，是保守口径。
    """
    idx = list(range(len(pairs))) if idx is None else list(idx)
    out: Dict[tuple, List[int]] = {}
    for i in idx:
        # 抽不到源图号的（真图、或命名不规则的图）各自成组，否则会被并成一组
        out.setdefault(_src_ids(pairs[i][0]) or ("__uniq_%d__" % i,), []).append(i)
    return out


def _subset_by_group(pairs, frac: float, seed: int = 0, force_prefix: int = 0):
    """按**源图组**整组抽一部分训练样本（阶段 2：模拟客户端本地数据量）。

    为什么不按图抽：同一原图的多个篡改变体是近似重复样本，拆到"本地有/本地没有"
    两侧，会让"少数据"里混进近邻 —— 样本量看着少了，有效多样性没少，阶段 2 就白做。
    整组抽与 group split 的语义一致。

    `force_prefix=k`：前 k 张**强制保留**。因为 `_make_probe` 取的是 `pairs[:k]` 当训练
    探针，若不保留，阶段 1 与阶段 2 的 `tr_iou_fg` 就是两批不同的图，跨阶段没法比。

    `frac` 是"目标张数占传入 pairs 的比例"，实际按整组取，可能略超。
    """
    import random as _random
    frac = max(0.0, min(1.0, float(frac)))
    must = list(range(max(0, min(int(force_prefix), len(pairs)))))
    gs = list(_src_groups(pairs).values())
    _random.Random(int(seed)).shuffle(gs)
    want = max(len(must) + 1, int(round(len(pairs) * frac)))
    keep = set(must)
    for g in gs:
        if len(keep) >= want:
            break
        keep.update(g)
    return [pairs[i] for i in sorted(keep)]


def _leak_count(pairs, tr_idx, va_idx) -> int:
    """验证集里有多少张的原图也出现在训练集（= 近似重复泄漏的张数）。"""
    seen = set()
    for i in tr_idx:
        seen.update(_src_ids(pairs[i][0]))
    if not seen:
        return 0
    return sum(1 for i in va_idx if seen.intersection(_src_ids(pairs[i][0])))


def _pretrain_val_split(pairs, n_val: int, group: bool = False, seed: int = 0,
                        insample: bool = False):
    """预训练源的 train / val 切分，**保证验证集里有篡改图**。

    为什么不能写 `pairs[-n_val:]`
    ----------------------------
    `scan_domain` 把真图（`Authentic/`、`<stem>_orig`）**追加在 pairs 末尾**（见
    `_scan_layout` 的第 ④ 步）。`pairs[-n_val:]` 于是在"真图数 ≥ n_val"时切出的
    是**清一色真图**，一个正像素都没有。后果不是报错，而是静默地错：

      · `mask_balance` 对全零 gt 返回全 1 权重 → `bce_bal` 与 `bce` 逐位相同；
      · `n_img_nopos` 恰好 == 验证集大小（mainA 里是 362/362）；
      · 在"纯真图"上 `bce_bal` 越低意味着越少误报，也就是**越不预测篡改**。
        于是 `select_by=bce_bal` 会把"什么都输出 0"的那个 epoch 选成最优 ——
        mainA 的 pretrain.pth 实际只训了 1 个 epoch（best_ep=0）就被选中了，
        6 个 epoch 白跑，零样本 recall 只有 5%。

    所以改成**等距抽样**覆盖整个列表：篡改图在前、真图在后，等距取点天然按比例
    同时覆盖两类（CASIA2 约 69% 篡改 / 31% 真图）。

    返回 (train_pairs, val_pairs)。
    """
    n_val = int(n_val)
    if n_val <= 0 or len(pairs) <= n_val:
        return list(pairs), []

    if insample:
        # 样本内口径：验证集是**训练集的一个子集**，不剔任何样本。
        # 存在的唯一理由是与原脚本对齐 —— `utils/load_tdata.py::Finetune_TrainData`
        # 取 `int(len(contents)*1)` = 全部样本入训，`ValNIST16` 又读同一份清单，
        # 所以原 `train.py` 报的 segacc/IoU 天生是"训练集自身"。要证明本仓库的
        # 集中式训练能力不弱于原脚本，就必须在同一口径下比；换成持出集比，
        # 数一定会低，但那说明不了实现有问题（原脚本压根没这么测过）。
        # 代价：这个数**不能**当泛化成绩报，`--pretrain-split group` 才是干净口径。
        step = len(pairs) / float(n_val)
        idx = sorted({min(len(pairs) - 1, int(i * step + step / 2.0)) for i in range(n_val)})
        va = [pairs[i] for i in idx]
        n_pos = sum(1 for _img, m in va if m)
        print("[预训练] 验证集 %d 张（**样本内**：训练集 %d 张，验证集是其子集，"
              "带掩膜 %d 张）→ 与原始 train.py 同口径，只用于能力对照，"
              "不能当泛化成绩" % (len(va), len(pairs), n_pos), flush=True)
        return list(pairs), va

    if not group:
        step = len(pairs) / float(n_val)
        idx = sorted({min(len(pairs) - 1, int(i * step + step / 2.0)) for i in range(n_val)})
        idx = sorted(idx)
        keep = set(idx)
        leak = _leak_count(pairs, [i for i in range(len(pairs)) if i not in keep], idx)
        how = "等距抽样，覆盖整个列表"
        extra = "；其中 %d/%d 张的<b>原图</b>也在训练集里（近似重复泄漏 %.0f%%）" % (
            leak, len(idx), 100.0 * leak / max(1, len(idx)))
        gtxt = ""
        drop = set()
    else:
        # 按原图分组抽：整组一起进验证集；然后把训练集里**与验证集共享任一原图**的
        # 样本剔掉。只"按组抽"而不剔是没用的——源图照样横跨两边，泄漏一点没少。
        pos_idx = [i for i, p in enumerate(pairs) if p[1] is not None]
        neg_idx = [i for i, p in enumerate(pairs) if p[1] is None]
        n_pos_val = 0
        if pos_idx:
            n_pos_val = int(round(n_val * len(pos_idx) / float(len(pairs))))
            n_pos_val = max(1, min(n_pos_val, len(pos_idx)))
        rng = random.Random(int(seed) * 1000 + n_val)
        gs = list(_src_groups(pairs, pos_idx).values())
        rng.shuffle(gs)
        chosen: List[int] = []
        for g in gs:
            if len(chosen) >= n_pos_val:
                break
            chosen.extend(g)
        idx = set(chosen)
        if neg_idx:                      # 真图没有源图号，按等距抽即可
            n_neg = min(n_val - len(idx), len(neg_idx))
            if n_neg > 0:
                st = len(neg_idx) / float(n_neg)
                for k in range(n_neg):
                    idx.add(neg_idx[min(len(neg_idx) - 1, int(k * st + st / 2.0))])
        # 污染剔除：训练集里只要有一张图用到验证集的某个源图，就拿掉
        val_ids = set()
        for i in idx:
            val_ids.update(_src_ids(pairs[i][0]))
        drop = {i for i in range(len(pairs))
                if i not in idx and val_ids.intersection(_src_ids(pairs[i][0]))}
        idx = sorted(idx)
        keep = set(idx)
        leak = _leak_count(pairs, [i for i in range(len(pairs))
                                   if i not in keep and i not in drop], idx)
        st2 = len(pairs) / float(n_val)
        alt = sorted({min(len(pairs) - 1, int(i * st2 + st2 / 2.0)) for i in range(n_val)})
        leak_alt = _leak_count(pairs, [i for i in range(len(pairs)) if i not in set(alt)], alt)
        how = "按原图分组＋剔除污染，验证集的原图不出现在训练集"
        extra = ("；对照：按图等距切分泄漏 %d/%d 张（%.0f%%）→ 现在 %d 张"
                 % (leak_alt, len(alt), 100.0 * leak_alt / max(1, len(alt)), leak))
        _n_src = len({s for i in idx for s in _src_ids(pairs[i][0])})
        gtxt = ("，来自 %d 张原图" % _n_src) if _n_src else ""
        n_tr_left = len(pairs) - len(idx) - len(drop)
        print("[预训练] 源图不相交的代价：训练集剔除 %d 张（%.1f%%），剩 %d 张"
              % (len(drop), 100.0 * len(drop) / max(1, len(pairs) - len(idx)), n_tr_left),
              flush=True)
        if n_tr_left < 1500 < len(pairs):
            print("[预训练] !! 剔除后训练集不足 1500 张：CASIA2 每张原图被反复拼接"
                  "（约 6-7 张/原图），5% 的验证集很难做到源图不相交。"
                  "先试 --pretrain-val-frac 0.005（验证集缩到 0.5%，被剔样本随之骤减，"
                  "训练集可与 stride 同量）；仍不够再考虑 stride。")

    tr = [p for i, p in enumerate(pairs) if i not in keep and i not in drop]
    va = [pairs[i] for i in idx]
    n_pos = sum(1 for _img, m in va if m)
    if n_pos == 0:
        print("[预训练] !! 验证集 %d 张里一张带掩膜的都没有（全是真图）——"
              "在此集合上选模只会选出\"不预测\"的 epoch。请检查切分。" % len(va))
    else:
        print("[预训练] 验证集 %d 张%s：带掩膜 %d 张 / 真图 %d 张（%s）%s"
              % (len(va), gtxt, n_pos, len(va) - n_pos, how, extra), flush=True)
    return tr, va


def build_pretrain(cfg: dict, img: int, verbose: bool = True):
    """可信服务端独有数据：多个源拼起来 + 按配额混采。"""
    from . import config as C
    root = C.resolve(C.get(cfg, "project.data_root"))
    specs = list(C.get(cfg, "server_pretrain.sources") or [])
    if not specs:
        raise SystemExit("server_pretrain.sources 为空：可信服务端需要一份客户端拿不到的数据")

    crop = _crop(cfg, img)
    # 真图（全 0 掩膜）是否进预训练：server_pretrain.include_authentic 优先，
    # 缺省沿用 data.include_authentic。单独留一个键是为了能做消融——5 条业务线的
    # neg 目录本来就是空的，所以 data.include_authentic=false 其实只改 pretrain，
    # 但写成两处容易让人以为客户端也受影响。
    _ia = C.get(cfg, "server_pretrain.include_authentic", None)
    inc_auth = bool(C.get(cfg, "data.include_authentic", True) if _ia is None else _ia)
    if verbose:
        print("[预训练] 真图（全 0 掩膜）参与训练：%s" % ("是" if inc_auth else "**否**（消融）"))
    ds_list, sizes, weights, info, val_list, val_t_list = [], [], [], [], [], []
    for i, sp in enumerate(specs):
        kind = normalize_kind(sp.get("kind", "casia"))
        if kind not in KINDS:
            raise SystemExit("未知 kind=%r（可选 %s）" % (kind, sorted(KINDS)))
        sroot = C.resolve_any(sp["root"], base=root)
        pairs, st = scan_domain(sroot, "", kind, include_auth=inc_auth)
        if not pairs:
            why = st.get("error") or ("扫到 %d 条但都没有可用掩膜"
                                      % int(st.get("n_missing_mask", 0)))
            print("[预训练] !! 源 %s 扫不到数据（%s），跳过" % (sroot, why))
            continue
        # 每源留一小片作验证（选模型用；不能拿训练样本选，会虚高）
        # val_frac 可调：group 口径下验收集越小、涉及的源图越少、被剔的训练样本越少，
        # 于是"源图不相交"和"训练集不掉量"可以同时拿到（CASIA2 上 val_frac=0.005
        # 的训练集与 stride 的 5% 完全同量：都是 5064 张，但泄漏从 83% 降到 0）。
        _vfrac = float(C.get(cfg, "server_pretrain.val_frac", 0.05) or 0.05)
        n_val = max(4, int(_vfrac * len(pairs))) if len(pairs) > 20 else 0
        # val_split=group：按原图分组切，验证集的原图不出现在训练集（canary 口径）
        # val_split=stride：按图等距切，速度快但会有近似重复泄漏（默认，论文口径）
        _vsplit = str(C.get(cfg, "server_pretrain.val_split", "stride") or "stride").lower()
        tr_pairs, va_pairs = _pretrain_val_split(
            pairs, n_val, group=(_vsplit == "group"),
            seed=int(C.get(cfg, "recipe.seed", 40)) + i,
            insample=(_vsplit == "insample"))
        # 阶段 2：只给一部分本地数据（模拟联邦里单个客户端能看到的数据量）。
        # 必须在 val 切分**之后**做 —— 否则验证集跟着变小/变样，阶段 1 与阶段 2 的
        # 验证数字就没法比了。整组抽：同一原图的多个篡改变体不被拆开。
        _sfrac = float(C.get(cfg, "server_pretrain.subset_frac", 1.0) or 1.0)
        if 0.0 < _sfrac < 1.0 and tr_pairs:
            _before = len(tr_pairs)
            # 探针那 240 张强制留在训练集里，否则 tr_iou_fg 跨阶段不可比
            _pk = int(C.get(cfg, "server_pretrain.train_probe", 0) or 0)
            # 探针不能占子集太大比例：1/10（约 490 张）时硬塞 240 张探针 = 让模型背一半数据，
            # tr_iou_fg 会虚高、泛化会虚低。占比超 20% 就放弃强制保留，并显式说明不可比。
            _want = int(round(_before * _sfrac))
            _force = _pk if (_pk and _want >= 5 * _pk) else 0
            tr_pairs = _subset_by_group(tr_pairs, _sfrac, force_prefix=_force,
                                        seed=int(C.get(cfg, "recipe.seed", 40)) + 700 + i)
            if verbose:
                print("[预训练] 本地数据子集：目标 %.1f%% 源图组 → 训练 %d → %d 张"
                      "（%s，验证集不变，仍 %d 张）"
                      % (100.0 * _sfrac, _before, len(tr_pairs),
                         ("含探针 %d 张" % _force) if _force else
                         "**探针不强制保留：tr_iou_fg 与全量跑不可比**",
                         len(va_pairs)))
        cap = int(C.get(cfg, "server_pretrain.max_per_epoch", 0) or 0)
        epoch_len = len(tr_pairs) if not cap else min(len(tr_pairs), cap)
        flip = bool(KINDS[kind]["flip"])
        # 训练增强开关（默认 True，与原行为一致）。2026-12-03 实测：
        # 240 张 / batch 24 / lr 2e-5，同样 1000 步，aug=True 只有 0.305，
        # aug=False 到 0.839（2.75 倍差距）；3000 步 0.736 vs 0.886。
        # data_aug 的 8 种旋转/翻转等价于把样本量放大 8 倍，而收敛速度与样本量成反比。
        _aug = bool(C.get(cfg, "server_pretrain.aug", True))
        ds = DomainDataset(tr_pairs, crop, aug=_aug, flip=flip,
                           epoch_len=epoch_len, seed=int(C.get(cfg, "recipe.seed", 40)) + i,
                           tag="pretrain/%s" % kind)
        if verbose and not _aug:
            print("[预训练] 训练增强（8 种旋转/翻转）：**关**（消融）")
        ds_list.append(ds)
        sizes.append(len(tr_pairs))
        weights.append(float(sp.get("weight", 1.0)))
        if va_pairs:
            val_list.append(DomainDataset(va_pairs, crop, aug=False, flip=flip,
                                          tag="pretrain-val/%s" % kind))
            # 同一个验证集里"只留带掩膜的那部分"。为什么非要多这一份：像素 IoU 是
            # **池化**统计（TP/FP/FN 全累加），真图只会产生 FP、永远不产生 TP。
            # 一个在篡改图上真到 0.90 的模型，只要在真图上误报 10% 面积，
            # 31% 真图的混合验证集上就会报 0.51 —— 看起来像"训练失败"，其实只是尺子变了。
            # 论文和原脚本报的都是"只在篡改图上测"，所以这一份才是可比口径。
            vt = [p for p in va_pairs if p[1] is not None]
            if vt:
                val_t_list.append(DomainDataset(vt, crop, aug=False, flip=flip,
                                                tag="pretrain-valT/%s" % kind))
        info.append({"root": sroot, "kind": kind, "n": len(tr_pairs), "n_val": len(va_pairs),
                     "weight": float(sp.get("weight", 1.0)), "flip": flip,
                     "n_missing_mask": int(st.get("n_missing_mask", 0)),
                     "mask_info": inspect_masks(tr_pairs, n_sample=min(32, len(tr_pairs)))})

    if not ds_list:
        raise SystemExit("server_pretrain 没有任何可用数据源")

    ds = ConcatDataset(ds_list) if len(ds_list) > 1 else ds_list[0]
    val_ds = (ConcatDataset(val_list) if len(val_list) > 1 else val_list[0]) if val_list else None
    val_t_ds = (ConcatDataset(val_t_list) if len(val_t_list) > 1
                else val_t_list[0]) if val_t_list else None
    # ---------------------------------------------------------------- 训练量口径
    # ⚠ 2026-12-02 修正（此前这里写错了，整条推理链跟着错）：
    #   原 train.py 用的是 **`Finetune_TrainData`**，不是 `TrainData`。160000 是死字段：
    #     · `utils/load_tdata.py:378` 把 args['train_num'] 读进局部变量后再没使用；
    #     · `:479`  `self.train_num = trian_len_nist`（= alllist.txt 行数 = 数据集大小）；
    #     · `:720`  `__len__` 返回它 → DataLoader 长度 = ceil(N / batch)。
    #   `TrainData.__len__`（:266）才返回 160000，但 train.py 根本没实例化它。
    #   所以 **原脚本 1 个 epoch = 整个数据集过一遍**：
    #     NIST16 564 张 → ceil(564/24) = 24 step/epoch，6 epoch = **144 step**（每图见 6 遍）；
    #     CASIA2 5123 张 → 214 step/epoch，6 epoch = **1284 step**（每图见 6 遍）。
    #   `:521` 的 `index = randrange(0, len(one_cls_names))` 丢弃 DataLoader 给的 index，
    #   即"每个 epoch 有放回抽 N 次"，与下面的 SourceMixSampler 同构，可以一一对齐。
    #
    #   对照 canary_t200：200 epoch × 194 step = 38800 step，每张 CASIA2 图见 **188 遍**，
    #   是原 recipe 6-epoch 预算（1284 step）的 30 倍 —— 它绝不是"训练量不够"。
    #
    #   因此 **samples_per_epoch 留 0（= 数据集大小）才是原口径**；填 160000 会把
    #   1 epoch 放大成 6667 step，同一个词差 278 倍。
    _spe = int(C.get(cfg, "server_pretrain.samples_per_epoch", 0) or 0)
    n_ds = int(sum(len(d) for d in ds_list))
    length = _spe if _spe > 0 else n_ds
    _bs = max(1, int(C.get(cfg, "server_pretrain.batch_size", 8) or 8))
    _eps = int(C.get(cfg, "server_pretrain.epochs", 1) or 1)
    sampler = SourceMixSampler(sizes, weights, length=length,
                               seed=int(C.get(cfg, "recipe.seed", 40)))
    if verbose:
        # 原 recipe 的总抽样量 = num_epochs × 数据集大小（每 epoch 一遍，见上面口径说明）
        _ref_eps = int(C.get(cfg, "recipe.num_epochs", 800) or 800)
        _ref_draws = _ref_eps * n_ds
        _tot = length * _eps
        print("[预训练] 训练量：1 epoch = %d 次抽样（%d 张图，即每图过 %.1f 遍）"
              "= %d step；本次 %d epoch = %d 样本 / %d step"
              " = 原 recipe(%d epoch × %d 张) 的 %.2f%%"
              % (length, n_ds, length / max(1, n_ds), -(-length // _bs),
                 _eps, _tot, _eps * -(-length // _bs), _ref_eps, n_ds,
                 100.0 * _tot / max(1, _ref_draws)), flush=True)
        print("         （原 train.py 的 1 epoch = 整个数据集一遍 = %d step，"
              "与数据集大小绑定；160000 是 config 里没被用到的死字段）"
              % (-(-n_ds // _bs)), flush=True)
        if 100.0 * _tot / max(1, _ref_draws) < 5.0:
            print("         !! 不足原 recipe 的 5%：这个量级下 IoU 停在中低位是预期内的，"
                  "别把它当成\"主干不行\"的证据。要判断能力，先看 `IoU_fg(仅篡改) @扫阈值`"
                  "这一列——它涨不动才是模型问题，0.5 处低只说明判决点要重标。", flush=True)
        from .utils import hr, table
        hr("可信服务端预训练数据（客户端不可见）")
        for line in table(["源目录", "kind", "训练张数", "验证张数", "采样权重", "翻转",
                           "掩膜白区占比", "缺掩膜"],
                          [[os.path.relpath(x["root"], root), x["kind"], x["n"], x["n_val"],
                            x["weight"], "yes" if x["flip"] else "no",
                            "—" if (x["kind"] == "authentic"
                                    or x["kind"].endswith("_orig"))
                            else "%.4f" % x["mask_info"]["gt_frac_mean"],
                            x["n_missing_mask"]]
                           for x in info],
                          rights=[False, False, True, True, True, False, True, True]):
            print(line)
        # 掩膜全空是最坏的一种"静默失败"：训练照跑、loss 照降，但学的是
        # "处处没有篡改"。mask_info 的 gt_frac_mean 是唯一能戳破它的数。
        blind = [x for x in info if x["mask_info"]["gt_frac_mean"] <= 1e-6
                 and x["kind"] != "authentic" and not x["kind"].endswith("_orig")]
        if blind:
            print("[预训练] !! 这些源的掩膜**全部为空**（%s）：训练会收敛到\"处处无篡改\"，"
                  "下游 pred_frac 会远小于 gt_frac。先跑 `python fed_tools/check_data.py "
                  "--root <源目录> --kind <kind>` 看是命名对不上还是掩膜本身没内容。"
                  % "、".join(os.path.basename(x["root"]) for x in blind), flush=True)
        miss = [x for x in info if x["n_missing_mask"] > 0]
        if miss:
            print("[预训练] 已剔除缺掩膜样本（%s）——它们没有 gt，留着只会教模型漏检。"
                  % "、".join("%s: %d/%d" % (os.path.basename(x["root"]),
                                             x["n_missing_mask"], x["n"] + x["n_missing_mask"])
                              for x in miss), flush=True)
        if len(ds_list) > 1:
            print("[预训练] 多源混采已开启（按配额抽源，避免 batch 全是真图）")
        cap = int(C.get(cfg, "server_pretrain.max_per_epoch", 0) or 0)
        if cap and _spe <= 0:
            print("[预训练] max_per_epoch=%d：每个 epoch 抽 %d 张，共 %d 个优化步"
                  % (cap, length, length // _bs), flush=True)
    return ds, {"sources": info, "sampler": sampler, "val": val_ds,
                "val_tampered": val_t_ds,
                "sizes": sizes, "weights": weights,
                "length": int(length)}
