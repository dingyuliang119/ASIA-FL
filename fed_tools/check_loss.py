"""校验损失口径：`mask_balance` 是否与 train.py 逐位一致，以及"纯真图 batch"有没有梯度。

为什么需要这个脚本
------------------
`train.py:109-114` 的 `mask1_balance` 有一条容易写错的分支：

    mask1_balance = torch.ones_like(mask1)
    if (mask1 == 1).sum():                       # 有正像素
        ... 正负各 0.5 的权重 ...
    else:
        print('Mask1 balance is not working!')   # 没有正像素：权重保持全 1

也就是说，**纯真图 batch 不是"跳过"，而是"用全 1 权重算普通 BCE"**。
若实现成"没有正像素就返回 0 损失"，这些 step 的梯度恒为 0，`optimizer.step()`
空转；而取证数据里真图占绝大多数，训练就等于没做。

两类检查
--------
1. `--cases`（默认）：把 train.py 那段代码**字面抄一遍**，与 `fed.losses.mask_balance`
   在 4 种掩膜分布上逐元素比对权重、loss 与梯度。这是纯数值检查，不碰数据。
2. `--real-steps N`：拿真图源（掩膜全 0）真跑 N 步，对比
   「正确实现」与「旧错误实现（pos==0 → 0 损失）」的权重量变化。
   正确实现应有明显更新，错误实现的 ||ΔW|| 应为 0。

   python fed_tools/check_loss.py --real-steps 1
   python fed_tools/check_loss.py --real-steps 8 --real-src /path/to/Au
   python fed_tools/check_loss.py --list-src          # 只列自动探测到的候选

真图源默认**自动探测**（`Au` / `authentic` / `pristine` / `real` 之类的目录，
且目录里不该有配对掩膜）。探测不到时会退化成"占位模式"：拿任一图片目录的图、
把标签强制全 0 —— 这一步验证的是"纯真图 batch 有没有梯度"，只依赖
"真实尺寸 RGB 图 + 全 0 掩膜"这个组合，与标签真伪无关，所以占位也成立。
不想退化就加 `--no-placeholder`，它会直接报错并让你指定 `--real-src`。

退出码：0 = 全部通过；1 = 有权重/loss 不一致（说明实现偏离了原代码）。
"""

from __future__ import annotations

import argparse
import copy
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from fed import config as C                                    # noqa: E402
from fed import data as Da                                     # noqa: E402
from fed import engine as E                                    # noqa: E402
from fed import origapi                                        # noqa: E402
from fed import losses as L                                    # noqa: E402


# --------------------------------------------------------------------- 原代码
def orig_mask_balance(mask1: torch.Tensor) -> torch.Tensor:
    """train.py:109-114 的字面复刻（只把 print 去掉，逻辑一字不改）。"""
    mask1_balance = torch.ones_like(mask1)
    if (mask1 == 1).sum():
        mask1_balance[mask1 == 1] = 0.5 / ((mask1 == 1).sum().to(torch.float) / mask1.numel())
        mask1_balance[mask1 == 0] = 0.5 / ((mask1 == 0).sum().to(torch.float) / mask1.numel())
    else:
        print("Mask1 balance is not working!")     # 原代码就是打一行，然后照算
    return mask1_balance


def old_wrong_balance_bce(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """旧实现（错误）：无正像素 → 返回 0 损失。用于对照，别在生产里用。"""
    if float((gt == 1).sum()) <= 0:
        return torch.zeros((), device=pred.device, dtype=pred.dtype, requires_grad=True)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(pred, gt, reduction="none")
    return torch.mean(bce * orig_mask_balance(gt))


# --------------------------------------------------------------------- 检查一
def check_cases(quiet: bool = False) -> bool:
    cases = {
        "混合(2张有篡改/2张纯真图)": None,
        "全 batch 仅 1 个正像素": None,
        "纯真图 batch（gt 全 0）": None,
        "几乎全前景": None,
    }
    g = torch.zeros(4, 24, 24); g[0, 3:9, 4:10] = 1; g[2, 0:2, 0:2] = 1
    cases["混合(2张有篡改/2张纯真图)"] = g
    g = torch.zeros(8, 32, 32); g[5, 7, 7] = 1
    cases["全 batch 仅 1 个正像素"] = g
    cases["纯真图 batch（gt 全 0）"] = torch.zeros(8, 32, 32)
    g = torch.ones(2, 16, 16); g[0, 0, 0] = 0
    cases["几乎全前景"] = g

    print("%-26s %-14s %-11s %-11s %s"
          % ("case", "权重逐元素相同", "原 loss", "本框架 loss", "梯度非零"))
    ok = True
    for name, gt in cases.items():
        torch.manual_seed(0)
        pred = torch.randn(gt.shape, requires_grad=True)
        b_ref, b_new = orig_mask_balance(gt), L.mask_balance(gt)
        same = bool(torch.equal(b_ref, b_new))
        bce = torch.nn.functional.binary_cross_entropy_with_logits(pred, gt, reduction="none")
        l_ref = float(torch.mean(bce * b_ref))
        l_new_t = L.balanced_bce(pred, gt)
        l_new_t.backward()
        l_new = float(l_new_t)
        gsum = float(pred.grad.abs().sum())
        print("%-26s %-16s %-13.6f %-13.6f %.2e"
              % (name, "是" if same else "!! 否", l_ref, l_new, gsum))
        ok = ok and same and abs(l_ref - l_new) < 1e-6 and gsum > 0
    return ok


# --------------------------------------------------------------------- 找真图源
_IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
# 真图目录常见的命名（大小写不敏感、子串匹配）
_AUTH_HINTS = ("authentic", "pristine", "original", "real", "au", "orig")
# 目录名就是这些的，基本可以确定是真图全集（优先于 "1aut4s" 这种子类目名）
_AUTH_EXACT = {"au", "authentic", "pristine", "original", "real", "orig",
               "4cam_auth", "auth"}
_SKIP_NAMES = {"fake", "mask", "gt", "forgery", "__pycache__", ".git", "runs_fed",
               "save_path", "checkpoint", "val_result", "viz_eval", "temp"}


def _n_images(d: str) -> int:
    try:
        names = os.listdir(d)
    except OSError:
        return 0
    return sum(1 for n in names
               if n.lower().endswith(_IMG_EXT) and os.path.isfile(os.path.join(d, n)))


def _paired_mask_frac(d: str, sample: int = 40) -> float:
    """抽样估计"这个目录里的图能配上掩膜"的比例。

    能配上 → 是篡改图目录；配不上 → 才可能是真图源。抽样是为了避开几万张的目录。
    `Da.probe_mask` 与训练时用的是同一套候选名（`_gt` / `_mask` / `forged` / 同名
    不同后缀），所以这里的判断和真正训练时的配对结果不会打架。
    """
    try:
        imgs = [n for n in os.listdir(d) if n.lower().endswith(_IMG_EXT)]
    except OSError:
        return 0.0
    if not imgs:
        return 0.0
    step = max(1, len(imgs) // sample)
    imgs = imgs[::step][:sample]
    hit = 0
    for n in imgs:
        if Da.probe_mask(os.path.join(d, n)):
            hit += 1
    return hit / float(len(imgs))


def _search_bases(cfg) -> list:
    """可能放着数据集的所有父目录（去重、只留存在的、排除盘根/系统根）。

    只往上取两层：数据集目录一般是 `<父> / <数据集> / <子集>` 这种结构，
    再往上就是盘根，扫它既慢又会把回收站之类的东西捞进来。
    """
    out = []
    cand = [C.resolve(C.get(cfg, "project.data_root", "") or ""), _ROOT]
    for b in cand:
        if not b:
            continue
        out.append(b)
        p = os.path.dirname(os.path.abspath(b))
        out.append(p)
        out.append(os.path.dirname(p))
    uniq, seen = [], set()
    for b in out:
        if not b or not os.path.isdir(b):
            continue
        a = os.path.abspath(b)
        # 盘根（G:\ 或 /）与 G:\project 这类只有一层的不扫
        if os.path.dirname(a) == a or a.count(os.sep) <= 1:
            continue
        k = os.path.normcase(a)
        if k not in seen:
            seen.add(k)
            uniq.append(a)
    return uniq


def probe_authentic(cfg, min_imgs: int = 8, max_depth: int = 3) -> list:
    """返回 [(目录, 图片数, 可信度)] 按可信度排序的候选真图源。

    先按目录名找（快、准），一个都没命中再按"图多且基本配不上掩膜"兜底扫，
    兜底只下探两层，避免在大数据集上 walk 很久。
    """
    bases = _search_bases(cfg)
    named, generic = [], []
    visited = set()
    for base in bases:
        for cur, dirs, _files in os.walk(base):
            key = os.path.normcase(os.path.abspath(cur))
            if key in visited:                  # 多个 base 会互相嵌套，别重复算
                dirs[:] = []
                continue
            visited.add(key)
            rel = os.path.relpath(cur, base)
            depth = 0 if rel == "." else rel.count(os.sep) + 1
            nm = os.path.basename(cur).lower()
            if depth >= max_depth or nm in _SKIP_NAMES:
                dirs[:] = []                     # 不再往下钻
            n = _n_images(cur)
            if n < min_imgs:
                continue
            if any(h in nm for h in _AUTH_HINTS):
                if _paired_mask_frac(cur) < 0.5:     # 有掩膜的是篡改图，排除
                    named.append((cur, n, 0 if nm in _AUTH_EXACT else 1))
            elif depth <= 2 and nm not in ("mask", "fake", "gt") \
                    and _paired_mask_frac(cur) < 0.2:
                generic.append((cur, n, 2))
    # 先"名字就是真图全集"，再按图片数从多到少（真图源通常上万张）
    named.sort(key=lambda x: (x[2], -x[1]))
    generic.sort(key=lambda x: (-x[1], len(x[0])))
    tags = {0: "名字确定", 1: "名字疑似", 2: "兜底"}
    return [(p, n, tags[t]) for p, n, t in named + generic]


def _placeholder_images(cfg) -> str:
    """占位图源：data_root 下第一个有图的目录（本身不要求是纯真图）。"""
    for base in _search_bases(cfg):
        for cur, dirs, _files in os.walk(base):
            rel = os.path.relpath(cur, base)
            if rel.count(os.sep) >= 2:
                dirs[:] = []
                continue
            if _n_images(cur) >= 8:
                return cur
    return ""


# --------------------------------------------------------------------- 检查二
def check_real_steps(cfg, args, steps: int) -> bool:
    """真图源（掩膜全 0）上跑 steps 次更新，对比两种实现的 ||ΔW||。"""
    from fed.server import Server

    src, how = args.real_src, "指定"
    if src:
        # 显式路径先按当前工作目录解释（符合直觉），再按 data_root 解释（兼容旧用法）
        for p in (C.resolve(src, base=os.getcwd()),
                  C.resolve(src, base=C.resolve(C.get(cfg, "project.data_root", "") or ""))):
            if os.path.isdir(p):
                src = p
                break
        else:
            print("\n!! --real-src 指定的目录不存在：%s" % args.real_src)
            print("   用 `--list-src` 看看自动探测到的候选。")
            return False
    else:
        cands = probe_authentic(cfg)
        if cands:
            src, how = cands[0][0], "自动探测"
        elif args.placeholder:
            src, how = _placeholder_images(cfg), "占位（标签强制全 0）"
        if not src:
            print("\n!! 没找到任何真图源，也没找到能当占位的图片目录。")
            print("   请显式指定：--real-src <Au 目录>")
            return False

    C.set_(cfg, "server_pretrain.sources",
           [{"root": src, "kind": "authentic", "weight": 1.0}])
    # 跑满 steps 个优化步（epoch_len 就是采样数，batch=4）
    C.set_(cfg, "server_pretrain.max_per_epoch", max(16, int(steps) * 4))
    C.set_(cfg, "server_pretrain.epochs", 1)
    img = int(C.get(cfg, "model.img_size", 64))
    try:
        ds, info = Da.build_pretrain(cfg, img, verbose=False)
    except SystemExit as e:
        print("\n!! %s" % e)
        print("   用 `--real-src <Au 目录>` 指定真图源，或 `--list-src` 看候选。")
        return False

    print("\n真图源（%s）：%s" % (how, src))
    print("  %d 对 ｜ 掩膜白区占比 %.4f"
          % (info["sources"][0]["n"], info["sources"][0]["mask_info"]["gt_frac_mean"]))
    if how.startswith("占位"):
        print("  注意：占位模式下喂进去的是篡改图，但标签已被强制成全 0——"
              "这一步只验证\"纯真图 batch 有没有梯度\"，与标签真伪无关。")

    s = Server(cfg, device="cpu", args=origapi.build_args(crop_size=[img, img],
                                                          train_bs=4, num_epochs=40))
    state0 = copy.deepcopy(s.state)

    def weights() -> dict:
        """只取真参数，并排除 bayar_conv.kernel。

        `BayarConv2d.forward` 里有一句 `self.kernel.data = ... / sum(...)`，
        即**每次前向都会自行归一化改写权重**（作者的 Bayer 约束），与梯度无关。
        不排除它，零损失也会显示"权重变了"，把结论搅浑。
        """
        return {k: v.detach().clone() for k, v in s.model.named_parameters()
                if "bayar" not in k}

    # 先做一次前向把惰性归一化跑掉，再取基准
    s.model.eval()
    with torch.no_grad():
        s.model(torch.zeros(1, 3, img, img))
    base = weights()

    def run(fn_name: str, use_old: bool) -> float:
        s.load_state(copy.deepcopy(state0))
        orig_fn = L.balanced_bce
        if use_old:
            L.balanced_bce = old_wrong_balance_bce
            import fed.engine as _E
            _E.total_loss = lambda pred, gt, scope="batch", lambda_dice=0.0, warn=False: \
                old_wrong_balance_bce(pred, gt)
        try:
            E.local_train(s.model, ds, epochs=1, lr_strategy=[2e-4], decay_step=1,
                          batch_size=4, device="cpu", verbose=False, tag=fn_name)
        finally:
            L.balanced_bce = orig_fn
            import fed.engine as _E
            _E.total_loss = L.total_loss
        cur = weights()
        d = 0.0
        for k, v in cur.items():
            if k in base and v.dtype.is_floating_point:
                d += float((v.float() - base[k].float()).pow(2).sum())
        return d ** 0.5

    d_new = run("fixed", use_old=False)
    d_old = run("broken", use_old=True)
    print("  正确实现（权重全 1 → 普通 BCE）：||ΔW|| = %.6f" % d_new)
    print("  旧实现（无正像素 → 0 损失）  ：||ΔW|| = %.6f" % d_old)
    ok = d_new > 1e-8 and d_old < 1e-12
    print("  结论：%s" % ("正确实现确实在更新，旧实现完全没动（梯度为 0）。" if ok
                        else "!! 与预期不符，请检查损失实现。"))
    return ok


# --------------------------------------------------------------------- 入口
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="校验 mask_balance 损失口径")
    ap.add_argument("--config", default="fed_config.yaml")
    ap.add_argument("--real-steps", type=int, default=0,
                    help="真图源上真跑几步做对比（0=只做数值检查）")
    ap.add_argument("--real-src", default=None,
                    help="真图源（掩膜全 0）；不给则自动探测")
    ap.add_argument("--list-src", action="store_true",
                    help="只打印自动探测到的候选真图源，不训练")
    ap.add_argument("--no-placeholder", dest="placeholder", action="store_false",
                    help="探测不到真图源时报错，不退化成占位模式")
    ap.add_argument("--img-size", type=int, default=64)
    args = ap.parse_args(argv)

    origapi.pick_device("cpu")
    print("=" * 78)
    print("① 与 train.py:109-114 逐位比对（不碰数据）")
    print("=" * 78)
    ok1 = check_cases()

    if args.list_src:
        cfg = C.load_config(C.resolve(args.config))
        cands = probe_authentic(cfg)
        print("\n" + "=" * 78)
        print("自动探测到的候选真图源（按可信度排序）")
        print("=" * 78)
        if not cands:
            print("（无）请用 --real-src 显式指定")
        for i, (p, n, tag) in enumerate(cands[:12]):
            print("%2d. [%s] %-58s %6d 张" % (i + 1, tag, p, n))
        print("\n默认取第 1 个；要换就 --real-src <目录>。"
              "\"兜底\"只说明该目录没有配对掩膜，不保证全是真图，慎用。")
        return 0

    ok2 = True
    if args.real_steps:
        print("\n" + "=" * 78)
        print("② 纯真图数据上是否真的在训练")
        print("=" * 78)
        cfg = C.load_config(C.resolve(args.config))
        C.set_(cfg, "model.img_size", int(args.img_size))
        ok2 = check_real_steps(cfg, args, args.real_steps)

    print("\n结果：%s" % ("全部通过" if (ok1 and ok2) else "!! 有不一致项"))
    return 0 if (ok1 and ok2) else 1


if __name__ == "__main__":
    raise SystemExit(main())
