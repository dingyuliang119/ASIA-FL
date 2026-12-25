"""只读桥接层：把 Convnext_our 原有资产（网络/参数/数据加载/评估）借过来用。

三条纪律
--------
1. **不改文件**：本模块只 `import` 原仓库模块，所有"改动"都发生在内存里
   （`use_device` 把写死的 `cuda:0` 换成当前设备；`eval_root` 把写死的
   `./data_dir` 换成可配置根）。`fingerprint()` 记录文件 sha1，跑完可自证没动过。
2. **不重写口径**：评估指标、平衡 BCE、8 旋转增强、多尺度掩膜全部走原函数；
   确实不得不复刻的地方（见下）都标注了对应行号。
3. **CPU 也能跑**：原代码 `device = torch.device('cuda:0')` 是模块常量，
   在有 GPU 的机器上保持原样；没有 GPU 时重定向到 cpu，便于先验链路。

为什么 `BaseData.__init__` 要复刻 8 行
--------------------------------------
`utils/load_edata.py:BaseData.__init__` 里 `self.mani_data_dir = './data_dir'`
是写死的字面量，而 `ValColumbia.__init__` 在 `super().__init__()` 之后**立刻**
就用它去 `open(fake.txt)`，没有留任何注入点。要在不改源文件的前提下换根，
只能替换这一个 `__init__`。下面 `_BASE_INIT_LINES` 与原实现逐行一致，
唯一差别是根目录来自参数——这一点在 `selftest` 里有断言比对。
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn as nn

# 原仓库里"不该被改动"的文件清单（指纹写进 summary.json）
WATCHED = (
    "train.py",
    "test_Convnext_HR.py",
    "IMD_dataloader.py",
    "network/ours_ding.py",
    "network/convnext_ding.py",
    "network/decoder.py",
    "network/hamburger.py",
    "network/bricks.py",
    "utils/config.py",
    "utils/utils.py",
    "utils/load_tdata.py",
    "utils/load_edata.py",
    "utils/load_vdata.py",
    "utils/data_aug.py",
)

# 原仓库 `eval_dataset_loader_init` 的 val_tag ↔ 数据集名
DOMAIN_TAG = {"columbia": 0, "coverage": 1, "casia": 2, "nist16": 3, "dso": 4}
TAG_DOMAIN = {v: k for k, v in DOMAIN_TAG.items()}

_M: Dict[str, object] = {}


# --------------------------------------------------------------------- 导入
def orig() -> Dict[str, object]:
    """惰性 import 原仓库模块。重复调用无副作用。"""
    if _M:
        return _M
    import train as _train                      # noqa: F401  (带 __main__ 保护，安全)
    import IMD_dataloader as _imd               # noqa: F401
    import utils.config as _cfg                 # noqa: F401
    import utils.load_edata as _led             # noqa: F401
    import utils.load_tdata as _ltd             # noqa: F401
    import utils.utils as _u                    # noqa: F401
    from network.ours_ding import NestedUNet as _Net

    _M.update(train=_train, imd=_imd, config=_cfg, load_edata=_led,
              load_tdata=_ltd, u=_u, NestedUNet=_Net,
              data_aug=_ltd.data_aug, generate_4masks=_ltd.generate_4masks,
              adjust_learning_rate=_u.adjust_learning_rate)
    _install_hamburger_device_fix()
    return _M


# ------------------------------------------------- hamburger 的写死设备（内存修复）
_HD: Dict[str, object] = {}


def _install_hamburger_device_fix() -> bool:
    """修 `network/hamburger.py:155` 的写死设备（只改内存，不动文件）。

    原句是

        bases = torch.rand((B*S, D, R)).to('cuda' if torch.cuda.is_available() else 'cpu')

    它不看模型/输入在哪个设备，只看"这台机器有没有 GPU"。于是**在有 GPU 的机器上
    跑 CPU 前向必然报错**：

        RuntimeError: Expected all tensors to be on the same device,
        but found at least two devices, cpu and cuda:0!
        ... in method wrapper_CUDA_bmm

    （`x.transpose(1,2)` 在 cpu、`bases` 在 cuda:0。GPU 机上跑 `--real-steps`、
    `--device cpu`、或任何 CPU 校验都会踩到；纯 CPU 机器上不会，所以本地测不出来。）

    修法：给基类的 `forward` 加一句"记住输入设备"，把 `_build_bases` 里的设备
    表达式换成记下来的那个，其余**逐字不动**。NMF2D 没有覆写 `forward`，
    所以补基类即可；万一以后有子类覆写，下面的扫描会把它一并处理。
    """
    if _HD.get("done"):
        return bool(_HD.get("ok"))
    _HD["done"] = True
    _HD["ok"] = False
    try:
        from network import hamburger as _hb
    except Exception:                                  # 原仓库不在/结构变了：不影响主流程
        return False

    base = getattr(_hb, "_MatrixDecomposition2DBase", None)
    # 注意：基类里那个声明性方法是拼错的 `_bild_bases`（原作者的笔误），
    # 所以这里**不能**用 hasattr(base, "_build_bases") 做前置判断。
    if base is None:
        return False

    def _forward(self, x, return_bases=False):
        self._fed_dev = x.device                       # ← 唯一新增
        return _HD["orig_forward"](self, x, return_bases)

    if not _HD.get("orig_forward"):
        _HD["orig_forward"] = base.forward
        base.forward = _forward

    classes = [o for o in vars(_hb).values()
               if isinstance(o, type) and issubclass(o, base) and o is not base
               and "_build_bases" in o.__dict__]
    if not classes:                                    # 结构变了：退而补基类
        classes = [base]
    n = 0
    for cls in classes:
        orig_build = cls.__dict__.get("_build_bases")
        if orig_build is None or getattr(orig_build, "_fed_patched", False):
            continue

        def _build_bases(self, B, S, D, R, _orig=orig_build):
            dev = getattr(self, "_fed_dev", None)
            if dev is None:                            # 没走 forward：保持原作者行为
                return _orig(self, B, S, D, R)
            bases = torch.rand((B * S, D, R)).to(dev)  # 原句，只换设备来源
            return torch.nn.functional.normalize(bases, dim=1)

        _build_bases._fed_patched = True
        cls._build_bases = _build_bases
        n += 1
    _HD["ok"] = n > 0
    _HD["n_build_bases"] = n
    return bool(_HD["ok"])


def pick_device(prefer: str = "auto") -> torch.device:
    if prefer and str(prefer).lower() != "auto":
        return torch.device(prefer)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def use_device(dev) -> torch.device:
    """把原仓库模块里写死的 device 常量重定向到当前设备（只改内存）。"""
    m = orig()
    d = dev if isinstance(dev, torch.device) else torch.device(dev)
    m["train"].device = d
    return d


# ----------------------------------------------------------- 去掉 NMF Hamburger
def remove_ham(model: nn.Module) -> int:
    """把每个 `HamBurger.ham`（NMF2D）换成 `nn.Identity()`，返回替换个数。

    为什么可以这样"拆"而不用改任何源文件
    ------------------------------------
    `network/hamburger.py:NMF2D` 的可学习参数是 **0 个**，也没有注册 buffer
    （`rand_init=True` 时走随机重建分支，`self.bases` 那个 buffer 根本不注册）。
    所以 `HamBurger.state_dict()` 只有 5 个键：

        lower_bread.0.weight / cheese.conv.weight / cheese.bn.{weight,bias} / upper_bread.weight

    把 `ham` 换成恒等映射后，**这些键一个不多一个不少** → 旧 ckpt（含官方
    `Convnext.pth`）依然能 `load_state_dict(strict=True)`，参数量 70.96 M 不变。

    被去掉的是一段"每次前向重抽随机基"的运算，不是一个训练出来的模块。
    留下的结构：lower_bread(1x1+ReLU) → cheese(3x3 ConvBNReLU) → upper_bread(1x1)
    → +shortcut → ReLU，即一个标准的残差瓶颈块。

    顺带消掉两个副作用：
    * `hamburger.py:155` 那句 `.to('cuda' if ... )` 的写死设备（原补丁只救内存态）；
    * 前向不确定性（同一权重同批图 eval 两次结果不同，±1e-3 量级）。
    """
    try:
        from network.hamburger import HamBurger
    except Exception:                                  # 原仓库结构变了：不硬失败
        return 0
    n = 0
    for _, mod in model.named_modules():
        if isinstance(mod, HamBurger):
            mod.ham = nn.Identity()
            n += 1
    return n


def build_model(use_ham: Optional[bool] = None,
                head: Optional[str] = None,
                edge: Optional[bool] = None,
                edge_g0: Optional[float] = None,
                head_mid: Optional[int] = None) -> nn.Module:
    """原网络，原初始化（联邦只动"怎么训"）。

    `use_ham=None`（默认）→ 按当前配置的 `model.use_ham` 决定；显式传 True/False
    可覆盖。关掉的理由与代价见 `remove_ham()` 和 `fed/config.py:model.use_ham`。

    注意：**「能加载」不等于「能直接比」。** 权重键完全兼容，但 forward 里少了一次
    全局低秩重构，同一个 ckpt 在两种结构下的输出不一样 —— 历史上带 ham 训出来的
    权重（v6/v7）必须用 use_ham=True 复算，跨结构对比要重训。
    """
    from . import config as C                          # 惰性导入，避免循环
    want = C.use_ham() if use_ham is None else bool(use_ham)
    # 输出网格比例：修复前写死 48×48（256 输入 ≈ 1/5.33）。默认 0.25 → 256 出 64、512 出 128；
    # `model.grid_ratio: 0.1875` 可逐位复现 v6/v7/R0 那批历史 run。理由同 use_ham。
    gr = C.grid_ratio()
    hc = C.head_cfg()
    if head is not None:                               # 自检/工具显式指定，覆盖配置
        hc["kind"] = str(head).lower()
    if edge is not None:
        hc["edge"] = bool(edge)
    if edge_g0 is not None:
        hc["edge_g0"] = float(edge_g0)
    if head_mid is not None:
        hc["head_mid"] = int(head_mid)
    m = orig()["NestedUNet"](grid_ratio=gr, head=hc["kind"],
                             dec_dim=hc["dec_dim"], refine=hc["refine"],
                             edge=bool(hc.get("edge", False)),
                             edge_g0=float(hc.get("edge_g0", 0.5)),
                             head_mid=int(hc.get("head_mid", 0) or 0))
    if hc["kind"] == "unet":
        n_head = sum(p.numel() for p in m.head_unet.parameters())
        _e = ""
        if bool(hc.get("edge", False)):
            _n_gate = sum(p.numel() for p in m.head_unet.edge_gate.parameters())
            _g0 = float(getattr(m.head_unet, "edge_g0_init", 0.5))
            _e = "，/4 门控分支开（%d 参数 = %.2fK，起始 g0=%.3f → p'=%.2fp+%.2ff1）" % (
                _n_gate, _n_gate / 1e3, _g0, _g0, 1.0 - _g0)
            if abs(_g0 - 0.5) < 1e-9:
                print("[model] 提示：edge_g0=0.5 表示起点就是 p 与 f1 等权混合，"
                      "首步即偏离 head_edge=off 的 baseline（p'=p）。"
                      "要做严格单变量 A/B，把 model.head_edge_g0 设成 0.95"
                      "（或用 --head-edge-g0 0.95），起点才与 baseline 数值重合。", flush=True)
        # 输出层单独报一次：head_mid=0 时它只有 cin+1 个参数，这件事必须显式说出来，
        # 否则"头部 0.70M"会被读成"决策面有 0.70M"，而真正做判决的只有 65 个。
        _n_out = sum(p_.numel() for p_ in m.head_unet.head.parameters())
        _n_dec = n_head
        print("[model] head=unet（dec_dim=%d, refine=%s%s）→ logit 1/%d，头部 %.2fM 参数；"
              "grid_ratio/use_ham 对它无效"
              % (hc["dec_dim"], hc["refine"], _e,
                 {"off": 4, "x2": 2, "x4": 1}[hc["refine"]], _n_dec / 1e6), flush=True)
        print("[model] 输出层：head_mid=%d → %s，%d 个参数（占解码头 %.4f%%）"
              % (int(hc.get("head_mid", 0) or 0),
                 "单层 1×1" if int(hc.get("head_mid", 0) or 0) <= 0
                 else "两层 3×3（cin→%d→1）+ GELU" % int(hc["head_mid"]),
                 _n_out, 100.0 * _n_out / max(1, _n_dec)), flush=True)
    else:
        print("[model] 输出网格 grid_ratio=%.4f（256→%d, 512→%d）"
              % (gr, round(256 * gr), round(512 * gr)), flush=True)
    if hc["kind"] == "unet":
        if not want:
            print("[model] 提示：use_ham=false 对 head=unet 无意义（新头里没有 HamBurger），已忽略",
                  flush=True)
    elif not want:
        n = remove_ham(m)
        if n == 0:
            print("[model] 警告：model.use_ham=false 但没找到任何 HamBurger，"
                  "网络结构可能已变，请核对 network/ours_ding.py", flush=True)
    m._fed_use_ham = bool(want)                        # 供 recipe / 自检读取
    m._fed_head = hc["kind"]
    return m


# --------------------------------------------------------------------- 参数
def build_args(**over):
    """取一份原 `get_pscc_args()` 的拷贝，按需覆盖。

    **不再改 `lr_decay_step`。** 原 `utils/config.py` 里它是
    `num_epochs(800) // learning_step(5) = 160`，import 时就算死了，跟"这次实际跑多少
    epoch"无关。曾经这里写过 `a.lr_decay_step = num_epochs // learning_step`，于是调用方
    传个 num_epochs=40 进来，学习率就变成每 8 个 epoch 降一档 —— 那不是原脚本的行为，
    等于把 recipe 悄悄换掉（后果见 `engine.resolve_decay_step` 的说明）。
    要改阶梯请走 `engine.resolve_decay_step`。
    """
    m = orig()
    a = m["config"].get_pscc_args()
    for k, v in (over or {}).items():
        if not hasattr(a, k):
            raise KeyError("原参数里没有 %r，别乱加（会改口径）" % (k,))
        setattr(a, k, v)
    if a.learning_rate is None:
        a.learning_rate = a.lr_strategy[0]
    return a


# --------------------------------------------------------------------- 权重
def strip_prefix(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """兼容 'module.' 前缀（原脚本用 DataParallel 存/读）。"""
    out = {}
    for k, v in state.items():
        out[k[len("module."):] if k.startswith("module.") else k] = v
    return out


def load_checkpoint(model: nn.Module, path: str, map_location=None) -> Dict[str, torch.Tensor]:
    obj = torch.load(path, map_location=map_location or "cpu")
    if isinstance(obj, dict) and "model" in obj and not any(
            k.startswith("module.") or k.startswith(("i_net", "decoder")) for k in obj):
        obj = obj["model"]
    state = strip_prefix(obj)
    model.load_state_dict(state)
    return {k: v.detach().clone() for k, v in state.items()}


def save_checkpoint(state: Dict[str, torch.Tensor], path: str,
                    dp_path: Optional[str] = None) -> str:
    """按原 `torch.save(FENet.state_dict(), '{dir}/{name}.pth')` 的格式落盘。

    `dp_path` 非空时额外存一份带 `module.` 前缀的版本 —— 原 `test_Convnext_HR.py`
    的 `load_network_weight` 是往 DataParallel 里 load，需要这个前缀。
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    state = strip_prefix(state)
    torch.save(state, path)
    if dp_path:
        os.makedirs(os.path.dirname(os.path.abspath(dp_path)) or ".", exist_ok=True)
        torch.save({"module." + k: v for k, v in state.items()}, dp_path)
    return path


# --------------------------------------------------------------------- 数据根
_BASE_INIT_LINES = ("crop_size", "mani_data_dir", "image_names", "image_class", "mask_names")


def _make_base_init(root: str):
    """复刻 utils/load_edata.py:BaseData.__init__（仅 mani_data_dir 可配）。"""

    def __init__(self, args):
        self.crop_size = args['crop_size']
        self.mani_data_dir = root                      # ← 原为 './data_dir'
        self.image_names = []
        self.image_class = []
        self.mask_names = []

    return __init__


@contextlib.contextmanager
def eval_root(root: str):
    """在这段代码里，原仓库的 Val* 数据集从 `root` 读数据。

    `root` 下要符合原约定：`<domain>/fake.txt` 或 `<domain>/alllist.txt`，
    以及 `<domain>/fake/`、`<domain>/mask/`。
    """
    m = orig()
    LE = m["load_edata"]
    old = LE.BaseData.__init__
    LE.BaseData.__init__ = _make_base_init(os.path.abspath(root))
    try:
        yield
    finally:
        LE.BaseData.__init__ = old


def official_loader(args, val_tag: int, root: Optional[str] = None, batch_size: int = 1):
    """原 `IMD_dataloader.eval_dataset_loader_init`（4 元组/5 元组都兼容）。"""
    m = orig()
    if root:
        with eval_root(root):
            return m["imd"].eval_dataset_loader_init(args, val_tag, batch_size=batch_size)
    return m["imd"].eval_dataset_loader_init(args, val_tag, batch_size=batch_size)


def domain_tag(name: str) -> int:
    key = str(name).strip().lower()
    if key not in DOMAIN_TAG:
        raise KeyError("未知数据集 %r，可选 %s" % (name, sorted(DOMAIN_TAG)))
    return DOMAIN_TAG[key]


def official_validation(model: nn.Module, args, device=None, max_images: int = 0,
                        root: Optional[str] = None) -> float:
    """直接调用原 `train.validation`：只在 val_tag=3(NIST16) 上算像素准确率。

    这是原训练循环里 `current_score` 的来源，用于"与本机单机训练同口径"对照。
    注意它会读 `args.save_tag`；这里强制关掉落盘，避免往 ./val_result 写图。
    `max_images>0` 时只喂前 N 张（公式不变，只截断迭代器），方便 CPU 上快速校验。
    `root` 非空时把 `./data_dir` 重定向到你的数据根（见 `eval_root`）。
    """
    m = orig()
    use_device(device or next(model.parameters()).device)
    old_save = args.save_tag
    args.save_tag = False
    old_loader = m["train"].eval_dataset_loader_init
    if max_images:
        import itertools

        def _capped(a, tag, batch_size=1):
            loader, label = old_loader(a, tag, batch_size=batch_size)
            return itertools.islice(loader, int(max_images)), label

        m["train"].eval_dataset_loader_init = _capped
    cm = eval_root(root) if root else contextlib.nullcontext()
    try:
        with cm:
            return float(m["train"].validation(model, args))
    finally:
        args.save_tag = old_save
        m["train"].eval_dataset_loader_init = old_loader


# --------------------------------------------------------------------- 指纹
def _sha1(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fingerprint() -> Dict[str, Dict[str, object]]:
    """原仓库关键文件的 size/mtime/sha1。跑完对比一次就知道有没有被动过。"""
    out = {}
    for rel in WATCHED:
        p = os.path.join(ROOT, rel)
        if not os.path.isfile(p):
            out[rel] = {"exists": False}
            continue
        st = os.stat(p)
        out[rel] = {"exists": True, "size": int(st.st_size),
                    "mtime": time_str(st.st_mtime), "sha1": _sha1(p)}
    return out


def time_str(ts: float) -> str:
    import time
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


def watch_ok(before: Dict[str, Dict[str, object]]) -> Tuple[bool, List[str]]:
    """对比跑前/跑后的指纹，返回 (是否全部一致, 变化的文件列表)。"""
    after = fingerprint()
    changed = []
    for rel, b in (before or {}).items():
        a = after.get(rel, {})
        if not b.get("exists") or not a.get("exists"):
            continue
        if b.get("sha1") != a.get("sha1"):
            changed.append(rel)
    return (not changed), changed
