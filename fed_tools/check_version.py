"""版本体检：确认这份 `fed/` 到底带不带最近几项修复。

为什么需要
----------
跨机器同步代码最容易出的不是"报错"，而是**少了一个字段/一个分支却照跑**：

- `summary.json` 依旧生成，但 `eval` 里没有 `bce_bal`，准入还在用纯 `bce`；
- 空掩膜 batch 仍然返回 0 损失（梯度为 0，`optimizer.step()` 空转）；
- `metric` 记录成 `bce`，于是 `pred_frac=0` 的退化模型反而"每轮都在变好"。

这些都不会抛异常，只会让结论悄悄错掉。所以这里不比对 sha1
（换行符 CRLF/LF、路径差异都会让 sha1 失真），只做**能力探测**：
直接调用/反射那几个关键实现，看它们"会不会那样做"。

用法
----
    python fed_tools/check_version.py
    python fed_tools/check_version.py --config /path/to/fed_config.yaml

退出码：0 = 全部具备；1 = 有缺失项（会列出缺哪几项、意味着什么）。
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from fed import config as C                                    # noqa: E402
from fed import losses as L                                    # noqa: E402
from fed import metrics as M                                   # noqa: E402
from fed import origapi                                        # noqa: E402

ROWS = []


def add(name: str, ok: bool, detail: str, impact: str, soft: bool = False):
    """`soft=True` = 待填（工作流后面会填上），不是缺能力。

    两者必须分开：`τ`/标定这类占位项在 pretrain 阶段必然是空值，如果也判成"缺"，
    这个体检就永远红着、退出码永远 1 —— 红久了就没人看，真缺的那一项反而被淹掉。
    """
    ROWS.append((name, ok, detail, impact, soft))


def _src(fn) -> str:
    try:
        return inspect.getsource(fn)
    except (OSError, TypeError):
        return ""


# --------------------------------------------------------------- 代码能力
def probe_code():
    """A 空掩膜退回普通 BCE —— 真图占多数时这一条决定"训练到底做没做"。"""
    z = torch.zeros(2, 8, 8)
    w = L.mask_balance(z)
    okA = bool(torch.equal(w, torch.ones_like(z)))
    pred = torch.zeros(2, 8, 8, requires_grad=True)
    loss = L.balanced_bce(pred, z)
    loss.backward()
    grad_ok = float(pred.grad.abs().sum()) > 0
    add("A 空掩膜 → 普通 BCE", okA and grad_ok,
        "权重全 1=%s，梯度非零=%s" % (okA, grad_ok),
        "旧版会返回 0 损失：纯真图 batch 白跑，真图占多数时等于没训练")

    """B bce_bal 指标。"""
    m = M.BinaryMeter()
    m.update(torch.zeros(1, 4, 4), torch.zeros(1, 4, 4))
    mc = m.compute()
    okB = "bce_bal" in mc and "n_img_nopos" in mc
    add("B 指标含 bce_bal", okB, "keys=%s" % ("bce_bal" in mc),
        "旧版只有未加权 bce：背景占 90% 时会被\"全预测背景\"骗，退化被当成进步")

    """C 覆盖度失配标记。"""
    okC = "cover_ratio" in _src(M.evaluate) and "mismatch" in _src(M.evaluate)
    add("C cover_ratio/mismatch", okC, "evaluate() 里有=%s" % okC,
        "旧版抓不到 pred 比 gt 小 46 倍这种\"非全 0 的退化\"")

    """D 准入/选模型可切 bce_bal。"""
    from fed import server as S
    okD = "bce_bal" in getattr(S, "_SELECT_KEY", {})
    add("D 可用 bce_bal 判据", okD, "_SELECT_KEY=%s" % sorted(getattr(S, "_SELECT_KEY", {})),
        "旧版只能按纯 bce 选：越\"确信背景\"分越高，准入 8/8 全收")

    """E hamburger 写死 cuda 的内存补丁。"""
    okE = hasattr(origapi, "_install_hamburger_device_fix")
    add("E hamburger 设备补丁", okE, "origapi 有该函数=%s" % okE,
        "有 GPU 的机器上跑 --device cpu / check_loss 会在 bmm 报设备不一致")

    """F check_loss 的真图源自动探测。"""
    p = os.path.join(_HERE, "check_loss.py")
    txt = open(p, encoding="utf-8", errors="replace").read() if os.path.isfile(p) else ""
    okF = "probe_authentic" in txt
    add("F check_loss 自动找真图源", okF, "--list-src=%s" % ("--list-src" in txt),
        "旧版把 --real-src 默认值写死，换机器就扫不到数据直接退出")

    """G 掩膜尺度归一化（0/1 或 1-bit → 0/255）。"""
    from fed import data as Da
    z = torch.zeros(2, 4, 4)
    z[0, :, 0] = 1
    okG = hasattr(Da, "mask_to_255") and float(Da.mask_to_255(z.numpy()).max()) == 255.0
    add("G 掩膜 0/1 → 0/255", okG, "mask_to_255=%s" % hasattr(Da, "mask_to_255"),
        "0/1 或 1-bit 的 gt 图会被 generate_4masks 判成全空：训练照跑但学的是"
        "\"处处无篡改\"，外观与\"掩膜文件全黑\"一模一样")

    # K：掩膜查找兜底（后缀对不上）+ 彩色掩膜取通道
    okK = hasattr(Da, "_find_mask") and hasattr(Da, "read_mask")
    if okK:
        import tempfile
        import numpy as _np
        from PIL import Image as _Im
        _d = tempfile.mkdtemp(prefix="fedver_")
        os.makedirs(os.path.join(_d, "fake"))
        os.makedirs(os.path.join(_d, "mask"))
        _a = _np.zeros((8, 8, 3), _np.uint8)
        _a[:4, :] = (0, 255, 0)                        # 绿色前景
        _Im.fromarray(_a, "RGB").save(os.path.join(_d, "mask", "x_gt.png"))
        _Im.fromarray(_np.full((8, 8, 3), 200, _np.uint8), "RGB").save(
            os.path.join(_d, "fake", "x.jpeg"))        # .jpeg 不在任何"规则表"里
        open(os.path.join(_d, "fake.txt"), "w").write("x.jpeg\n")
        _pr, _st = Da.scan_domain(_d, "", "casia")
        okK = (len(_pr) == 1 and int(_st.get("n_missing_mask", 1)) == 0
               and float(Da.inspect_masks(_pr)["gt_frac_mean"]) == 0.5)
    add("G2 掩膜命名/彩色兜底", okK, "--",
        "数据被转成 .jpeg/.png 后后缀对不上，mask_path 变 None，"
        "报出来是 gt_frac_mean=0.0；彩色掩膜只取通道 0 也会整张读成 0")

    # G3：无清单 + `_mask.png` 同目录形态（IMD2020）
    okG3 = "imd2020" in Da.KINDS and hasattr(Da, "_scan_layout")
    if okG3:
        import tempfile
        import numpy as _np
        from PIL import Image as _Img
        _d = tempfile.mkdtemp(prefix="fedver_")
        _s = os.path.join(_d, "x")
        os.makedirs(_s)

        def _sv(p, v):
            a = _np.zeros((8, 8, 3), _np.uint8)
            a[:4, :] = v
            _Img.fromarray(a, "RGB").save(p)

        _sv(os.path.join(_s, "a_0.jpg"), (200, 200, 200))
        _sv(os.path.join(_s, "a_0_mask.png"), (255, 255, 255))
        _sv(os.path.join(_s, "a_orig.jpg"), (150, 150, 150))
        _p, _st = Da.scan_domain(_d, "", "imd2020")
        okG3 = (len(_p) == 2 and int(_st.get("n_missing_mask", 1)) == 0
                and int(_st.get("n_orig", 0)) == 1)
    add("G3 同目录 _mask 配对（IMD2020）", okG3, "kind=%s" % ("imd2020" in Da.KINDS),
        "IMD2020 / AutoSplice 没有 fake.txt、掩膜是 `_mask.png` 而不是 `_gt.png`："
        "旧版扫不出来，表现为\"源扫不到数据，跳过\"，或整源按空掩膜训练")

    # G4：data_dir 真实布局（fake/ + mask/ 分目录 + Authentic/ 真图 + COVERAGE 的
    # `13forged.tif`）。这一项对应 GPU 机上的目录结构，红着就说明没按结构读。
    okG4 = hasattr(Da, "_subdirs_ci") and hasattr(Da, "probe_mask")
    if okG4:
        import tempfile
        import numpy as _np
        from PIL import Image as _Im
        _d = tempfile.mkdtemp(prefix="fedver_")

        def _mk(root, sub, name, val):
            os.makedirs(os.path.join(root, sub), exist_ok=True)
            a = _np.zeros((8, 8, 3), _np.uint8)
            a[:4, :] = val
            _Im.fromarray(a, "RGB").save(os.path.join(root, sub, name))

        _c = os.path.join(_d, "Coverage")              # 大写目录 + forged 掩膜
        _mk(_c, "fake", "13t.tif", (200, 200, 200))
        _mk(_c, "fake", "13.tif", (180, 180, 180))     # 原图 → 应当真图
        _mk(_c, "mask", "13forged.tif", (255, 255, 255))
        _p, _st = Da.scan_domain(_c, "Coverage", "coverage", ddir=_c)
        n_pos = sum(1 for _i, m in _p if m)
        okG4 = (n_pos == 1 and int(_st.get("n_orig", 0)) == 1
                and int(_st.get("n_missing_mask", 1)) == 0
                and Da.probe_mask(os.path.join(_c, "fake", "13t.tif")) is not None)
        # 再验一次 CASIA2 形态：Authentic/ 当真图、mask/ 里是 `_gt.png`
        _k = os.path.join(_d, "CASIA2")
        _mk(_k, "fake", "Tp_a.tif", (200, 200, 200))
        _mk(_k, "mask", "Tp_a_gt.png", (255, 255, 255))
        _mk(_k, "Authentic", "39436.jpg", (120, 120, 120))
        _p2, _st2 = Da.scan_domain(_k, "CASIA2", "casia2", ddir=_k)
        okG4 = okG4 and (len(_p2) == 2 and int(_st2.get("n_auth", 0)) == 1
                         and int(_st2.get("n_missing_mask", 1)) == 0)
    add("G4 data_dir 目录结构（fake/+mask/+Authentic/）", okG4,
        "casefix=%s probe_mask=%s" % (hasattr(C, "casefix"), hasattr(Da, "probe_mask")),
        "GPU 机的 data_dir 是 `数据集/{fake|temper|Forged_*}/ + mask/ 或 Mask/ + "
        "Authentic/`，没有 fake.txt：只认清单的旧逻辑会一条都扫不到")


# --------------------------------------------------------------- 配置
def probe_cfg(path: str):
    cfg = C.load_config(C.resolve(path))
    metric = str(C.get(cfg, "delta.admit_metric", "(缺省=bce_bal)"))
    sel = str(C.get(cfg, "server_pretrain.select_by", "(缺省=bce_bal)"))
    srcs = list(C.get(cfg, "server_pretrain.sources") or [])
    img = int(C.get(cfg, "model.img_size", 0) or 0)
    tau = float(C.get(cfg, "delta.admit_tau", 0) or 0)
    rrel = float(C.get(cfg, "delta.admit_rho", 0) or 0)
    domains = list(C.get(cfg, "data.domains") or [])

    okH2 = metric != "bce" and sel != "bce"
    add("H 判据不是纯 bce", okH2, "admit_metric=%s, select_by=%s" % (metric, sel),
        "纯 bce 会奖励\"全预测背景\"：pred_frac=0 的模型每轮都能拿到正 gain")

    # 真图源有两种挂法：
    #  ① 单开一个 `kind: authentic` 的源（纯真图目录）；
    #  ② 源里自带真图目录（CASIA2 的 `Authentic/`、IMD2020 的 `<stem>_orig`）——
    #     现在 data_dir 是这种：一个 CASIA2 源同时给出篡改图和真图，别再判成"缺"。
    from fed import data as Da
    def _has_auth(s) -> bool:
        k = str(s.get("kind", "")).lower()
        if k == "authentic" or k.endswith("_orig"):
            return True
        spec = Da.KINDS.get(Da.normalize_kind(k)) or {}
        return bool(spec.get("neg")) or bool(spec.get("orig_only"))

    auth = [s for s in srcs if _has_auth(s)]
    okI = bool(auth)
    add("I 预训练挂了真图源", okI,
        "%d 个源，其中带真图 %d 个" % (len(srcs), len(auth)),
        "只喂篡改图 → 模型学不到\"真图长什么样\"，倾向把一切都判为篡改")

    # J 准入门槛：τ **不是超参、是模型状态的函数**，只能在本次 pretrain 权重上标，
    # 所以 config 里写 0 是占位、不是漏配。真正的判据是"跑 fed 之前有没有标过"。
    import json as _json
    calibs = []
    try:
        _rd = os.path.join(_ROOT, "runs_fed")
        for _d in sorted(os.listdir(_rd)):
            _p = os.path.join(_rd, _d, "calib.json")
            if not os.path.isfile(_p):
                continue
            with open(_p, encoding="utf-8") as _f:
                _cj = _json.load(_f)
            _t = _cj.get("tau_suggest", _cj.get("tau"))
            if isinstance(_t, (int, float)) and float(_t) > 0:
                calibs.append("%s(τ=%.2e)" % (_d, float(_t)))
    except Exception:                                         # noqa: BLE001
        pass

    okJ = tau > 0 or rrel > 0
    if okJ:
        add("J 准入门槛已启用", True, "tau=%g, rho_rel=%g" % (tau, rrel),
            "门槛 0 等于全收：噪声级的 +0.0002 也会被当成增益")
    else:
        add("J 准入门槛待标定（预期）", False,
            "配置里 tau=0（占位）｜已标定的 run：%s"
            % ("、".join(calibs[:3]) if calibs else "无"),
            "⚠ 未标定就 `--stage fed` = 门槛为 0 = 全收，噪声级 payload 也会被接受。"
            "正确顺序：pretrain → `fed_tools/calib_tau.py --tag <tag>` → "
            "`fed_train.py --stage fed --admit-tau auto`。"
            "pretrain 阶段看到这一行是**预期**的，不阻断流程", soft=True)

    add("-（参考）配置概览", True,
        "img_size=%d, domains=%s" % (img, ",".join(map(str, domains))),
        "img_size 应为 256（= 原 crop_size）；smoke 用 96")


# --------------------------------------------------------------- 网络结构
def probe_network():
    """M 解码头换型 / 输出网格修复是否真的落在 `network/` 上。

    为什么单列一节：`fed/` 全是新增文件，同步时不会漏；而换头改的是**你原有的**
    `network/ours_ding.py` —— 它最容易被"以为早就同步过了"。
    漏了的表现不是一个清晰的报错，而是：

        TypeError: NestedUNet.__init__() got an unexpected keyword argument 'grid_ratio'

    一行 traceback 指向 `fed/origapi.py:225`，看着像 fed/ 写错了，其实是
    `network/` 还是旧版（`__init__` 只有 `self`）。反过来也可能：新头建出来了、
    但 `head_unet` 根本没被用到，跑的是旧 forward —— 那种连报错都没有。
    """
    import importlib
    try:
        net = importlib.import_module("network.ours_ding")
    except Exception as exc:                                  # noqa: BLE001
        add("M1 network 可导入", False, "%s" % exc,
            "network/ 不存在或 import 失败，任何 build_model 都会挂在第一步")
        return

    has_head = hasattr(net, "UNetDecoderHead")
    add("M1 存在 UNetDecoderHead", has_head,
        "network/ours_ding.py",
        "缺它 = network/ 还是 12-14 之前的版本，`--head unet` 建不出来；"
        "同步 network/ours_ding.py 与 network/ours.py")

    sig = inspect.signature(net.NestedUNet.__init__)
    need = ("grid_ratio", "head", "dec_dim", "refine", "edge")
    miss = [k for k in need if k not in sig.parameters]
    add("M2 NestedUNet 接受新参数", not miss,
        "缺 %s | 实签名 %s" % (miss or "无", "(%s)" % ", ".join(sig.parameters)),
        "缺任何一个，`origapi.build_model()` 会直接 TypeError（grid_ratio / edge）或"
        "静默建出旧头（head）—— 前者报错、后者更贵：训完才发现没换型。"
        "`edge` 是 /4 轻量门控分支的开关（2026-12-14 加），"
        "config.py 已同步而 ours_ding.py 没同步时会报 "
        "\"unexpected keyword argument 'edge'\"，与当年 grid_ratio 那次一模一样")

    if miss or not has_head:
        return                                                # 不往下建，避免二次异常

    # 真建一次：只看"新头的痕迹在不在"，不训练、不做前向。
    try:
        m = origapi.build_model(use_ham=False, head="unet")
    except Exception as exc:                                  # noqa: BLE001
        add("M3 build_model(head=unet) 可建", False, "%s" % exc,
            "网络内部仍有硬编码（如写死的通道数/网格），换头会炸在构造阶段")
        return

    ok_swap = hasattr(m, "head_unet") and not hasattr(m, "decoder")
    add("M3 head=unet 只换解码头", ok_swap,
        "head_unet=%s decoder=%s" % (hasattr(m, "head_unet"), hasattr(m, "decoder")),
        "旧头的 HamDecoder / Fusion_block 若仍被建出来，参数会白占 43M，"
        "且 ΔW 上报面之外多出一份不被联邦管理的权重")

    ok_gr = hasattr(m, "grid_ratio") and abs(float(m.grid_ratio) - float(C.grid_ratio())) < 1e-9
    add("M4 网格比例已从配置落到模型", ok_gr,
        "model.grid_ratio=%s, C.grid_ratio()=%s" % (getattr(m, "grid_ratio", None), C.grid_ratio()),
        "对不上的话 legacy 头仍按写死 48×48 跑，"
        "\"512 实验\"会再次退化成\"编码器看更多像素、出口没变\"（v7 的坑）")

    try:
        import fed_train as _ft
        ok_cli = "--grid-ratio" in _src(_ft.parse_args)
    except Exception:                                         # noqa: BLE001
        ok_cli = False
    add("M5 fed_train 支持 --grid-ratio", ok_cli,
        "parse_args 源码里%s该开关" % ("有" if ok_cli else "没有"),
        "缺它做不了\"0.1875 逐位复现历史 run\"的对照，只能复制 yaml（config_sha1 会变）")

    # M6：/4 门控分支（head_edge）。四件事必须同时成立，否则要么建不出来、
    # 要么建出来了但门控是死的（那这次 A/B 就等于把 baseline 又跑了一遍）。
    try:
        me = origapi.build_model(use_ham=False, head="unet", edge=True)
        has_gate = hasattr(me.head_unet, "edge_gate")
        n_gate = (sum(p.numel() for p in me.head_unet.edge_gate.parameters())
                  if has_gate else 0)
        n_all = sum(p.numel() for p in me.parameters())
        m0 = origapi.build_model(use_ham=False, head="unet", edge=False)
        n_all0 = sum(p.numel() for p in m0.parameters())
        ok_edge = has_gate and n_gate > 0 and (n_all - n_all0) == n_gate
        add("M6 /4 门控分支（head_edge）", ok_edge,
            "edge_gate=%s, %d 参数, 全模型 %d→%d（差 %d）"
            % (has_gate, n_gate, n_all0, n_all, n_all - n_all0),
            "开关开了却没多出参数，等于门控没接上 —— 那样跑出来的"
            "\"edge 版\"其实和 baseline 同构，A/B 会得出\"无差别\"的假结论")
        try:
            import fed_train as _ft2
            ok_cli_e = "--head-edge" in _src(_ft2.parse_args)
        except Exception:                                     # noqa: BLE001
            ok_cli_e = False
        add("M6b fed_train 支持 --head-edge", ok_cli_e,
            "parse_args 源码里%s该开关" % ("有" if ok_cli_e else "没有"),
            "缺它就只能复制一份 yaml 来开分支（config_sha1 会变，"
            "两个 run 的\"同配方\"就得靠人记）")

        # M6c：起始门控值必须真的按 edge_g0 落到 bias 上。
        # 门控若没被初始化到目标值，A/B 的"起点是否偏离 baseline"这件事就失控了 ——
        # 那时日志里的 gate_g 会是个谁也说不清来历的数。
        import math as _m
        _res = []
        for _t in (0.5, 0.95):
            _mm = origapi.build_model(use_ham=False, head="unet", edge=True, edge_g0=_t)
            _got = float(torch.sigmoid(_mm.head_unet.edge_gate.bias.detach()).mean().item())
            _res.append((_t, _got, abs(_got - _t) < 1e-4))
        ok_g0 = all(r[2] for r in _res)
        add("M6c 门控起始值 g0 落到 bias", ok_g0,
            "；".join("设 %.2f → 实测 sigmoid(bias)=%.4f" % (a, b) for a, b, _ in _res),
            "edge_g0 没接进 UNetDecoderHead：所有 run 的起点都固定成 0.5，"
            "想做\"起点与 baseline 重合\"的严格 A/B 就无从下手")

        # M7：输出层宽度（head_mid）。0 与 32 各建一次，验参数增量正好是
        # (cin*mid*9 + mid) + (mid*9 + 1) - (cin+1)；并且 0 时必须还是**单个** Conv2d。
        # 这条要盯的是"cin 用错"：refine=off 时 cin=dec_dim、x4 时 cin=32，
        # 若实现里把 cin 写死成 64，x4/off 两条分支的参数会悄悄不对。
        _m0 = origapi.build_model(use_ham=False, head="unet", head_mid=0)
        _n0 = sum(p.numel() for p in _m0.head_unet.head.parameters())
        _is_conv = isinstance(_m0.head_unet.head, torch.nn.Conv2d)
        _res7 = []
        for _ref, _cin in (("x2", 64), ("x4", 32), ("off", 128)):
            # build_model 只吃 use_ham/head/edge/edge_g0/head_mid（refine 从运行时配置读），
            # 所以 refine 必须走 set_head_cfg —— 只改 cfg 不调它，建网会静默用旧结构。
            C.set_head_cfg(refine=_ref, head_mid=32)
            _mm7 = origapi.build_model(use_ham=False, head="unet", head_mid=32)
            _got7 = sum(p.numel() for p in _mm7.head_unet.head.parameters())
            _exp7 = (_cin * 32 * 9 + 32) + (32 * 9 + 1)
            _res7.append((_ref, _cin, _got7, _exp7, _got7 == _exp7))
        ok7 = _is_conv and _n0 == 65 and all(r[4] for r in _res7)
        add("M7 输出层宽度 head_mid", ok7,
            "head_mid=0 → %s，%d 参数；head_mid=32 → %s"
            % (type(_m0.head_unet.head).__name__, _n0,
               "；".join("refine=%s(cin=%d) %d/%d" % (a, b, c, d)
                        for a, b, c, d, _ in _res7)),
            "head_mid 没接进 UNetDecoderHead，或 cin 写死成了 64："
            "refine=off/x4 两条分支的参数会不对，而日志只看总参数发现不了")
        C.set_head_cfg(refine="x2", head_mid=0)
    except Exception as exc:                                  # noqa: BLE001
        add("M6 /4 门控分支（head_edge）", False, "%s" % exc,
            "edge=True 建不出来：network/ours_ding.py 里 UNetDecoderHead 还没接 edge 参数")


# ----------------------------------------------------------- 配置读入防护
def probe_config_guard():
    """M8：配置没读进来时必须**出声**，而不是安静退回默认值。

    为什么值得单列一节：`load_config` 的语义是"先铺 DEFAULTS，再用 yaml 覆盖"，
    所以配置文件**找不到**（拼错 / cwd 不对）/ **段名写错**（`pretrain:` 而非
    `server_pretrain:`）都不会报错。三个兜底默认值又恰好都很像"正常"：

        select_by  = bce_bal   看着像有意选的指标
        train_probe= 0         只表现为"训练集 IoU 一直是 —"
        sweep_thr  = False     只表现为"没有 [@阈值→IoU] 那半行"

    等发现"选模键怎么是 bce_bal"时，那一轮已经跑完了 —— 而且它按 bce_bal 选模，
    存下来的不一定是 IoU 最好的那轮。更糟的是 `sources` 也会退回 CASIA2，
    于是"在 CASIA1 上验"实际上是在 CASIA2 上训。
    """
    import io
    import tempfile
    import contextlib
    from fed import config as C

    def _capture(path):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                C.load_config(path)
            except Exception as exc:                          # noqa: BLE001
                return "<异常 %s>" % exc
        return buf.getvalue()

    _tmp = tempfile.gettempdir()

    # 1) 路径给了但文件不存在
    _p1 = os.path.join(_tmp, "_cv_missing_%d.yaml" % os.getpid())
    ok1 = "找不到配置文件" in _capture(_p1)

    # 2) 顶层段名写错（最隐蔽的一种：yaml 完全合法）
    _p2 = os.path.join(_tmp, "_cv_badsec_%d.yaml" % os.getpid())
    out2 = ""
    try:
        with open(_p2, "w", encoding="utf-8") as _f:
            _f.write("pretrain:\n  select_by: iou_fg_t\n  train_probe: 150\n")
        out2 = _capture(_p2)
    finally:
        try:
            os.remove(_p2)
        except OSError:
            pass
    ok2 = ("不认识的顶层段" in out2) and ("pretrain" in out2)

    # 3) 正常配置不能误报 —— 误报会让人迅速学会无视这条告警，等于没加
    ok3 = True
    for _p in ("fed_config.yaml", "fed_config_casia1_unet_quick.yaml"):
        if os.path.isfile(_p) and "!!" in _capture(_p):
            ok3 = False
            break

    add("M8 配置失效须告警", ok1 and ok2 and ok3,
        "缺文件 %s；错段名 %s；正常不误报 %s"
        % ("OK" if ok1 else "漏", "OK" if ok2 else "漏", "OK" if ok3 else "误报"),
        "配置没读进来时日志的指纹是：选模键=bce_bal、训练集 IoU 恒为 —、"
        "缺 [@阈值→IoU]、sources 退回 CASIA2。见到就先用 "
        "`python fed_tools/show_config.py <yaml>` 核对，别急着看精度")


# --------------------------------------------------------------- 文件时间
def probe_mtime():
    files = ["fed/losses.py", "fed/metrics.py", "fed/server.py", "fed/engine.py",
             "fed/origapi.py", "fed/config.py", "network/ours_ding.py", "network/ours.py",
             "fed_tools/check_loss.py", "fed_train.py", "fed_tools/probe_head.py",
             "fed_config_casia2_unet.yaml",      # 新线（CASIA2）对照配置
             "fed_config_casia2_unet_edge.yaml", # 新线 + /4 门控分支
             "fed_tools/imagenet_init.py",       # ImageNet 预训练权重搬运（timm→本 fork）
             "fed_config_casia1_unet_quick.yaml", # CASIA1 快速验证头宽的配置
             "fed_config_casia1_unet.yaml",      # 上一轮的数据量对照
             "run_matrix_u.sh", "fed_paper_spec.yaml"]
    print("\n文件修改时间（同步后应对得上是同一批）：")
    for rel in files:
        p = os.path.join(_ROOT, rel)
        if os.path.isfile(p):
            import time
            print("  %-28s %s" % (rel, time.strftime("%m-%d %H:%M:%S",
                                                    time.localtime(os.stat(p).st_mtime))))
        else:
            print("  %-28s （缺失）" % rel)


def probe_admit_tau():
    """M9：`--admit-tau auto` 那条路能走通，且读得对字段。

    为什么单列：这段逻辑在 `fed_train.main()` 里，前面要建模型、读配置、拼路径，
    真正跑到它的时候 GPU 已经被占上了。它出过一次典型的字段错认——把
    `calib.json` 里 `setup.n_admit`（`{域: admit 张数}` 的 **dict**）当成
    `local_epochs` 去做 `int()`，于是 `--stage fed --admit-tau auto` 在第 1038 行
    直接 TypeError，pretrain 白跑、队列白排。

    这里用一份合成 calib.json 走三条分支（正常 / 工况漂移 / 缺文件），
    既不建模型也不碰数据，秒出。
    """
    import io
    import json
    import copy
    import types
    import tempfile
    import contextlib

    try:
        import fed_train
    except Exception as exc:                                  # noqa: BLE001
        add("admit-tau auto 可用", False, "import fed_train 失败：%s" % exc,
            "--stage fed --admit-tau auto 会在读 calib.json 时崩")
        return

    calib = {"tau": 0.000423, "metric": "bce_bal",
             "setup": {"ckpt": "/x/pretrain.pth", "img_size": 256, "data_limit": 0,
                       "local_epochs": 1, "domains": ["columbia"],
                       "n_admit": {"columbia": 18, "DSO": 12}, "seed": 42, "null_draws": 5}}
    tmp = tempfile.mkdtemp(prefix="_cv_tau_")
    p = os.path.join(tmp, "calib.json")
    a = types.SimpleNamespace(stage="fed", admit_tau="auto", tag="probe")

    def _run(cal, le=1, path=p):
        """返回 (异常名 or "OK", 捕获到的 stdout, cfg 里最终的 admit_tau)。"""
        if cal is not None:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(cal, f)
        elif os.path.isfile(path):
            os.remove(path)
        cfg = copy.deepcopy(C.load_config(None))
        C.set_(cfg, "federated.local_epochs", le)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                fed_train.resolve_admit_tau(cfg, a, tmp)
            return "OK", buf.getvalue(), C.get(cfg, "delta.admit_tau")
        except SystemExit as exc:
            return "SystemExit", str(exc), None
        except Exception as exc:                              # noqa: BLE001
            return type(exc).__name__, str(exc), None

    st1, out1, tau1 = _run(calib)
    ok1 = st1 == "OK" and tau1 is not None and abs(float(tau1) - 0.000423) < 1e-9
    add("admit-tau auto 可用", ok1,
        "合成 calib.json（n_admit 为 dict）→ %s，τ 落到 cfg=%.6f" % (st1, tau1 or -1)
        if ok1 else "合成 calib.json → %s：%s" % (st1, out1.strip()[:120]),
        "--stage fed --admit-tau auto 读不了 calib.json → 正式训练开不了头")

    st2, out2, _ = _run(calib, le=2)
    ok2 = st2 == "OK" and "标定工况与本次不一致" in out2
    add("τ 工况漂移会告警", ok2,
        "local_epochs 1→2 时打出「标定工况与本次不一致」" if ok2
        else "local_epochs 改 2 后没打出漂移告警（%s）" % st2,
        "换了 local_epochs/分辨率却沿用旧 τ，准入判据与实际增益区间错位，"
        "不会报错，只会静默全拦或全放")

    st3, out3, _ = _run(None)
    ok3 = st3 == "SystemExit" and "calib_tau.py" in out3
    add("缺 calib.json 会停", ok3,
        "无 calib.json → SystemExit 并提示先跑 calib_tau.py" if ok3
        else "无 calib.json 时未停下（%s）" % st3,
        "没有 τ 却照跑，等于悄悄用回 admit_tau=0（准入退化成交不交都收）")
    try:
        os.remove(p)
    except OSError:
        pass


# --------------------------------------------------------------- 入口
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="fed/ 版本体检（能力探测）")
    ap.add_argument("--config", default="fed_config.yaml")
    args = ap.parse_args(argv)

    print("=" * 78)
    print("代码能力")
    print("=" * 78)
    probe_code()
    print("\n" + "=" * 78)
    print("网络结构（换头 / 网格修复是否同步到 network/）")
    print("=" * 78)
    probe_network()
    print("\n" + "=" * 78)
    print("配置（%s）" % args.config)
    print("=" * 78)
    probe_cfg(args.config)
    print("\n" + "=" * 78)
    print("配置读入防护（失效时是否告警）")
    print("=" * 78)
    probe_config_guard()
    print("\n" + "=" * 78)
    print("准入阈值接线（--admit-tau auto）")
    print("=" * 78)
    probe_admit_tau()

    print("\n%-26s %-6s %s" % ("检查项", "结果", "证据"))
    print("-" * 78)
    for name, ok, detail, _, soft in ROWS:
        print("%-26s %-6s %s" % (name, "OK" if ok else ("待填" if soft else "!! 缺"), detail))

    bad = [(n, imp) for n, ok, _, imp, soft in ROWS if not ok and not soft]
    if bad:
        print("\n缺失项的影响：")
        for n, imp in bad:
            print("  - %s：%s" % (n, imp))
    probe_mtime()

    print("\n结论：%s" % ("全部具备" if not bad else
                        "%d 项缺失／待改（见上），summary.json 的对应字段会缺失或失真" % len(bad)))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
