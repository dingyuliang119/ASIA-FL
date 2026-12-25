#!/usr/bin/env python
"""fed_selftest.py —— 不训练，只验证"机制对了没有"。

    python fed_selftest.py            # 全部
    python fed_selftest.py -k delta   # 只跑名字含 delta 的

每一条断言都对应一个曾经踩过、而且**日志上看不出来**的坑：
  * 一维参数打分被广播成标量 → 选通道失效（合成数据下只选出 1 个通道）
  * `index_copy_` 收到 int32 索引 → 运行时报错
  * 载荷名字少了 `i_net.` 前缀 / 多了一个点 → 注入静默跳过
  * index_select 拿 mask.long() 当索引 → 0/1 被当成位置
  * NIST16 掩膜极性搞反 → loss 学的是反的
  * 回滚不干净 → 下一轮基线被污染，结果与客户端顺序有关
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fed import config as C
from fed import data as Da
from fed import delta as D
from fed import engine as E
from fed import metrics as M
from fed import origapi
from fed.losses import balanced_bce, mask_balance

torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

_TESTS = []
_FAILED = []


def test(fn):
    _TESTS.append(fn)
    return fn


def _eq(a, b, msg=""):
    assert a == b, "%s: %r != %r" % (msg or "不相等", a, b)


# --------------------------------------------------------------- 原仓库桥接
@test
def test_fingerprint():
    fp = origapi.fingerprint()
    _eq(len(fp), len(origapi.WATCHED), "受监控文件数")
    missing = [k for k, v in fp.items() if not v.get("exists")]
    _eq(missing, [], "缺失文件")
    assert all(len(v["sha1"]) == 40 for v in fp.values())


@test
def test_build_args():
    a = origapi.build_args(num_epochs=40)
    # 原 utils/config.py：lr_decay_step = num_epochs(800) // learning_step(5) = 160，
    # 是 import 时的常数，**不因为这次只想跑 40 个 epoch 就变成 8**。
    _eq(int(a.lr_decay_step), 160, "lr_decay_step 必须等于原仓库的 160，不能被重算")
    _eq(list(a.lr_strategy), [2e-4, 1e-4, 5e-5, 2.5e-5, 1.25e-5])
    _eq(int(a.crop_size[0]), 256)
    try:
        origapi.build_args(no_such_key=1)
        raise AssertionError("未知参数应当被拒绝")
    except KeyError:
        pass


@test
def test_lr_schedule_is_original():
    """回归测试：预训练/联邦的学习率阶梯必须和原 train.py 一致。

    背景（这条测试就是为了不让它再发生）：原 config 的 lr_decay_step 是常数 160，
    短跑全程 2e-4；曾有版本改成 `epochs // 5`（"5 档铺满"），60 epoch 时
    第 41 个 epoch 只剩 2.5e-5，训练看起来"不收敛"。
    """
    cfg = C.load_config()
    strategy = [2e-4, 1e-4, 5e-5, 2.5e-5, 1.25e-5]

    # 1) faithful（默认）：无论跑多少 epoch，都是 160
    for n in (6, 16, 40, 60, 175):
        step, how = E.resolve_decay_step(cfg, n)
        _eq(step, 160, "faithful 模式下 epoch=%d 的 decay_step" % n)
        assert "faithful" in how

    # 2) 原脚本的等价性：前 160 个 epoch 恒为 2e-4，第 160 个降到 1e-4
    _eq(E.ladder_lr(0, strategy, 160), 2e-4)
    _eq(E.ladder_lr(41, strategy, 160), 2e-4, "第 41 个 epoch 原脚本仍是 2e-4")
    _eq(E.ladder_lr(159, strategy, 160), 2e-4)
    _eq(E.ladder_lr(160, strategy, 160), 1e-4)

    # 3) spread（对照用，非默认）：60 epoch → 每 12 个 epoch 降一档，
    #    第 41 个 epoch 只剩 2.5e-5 —— 比原脚本低 8 倍，这才是"不收敛"的来源。
    C.set_(cfg, "recipe.lr_schedule", "spread")
    step_s, how_s = E.resolve_decay_step(cfg, 60)
    _eq(step_s, 12)
    assert "spread" in how_s
    _eq(E.ladder_lr(41, strategy, step_s), 2.5e-5)
    assert E.ladder_lr(41, strategy, step_s) < 0.2 * E.ladder_lr(41, strategy, 160)


@test
def test_ladder_lr_matches_original():
    import contextlib
    import io
    from utils.utils import adjust_learning_rate
    strategy = [2e-4, 1e-4, 5e-5, 2.5e-5, 1.25e-5]
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    for ep in (0, 1, 7, 8, 15, 16, 24, 31, 32, 39):
        with contextlib.redirect_stdout(io.StringIO()):
            adjust_learning_rate(opt, ep, strategy, 8)
        _eq(float(opt.param_groups[0]["lr"]), E.ladder_lr(ep, strategy, 8), "epoch %d" % ep)
    _eq(E.ladder_lr(999, strategy, 8), 1.25e-5, "越界夹到最后一档")


# --------------------------------------------------------------- 通道映射
@test
def test_channel_map():
    net = origapi.build_model()
    cm = D.build_channel_map(net, stages=[1, 2], include_downsample=True)
    _eq(cm.stage_sizes[1], 192)
    _eq(cm.stage_sizes[2], 384)
    _eq(cm.total_channels, 576)
    # 12 个 Block（stage1 有 3 个、stage2 有 9 个）× 8 条规则 + 2 个 stage 的 downsample×2
    _eq(len(cm.entries), 100, "张量数")
    _eq(cm.surface_elems, 12088512, "上行面元素数")
    names = {e.name for e in cm.entries}
    assert "i_net.stages.1.0.dwconv.weight" in names
    assert not any(".." in n for n in names), "名字里不该出现连续两个点"
    assert not any(n.endswith("pwconv1.bias") for n in names), "pwconv1.bias 不该上行"


@test
def test_channel_scores_point_back():
    """只扰动一个通道，打分必须指回它（一维参数广播 bug 的回归测试）。"""
    net = origapi.build_model()
    cm = D.build_channel_map(net, stages=[1, 2])
    base = {k: v.clone() for k, v in net.state_dict().items()}
    for stage, target in ((1, 37), (2, 5)):
        net.load_state_dict(base)
        with torch.no_grad():
            net.i_net.stages[stage][0].dwconv.weight[target] += 1.0
        sc = D.channel_scores(net, base, cm)
        _eq(int(sc[stage].argmax()), target, "stage %d argmax" % stage)
        # 只扰动了一个通道 → 其余通道分数必须严格为 0
        others = torch.cat([sc[stage][:target], sc[stage][target + 1:]])
        _eq(float(others.abs().max()), 0.0, "未被扰动的通道分数应为 0")
        assert float(sc[stage][target]) > 0, "目标通道分数应 > 0"
        sel = D.select_channels(sc, cm, 0.2)
        assert target in sel[stage].tolist(), "目标通道应被选中"
        _eq(int(sel[stage].numel()), int(round(0.2 * cm.stage_sizes[stage])), "选中数量")


@test
def test_select_and_payload():
    net = origapi.build_model()
    cm = D.build_channel_map(net, stages=[1, 2])
    base = {k: v.clone() for k, v in net.state_dict().items()}
    with torch.no_grad():
        for e in cm.entries:
            p = dict(net.named_parameters())[e.name]
            p.add_(torch.randn_like(p) * 1e-4)
    for rho in (0.1, 0.2):
        pl = D.build_payload(net, base, cm, rho=rho, dtype="fp16")
        expect = sum(int(round(rho * C_)) for C_ in cm.stage_sizes.values())
        _eq(pl["meta"]["n_sel_channels"], expect, "选中通道总数（ρ=%.2f）" % rho)
        _eq(pl["meta"]["dtype"], "fp16")
        _eq(D.check_payload(pl, net, cm), [], "载荷应无问题")
        # fp16 → 字节数约为元素数 ×2 + 索引 ×4
        assert abs(pl["meta"]["n_bytes"] - (pl["meta"]["n_vals"] * 2 + pl["meta"]["n_idx"] * 4)) < 10
    pl = D.build_payload(net, base, cm, rho=0.2, signal="random", seed=3)
    _eq(D.check_payload(pl, net, cm), [], "random 载荷也应合格")
    pl = D.build_payload(net, base, cm, rho=1.0, signal="full")
    _eq(D.check_payload(pl, net, cm), [], "full 载荷也应合格")


@test
def test_payload_validation_catches_corruption():
    net = origapi.build_model()
    cm = D.build_channel_map(net, stages=[1, 2])
    base = {k: v.clone() for k, v in net.state_dict().items()}
    pl = D.build_payload(net, base, cm, rho=0.2)
    name = next(iter(pl["layers"]))

    bad = {"meta": dict(pl["meta"]), "layers": {name: dict(pl["layers"][name])}}
    bad["layers"][name]["idx"] = torch.tensor([10 ** 6], dtype=torch.int32)
    assert any("越界" in x for x in D.check_payload(bad, net, cm)), "越界索引应被抓到"

    bad2 = {"meta": dict(pl["meta"]), "layers": {"i_net.not_exist.weight":
                                                 dict(pl["layers"][name])}}
    assert any("不存在" in x for x in D.check_payload(bad2, net, cm)), "假参数名应被抓到"

    bad3 = {"meta": dict(pl["meta"]), "layers": {name: dict(pl["layers"][name])}}
    v = bad3["layers"][name]["val"].clone()
    v.view(-1)[0] = float("nan")
    bad3["layers"][name]["val"] = v
    assert any("NaN" in x for x in D.check_payload(bad3, net, cm)), "NaN 应被抓到"


@test
def test_apply_restore_bitwise():
    net = origapi.build_model()
    cm = D.build_channel_map(net, stages=[1, 2])
    base = {k: v.clone() for k, v in net.state_dict().items()}
    with torch.no_grad():
        for e in cm.entries:
            dict(net.named_parameters())[e.name].add_(0.01)
    pl = D.build_payload(net, base, cm, rho=0.2, dtype="fp32")
    net.load_state_dict(base)

    snap = D.snapshot(net, pl)
    params = dict(net.named_parameters())
    untouched = "i_net.stages.0.0.dwconv.weight"     # stage 0 不在上行面里
    before_untouched = params[untouched].clone()
    n = D.apply_payload(net, pl, alpha=0.5)
    assert n > 0
    assert torch.equal(params[untouched], before_untouched), "未选中的张量不该被动"
    _eq(D.restore(net, snap), 0.0, "回滚残差必须严格为 0")
    for k, v in base.items():
        assert torch.equal(net.state_dict()[k], v), "回滚后应与基线 bitwise 一致：%s" % k
    _eq(D.alpha_zero_check(net, pl), 0.0, "α=0 不应改变任何参数")


@test
def test_apply_payloads_mean_clip():
    """多份载荷合并：mean 按通道计数平均（不稀释单份通道）、sum 等价旧行为、
    clip_rel 只缩不放且不改方向。"""
    # --- 玩具模块：手算基准，覆盖 axis=0 的 4D/1D 与 axis=1 的 2D
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(7)
            self.w0 = torch.nn.Parameter(torch.randn(4, 2, 3, 3, generator=g))
            self.w1 = torch.nn.Parameter(torch.randn(5, 4, generator=g))
            self.b0 = torch.nn.Parameter(torch.randn(4, generator=g))

    specs = (("w0", 0), ("w1", 1), ("b0", 0))

    def mkp(mod, chans, seed):
        g = torch.Generator().manual_seed(seed)
        idx = torch.tensor(chans, dtype=torch.int32)
        layers = {}
        for nm, ax in specs:
            shp = list(dict(mod.named_parameters())[nm].shape)
            shp[ax] = len(chans)
            layers[nm] = {"stage": 1, "axis": ax, "idx": idx.clone(),
                          "val": torch.randn(shp, generator=g)}
        return {"layers": layers}

    toy = Toy()
    p0 = {k: v.detach().clone() for k, v in toy.named_parameters()}
    A = mkp(toy, [0, 1], 11)
    B = mkp(toy, [1, 2], 12)
    alpha = 0.5

    # mean：ch0 只被 A 碰 -> 不稀释；ch1 被两份碰 -> 平均；ch2 只被 B 碰；ch3 不动
    info = D.apply_payloads(toy, [A, B], alpha=alpha, mode="mean")
    cur = dict(toy.named_parameters())
    for nm, ax in specs:
        va = A["layers"][nm]["val"]
        vb = B["layers"][nm]["val"]
        exp = p0[nm].clone()
        exp.index_copy_(ax, torch.tensor([0]), p0[nm].index_select(ax, torch.tensor([0]))
                        + alpha * va.index_select(ax, torch.tensor([0])))
        exp.index_copy_(ax, torch.tensor([1]), p0[nm].index_select(ax, torch.tensor([1]))
                        + alpha * 0.5 * (va.index_select(ax, torch.tensor([1]))
                                         + vb.index_select(ax, torch.tensor([0]))))
        exp.index_copy_(ax, torch.tensor([2]), p0[nm].index_select(ax, torch.tensor([2]))
                        + alpha * vb.index_select(ax, torch.tensor([1])))
        assert torch.allclose(cur[nm], exp, atol=1e-6, rtol=1e-6), "%s mean 结果不对" % nm
    _eq(info["n_vals"], 2 * len(specs) * 2, "n_vals")
    _eq(info["n_vals_union"], len(specs) * 3, "unique 通道数应为 3")
    _eq(info["n_touched_ge2"], len(specs) * 1, "被 >=2 份碰过的通道应为 1 个/张量")

    # sum == 逐份 apply_payload（逐位）
    toy.load_state_dict(dict(p0))
    D.apply_payloads(toy, [A, B], alpha=alpha, mode="sum")
    q = {k: v.detach().clone() for k, v in toy.named_parameters()}
    toy.load_state_dict(dict(p0))
    D.apply_payload(toy, A, alpha=alpha)
    D.apply_payload(toy, B, alpha=alpha)
    for k, v in toy.named_parameters():
        assert torch.equal(v.detach(), q[k]), "sum 应与逐份注入逐位相同：%s" % k

    # alpha=0 -> 不动；空列表不炸
    toy.load_state_dict(dict(p0))
    D.apply_payloads(toy, [A, B], alpha=0.0, mode="mean")
    for k, v in toy.named_parameters():
        assert torch.equal(v.detach(), p0[k]), "alpha=0 不该改参数：%s" % k
    D.apply_payloads(toy, [], alpha=0.5, mode="mean")
    for k, v in toy.named_parameters():
        assert torch.equal(v.detach(), p0[k]), "空载荷不该改参数：%s" % k

    # --- 真实模型：与独立稠密累加参考对拍
    torch.manual_seed(0)
    net = origapi.build_model()
    for _p in net.parameters():
        _p.requires_grad_(False)
    cm = D.build_channel_map(net, stages=[1, 2])
    base = {k: v.detach().clone() for k, v in net.named_parameters()}
    params = dict(net.named_parameters())
    pls = []
    with torch.no_grad():
        for s in (1, 2):
            for e in cm.entries:
                params[e.name].copy_(base[e.name])
                params[e.name].add_(torch.randn_like(params[e.name]) * (1e-3 * s))
            pls.append(D.build_payload(net, base, cm, rho=0.5, dtype="fp32"))
    for e in cm.entries:
        params[e.name].copy_(base[e.name])

    touched = sorted({nm for pl in pls for nm in pl["layers"] if nm in params})
    want = {}
    for nm in touched:
        acc = torch.zeros_like(base[nm])
        cnt = None
        ax = None
        for pl in pls:
            blk = pl["layers"].get(nm)
            if blk is None:
                continue
            ax = int(blk["axis"]) % base[nm].dim()
            if cnt is None:
                cnt = torch.zeros(base[nm].shape[ax])
            idx = blk["idx"].to(torch.long)
            acc.index_add_(ax, idx, blk["val"].float())
            cnt.index_add_(0, idx, torch.ones(idx.numel()))
        view = [1] * base[nm].dim()
        view[ax] = cnt.numel()
        want[nm] = base[nm] + alpha * acc / cnt.clamp(min=1.0).view(view)

    got = D.apply_payloads(net, pls, alpha=alpha, mode="mean")
    _eq(got["n_clipped"], 0, "未给 clip 不该裁剪")
    for nm in touched:
        d = float((params[nm].detach() - want[nm]).abs().max())
        scale = float(want[nm].abs().max()) + 1e-12
        assert d <= 1e-5 * scale, "mean 与稠密参考不符：%s 最大差 %.3g" % (nm, d)
    for e in cm.entries:
        if e.name not in touched:
            assert torch.equal(params[e.name], base[e.name]), "未碰的张量不该动：%s" % e.name

    # 无 clip 的 Delta 作为方向参照
    unl = {nm: (want[nm] - base[nm]).clone() for nm in touched}
    for e in cm.entries:
        params[e.name].copy_(base[e.name])

    # clip_rel：收紧到 2e-3 -> 每个张量 norm(Delta)/norm(W) <= clip，且只缩不放
    clip = 2e-3
    got2 = D.apply_payloads(net, pls, alpha=alpha, mode="mean", clip_rel=clip)
    assert got2["n_clipped"] >= 1, "clip 应至少触发一次"
    n_over = 0
    n_zero = 0
    for nm in touched:
        dn = params[nm].detach() - base[nm]
        wn = float(base[nm].norm())
        if wn <= 0.0:
            # 零基线张量（LayerNorm/卷积 bias 全 0）：跳过裁剪，不冻死
            n_zero += 1
            assert torch.allclose(dn, unl[nm], atol=1e-6, rtol=1e-5), \
                "零基线张量 %s 不该被 clip 压掉" % nm
            continue
        rel = float(dn.norm()) / max(wn, 1e-30)
        rel0 = float(unl[nm].norm()) / max(wn, 1e-30)
        assert rel <= clip * 1.001 + 1e-12, "%s 超了 trust region：%.4g > %.4g" % (nm, rel, clip)
        if rel0 > clip:
            n_over += 1
        else:
            assert torch.allclose(dn, unl[nm], atol=1e-6, rtol=1e-5), "未超限的 %s 不该被改" % nm
            continue
        # 只缩不放、不改方向：最小二乘标量 s，残差应只来自 fp32 舍入
        u = unl[nm].reshape(-1)
        d = dn.reshape(-1)
        s = float((d * u).sum() / (u * u).sum().clamp(min=1e-30))
        err = float((d - s * u).norm()) / max(float(d.norm()), 1e-30)
        assert err < 1e-4, "裁剪改变了方向：%s（相对残差 %.3g）" % (nm, err)
        assert s <= 1.0 + 1e-6, "clip 只能缩不能放：%s scale=%.6f" % (nm, s)
        assert abs(s * rel0 - clip) < 1e-3 * clip, \
            "缩放倍数应正好压到 clip：%s s*rel0=%.4g clip=%.4g" % (nm, s * rel0, clip)
    _eq(got2["n_clipped"], n_over, "n_clipped 与手工统计的超限张量数不符")
    _eq(got2["n_zero_skip"], n_zero, "零基线张量数不符")
    assert got2["max_rel"] >= clip - 1e-6 or n_over == 0

    # clip_rel 很大时等于不裁剪
    for e in cm.entries:
        params[e.name].copy_(base[e.name])
    got3 = D.apply_payloads(net, pls, alpha=alpha, mode="mean", clip_rel=1e3)
    _eq(got3["n_clipped"], 0, "clip 很大时不该裁剪")
    for nm in touched:
        d = float((params[nm].detach() - want[nm]).abs().max())
        assert d <= 1e-6 * (float(want[nm].abs().max()) + 1e-12), "大 clip 应与无 clip 一致：%s" % nm
    for e in cm.entries:
        params[e.name].copy_(base[e.name])


@test
def test_control_payloads():
    net = origapi.build_model()
    cm = D.build_channel_map(net, stages=[1, 2])
    base = {k: v.clone() for k, v in net.state_dict().items()}
    with torch.no_grad():
        for e in cm.entries:
            dict(net.named_parameters())[e.name].add_(torch.randn_like(
                dict(net.named_parameters())[e.name]) * 1e-4)
    pl = D.build_payload(net, base, cm, rho=0.2)
    for ctrl in (D.permute_payload(pl, 1), D.gaussian_payload(pl, 2)):
        _eq(D.check_payload(ctrl, net, cm), [], "对照载荷应结构合法")
        _eq(sorted(ctrl["layers"]), sorted(pl["layers"]))
        for k in pl["layers"]:
            _eq(tuple(ctrl["layers"][k]["val"].shape), tuple(pl["layers"][k]["val"].shape))


# --------------------------------------------------------------- 损失/指标
@test
def test_balanced_bce_equals_manual():
    torch.manual_seed(0)
    gt = (torch.rand(2, 16, 16) > 0.8).float()
    pred = torch.randn(2, 16, 16)
    pos, neg, tot = (gt == 1).sum().float(), (gt == 0).sum().float(), gt.numel()
    w = torch.ones_like(gt)
    w[gt == 1] = 0.5 / (pos / tot)
    w[gt == 0] = 0.5 / (neg / tot)
    ref = torch.mean(torch.nn.functional.binary_cross_entropy_with_logits(
        pred, gt, reduction="none") * w)
    assert abs(float(balanced_bce(pred, gt)) - float(ref)) < 1e-6
    # 等价性：0.5 × (正像素均值 + 负像素均值)
    l = torch.nn.functional.binary_cross_entropy_with_logits(pred, gt, reduction="none")
    assert abs(float(balanced_bce(pred, gt)) - float(0.5 * (l[gt == 1].mean() + l[gt == 0].mean()))) < 1e-5


@test
def test_mask_balance_empty_falls_back_to_plain_bce():
    """train.py:114 的分支：无正像素时 mask_balance 保持全 1 → 普通 BCE。

    这是最容易写错的一处：若返回 0 损失，纯真图 batch 的梯度恒为 0，
    优化器空转，训练等于没做（真图占数据绝大多数时后果最严重）。
    """
    torch.manual_seed(0)
    pred = torch.randn(2, 8, 8, requires_grad=True)
    gt = torch.zeros(2, 8, 8)

    bal = mask_balance(gt)
    assert torch.equal(bal, torch.ones_like(gt)), "无正像素时权重必须全 1"

    loss = balanced_bce(pred, gt)
    plain = torch.nn.functional.binary_cross_entropy_with_logits(pred, gt)
    assert abs(float(loss) - float(plain)) < 1e-7, \
        "无正像素时应退化为普通 BCE（%s vs %s）" % (float(loss), float(plain))
    assert float(loss) > 0.0, "纯真图 batch 的损失不能是 0，否则梯度为 0、等于不训练"

    loss.backward()
    assert pred.grad is not None and float(pred.grad.abs().sum()) > 0.0, \
        "纯真图 batch 必须产生非零梯度（把 logits 往下压）"

    # 混合 batch：只有部分图为真图时，仍按 batch 统一统计（原代码口径）
    gt2 = gt.clone()
    gt2[0, :2, :2] = 1
    bal2 = mask_balance(gt2)
    pos = float((gt2 == 1).sum())
    assert abs(float(bal2[gt2 == 1][0]) - 0.5 / (pos / gt2.numel())) < 1e-6
    assert float(bal2[gt2 == 0][0]) > 0.0


@test
def test_bce_bal_metric_matches_training_weighting():
    """评估里的 bce_bal 必须与训练用的平衡权重同口径（逐图）。"""
    torch.manual_seed(1)
    logits = torch.randn(3, 12, 12)
    gt = torch.zeros(3, 12, 12)
    gt[0, 2:6, 2:6] = 1
    gt[1, 5:9, 3:7] = 1                        # 第 3 张是纯真图
    meter = M.BinaryMeter()
    meter.update(logits, gt)
    m = meter.compute()

    ref = 0.0
    for i in range(3):
        gi = gt[i].reshape(-1)
        bi = torch.nn.functional.binary_cross_entropy_with_logits(
            logits[i].reshape(-1), gi, reduction="none")
        ref += float(torch.mean(bi * mask_balance(gi)))
    ref /= 3.0
    assert abs(m["bce_bal"] - ref) < 1e-6, "bce_bal 与逐图平衡 BCE 不一致"
    assert m["n_img_nopos"] == 1, "应统计到 1 张纯真图"
    assert m["bce"] != m["bce_bal"], "未加权 bce 与平衡 bce 不应恰好相等"


@test
def test_metrics_perfect_and_flipped():
    gt = torch.zeros(32, 32)
    gt[8:20, 8:20] = 1
    logit = (gt * 20 - 10)                        # 概率几乎 0/1
    r = M.per_image_f1_auc(logit, gt)
    assert r["f1"] > 0.99, "完美预测的 F1 应接近 1，得到 %s" % r["f1"]
    assert r["auc_bin"] > 0.99
    r2 = M.per_image_f1_auc(-logit, gt)           # 完全反向
    assert r2["f1"] > 0.99, "极性翻转后取 max 仍应接近 1（原作者的设计）"


@test
def test_pixel_acc():
    gt = torch.zeros(2, 8, 8)
    gt[0, :4] = 1
    logit = gt * 10 - 5
    _eq(M.pixel_acc(logit, gt), 1.0)
    _eq(M.pixel_acc(-logit, gt), 0.0)


# --------------------------------------------------------------- 准入
@test
def test_admitter_accept_and_reject():
    from fed.admit import DeltaAdmitter
    net = origapi.build_model()
    cm = D.build_channel_map(net, stages=[1, 2])
    base = {k: v.clone() for k, v in net.state_dict().items()}
    with torch.no_grad():
        for e in cm.entries:
            dict(net.named_parameters())[e.name].add_(0.01)
    pl = D.build_payload(net, base, cm, rho=0.2, dtype="fp32")
    net.load_state_dict(base)

    peak = [0.0]

    def score_pos():
        p = dict(net.named_parameters())["i_net.stages.1.0.dwconv.weight"]
        v = float((p - base["i_net.stages.1.0.dwconv.weight"]).abs().mean())
        peak[0] = max(peak[0], v)
        return v

    ad = DeltaAdmitter(net, score_pos, alpha=0.5, tau_abs=0.0, rho_rel=0.0, cmap=cm, verbose=False)
    rec = ad.evaluate("c1", pl, score_base=0.0)
    assert rec["ok"] and rec["gain"] > 0, "正向载荷应可判定，得到 %r" % (rec,)
    _eq(rec["residual"], 0.0, "试注入后必须回滚干净")
    ad.decide([rec])
    assert rec["accepted"], "gain>0 且 τ=0 时应接受"

    ad2 = DeltaAdmitter(net, lambda: -score_pos(), alpha=0.5, tau_abs=0.0, cmap=cm, verbose=False)
    rec2 = ad2.evaluate("c2", pl, score_base=0.0)
    ad2.decide([rec2])
    assert not rec2["accepted"], "gain<0 时应拒绝"

    bad = {"meta": dict(pl["meta"]), "layers": {}}
    rec3 = ad2.evaluate("c3", bad, 0.0)
    assert not rec3["ok"] and rec3["problems"], "空载荷应被判失败"


@test
def test_admit_gate_off_accepts_all():
    """准入开关 off（全收对照）：负增益载荷也接受，但 gain 仍照算、校验仍生效。"""
    from fed.admit import DeltaAdmitter
    net = origapi.build_model()
    cm = D.build_channel_map(net, stages=[1, 2])
    base = {k: v.clone() for k, v in net.state_dict().items()}
    with torch.no_grad():
        for e in cm.entries:
            dict(net.named_parameters())[e.name].add_(0.01)
    pl = D.build_payload(net, base, cm, rho=0.2, dtype="fp32")
    net.load_state_dict(base)

    ad = DeltaAdmitter(net, lambda: -1.0, alpha=0.5, tau_abs=0.0, rho_rel=0.0,
                       cmap=cm, verbose=False, gate=False)
    rec = ad.evaluate("c1", pl, score_base=0.0)
    assert rec["ok"] and rec["gain"] < 0, "前置条件：应为负增益载荷，得到 %r" % (rec,)
    ad.decide([rec])
    assert rec["accepted"], "gate=off 时负增益也应接受（全收对照）"
    assert "admit_gate=off" in rec["reason"], rec["reason"]

    # gate=off 不等于跳过校验：坏载荷仍不能进
    bad = {"meta": dict(pl["meta"]), "layers": {}}
    rec2 = ad.evaluate("c2", bad, 0.0)
    ad.decide([rec2])
    assert not rec2["accepted"], "gate=off 仍应拒绝校验失败的载荷"

    # gate=on 的同一条负增益载荷必须被拒（确认开关真的接在判定上）
    ad2 = DeltaAdmitter(net, lambda: -1.0, alpha=0.5, tau_abs=0.0, rho_rel=0.0,
                        cmap=cm, verbose=False, gate=True)
    rec3 = ad2.evaluate("c3", pl, score_base=0.0)
    ad2.decide([rec3])
    assert not rec3["accepted"], "gate=on 时负增益应被拒"


@test
def test_average_states_fedavg():
    """FedAvg 聚合：加权平均、fp16 保精度累加、不改入参、非法输入报错、commit_fedavg 生效。"""
    from fed.server import average_states, Server
    a = {"w": torch.tensor([1.0, 2.0], dtype=torch.float32),
         "b": torch.tensor([0.5, 0.5], dtype=torch.float16),
         "n": torch.tensor([3], dtype=torch.long)}
    b = {"w": torch.tensor([3.0, 4.0], dtype=torch.float32),
         "b": torch.tensor([1.5, 1.5], dtype=torch.float16),
         "n": torch.tensor([9], dtype=torch.long)}
    out = average_states([a, b], [1.0, 3.0])
    assert torch.allclose(out["w"], torch.tensor([2.5, 3.5])), "加权平均错：%r" % out["w"]
    assert out["b"].dtype == torch.float16 and torch.allclose(
        out["b"].float(), torch.tensor([1.25, 1.25])), "fp16 平均错：%r" % out["b"]
    assert torch.equal(out["n"], a["n"]), "非浮点张量应取第一份"
    assert out["w"] is not a["w"] and torch.equal(a["w"], torch.tensor([1.0, 2.0])), \
        "average_states 不能改入参"
    out2 = average_states([a, b])
    assert torch.allclose(out2["w"], torch.tensor([2.0, 3.0])), "默认等权错"
    for bad_w in ([1.0], [-1.0, 2.0], [0.0, 0.0]):
        try:
            average_states([a, b], bad_w)
            raise AssertionError("权重 %r 应报 ValueError" % (bad_w,))
        except ValueError:
            pass
    try:
        average_states([])
        raise AssertionError("空状态列表应报 ValueError")
    except ValueError:
        pass
    try:
        average_states([a, {"w": torch.zeros(3), "b": a["b"], "n": a["n"]}], [1, 1])
        raise AssertionError("形状不一致应报 ValueError")
    except ValueError:
        pass
    try:
        average_states([a, {"w": a["w"], "b": a["b"]}], [1, 1])
        raise AssertionError("缺键应报 ValueError")
    except ValueError:
        pass

    s = Server({}, device="cpu")
    st0 = {k: v.clone() for k, v in s.state.items()}
    st1 = {k: v.clone() for k, v in s.state.items()}
    key = "i_net.stages.1.0.dwconv.weight"
    with torch.no_grad():
        st1[key].add_(1.0)
    info = s.commit_fedavg([st0, st1], [1.0, 1.0])
    assert torch.allclose(s.state[key], st0[key] + 0.5, atol=1e-6), \
        "commit_fedavg 没按权重平均"
    assert abs(info["weights"][1] - 0.5) < 1e-9, "返回权重不对：%r" % info


@test
def test_load_state_shares_and_commit_isolates():
    """`load_state` 只引用不拷贝；`commit` 不许原地改调用方的 baseline。

    守的是"省内存"改动的安全边界：把 `load_state` 里那次整模型复拷去掉之后，
    `server.state` 与调用方传进来的 `baseline` 是同一份张量。哪天有人在 commit
    里写成 `state[k] += ...`，就会把 baseline 一起改掉——症状是"每轮增益越来越小"
    或"回滚不干净"，从日志上几乎看不出来。
    """
    from fed.server import Server
    s = Server({}, device="cpu")
    base = {k: v.clone() for k, v in s.state.items()}
    s.load_state(base)
    assert s.state is base, "load_state 应直接引用传入的 state（再拷一份就白占整模型内存）"

    cm = D.build_channel_map(s.model, stages=[1, 2])
    with torch.no_grad():
        for e in cm.entries:
            dict(s.model.named_parameters())[e.name].add_(0.01)
    pl = D.build_payload(s.model, base, cm, rho=0.2, dtype="fp32")
    s.load_state(base)

    before = {k: v.clone() for k, v in base.items()}
    s.commit(base, [pl], alpha=0.5)
    assert all(torch.equal(base[k], before[k]) for k in before), \
        "commit 不能原地修改调用方的 baseline，否则回滚与增益判定全被污染"
    assert s.state is not base, "commit 之后 state 应是新的一份（模型已被注入）"
    assert any(not torch.equal(s.state[k], before[k]) for k in before), \
        "commit 之后 state 必须真的变了"


# --------------------------------------------------------------- 数据
@test
def test_three_way():
    for n in (10, 24, 160, 564):
        sp = Da.three_way(n, 0.7, 0.15, 20, seed=1)
        allids = sp["train"] + sp["admit"] + sp["test"]
        _eq(len(allids), len(set(allids)), "三段不应交叉（n=%d）" % n)
        assert len(allids) <= n
        assert len(sp["train"]) >= 1
        assert len(sp["test"]) >= min(n, max(1, min(20, int(round(n * 0.3))))) - 1


@test
def test_domain_dataset_and_polarity():
    """DomainDataset 的形状与掩膜极性：用临时目录造，不依赖机器上有没有真数据。

    以前这里直接读 `data_root` 下的 Columbia/NIST16——换台机器、或者只同步了
    目录结构就会红。测试要验的是"代码行为"，不是"数据在不在"。
    """
    import tempfile
    import numpy as np
    from PIL import Image

    def save(p, w=32, h=32, frac=1.0):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        a = np.zeros((h, w, 3), np.uint8)
        a[:, : int(round(w * frac))] = 255
        Image.fromarray(a, "RGB").save(p)

    # columbia：掩膜白区就是篡改区，不翻
    d = tempfile.mkdtemp(prefix="fedpol_")
    save(os.path.join(d, "fake", "s1.tif"), frac=0.0)
    save(os.path.join(d, "mask", "s1_gt.png"), frac=0.75)
    pairs, st = Da.scan_domain(d, "columbia", "columbia", ddir=d)
    _eq(len(pairs), 1)
    _eq(int(st["n_missing_mask"]), 0)
    ds = Da.DomainDataset(pairs, (64, 64), aug=True, flip=Da.KINDS["columbia"]["flip"])
    x, masks, cls = ds[0]
    _eq(tuple(x.shape), (3, 64, 64))
    _eq(tuple(masks[0].shape), (64, 64))
    for mm in masks:
        assert set(mm.unique().tolist()) <= {0.0, 1.0}, "掩膜应二值"
    _eq(int(cls), 1)
    assert abs(float(masks[0].mean()) - 0.75) < 0.05, "columbia 不翻转，前景应约 0.75"

    # NIST16：掩膜白=未篡改（原代码 torch.abs(mask-1)），翻转后前景应是 1-白区
    d2 = tempfile.mkdtemp(prefix="fedpol16_")
    save(os.path.join(d2, "fake", "n1.jpg"), frac=0.0)
    save(os.path.join(d2, "mask", "n1_remove_gt.png"), frac=0.75)
    pairs2, _ = Da.scan_domain(d2, "NIST16", "nist16", ddir=d2)
    _eq(len(pairs2), 1, "NIST16 的 `_remove_gt` 掩膜应能配上（归一化索引）")
    ds2 = Da.DomainDataset(pairs2, (64, 64), aug=False, flip=Da.KINDS["nist16"]["flip"])
    _x2, m2, _c2 = ds2[0]
    assert abs(float(m2[0].mean()) - 0.25) < 0.05, \
        "NIST16 翻转后前景应约 0.25，实际 %.3f" % float(m2[0].mean())

    _eq(Da.KINDS["nist16"]["flip"], True, "NIST16 必须翻转（原代码 torch.abs(mask-1)）")
    for k in ("columbia", "coverage", "dso", "casia", "authentic", "imd2020", "autosplice"):
        _eq(Da.KINDS[k]["flip"], False, "%s 不该翻转" % k)


def _mk_eval_root() -> str:
    """造一个"原仓库口径"的临时数据根（columbia + NIST16 的清单形态）。

    `utils/load_edata.py` 是按 `fake.txt` / `alllist.txt` 读的，原样复刻才能验
    `eval_root()` 的重定向是否生效——但绝不该依赖机器上真实存在的测试集。
    """
    import tempfile
    import numpy as np
    from PIL import Image

    root = tempfile.mkdtemp(prefix="fedeval_")

    def save(p, frac=0.5):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        a = np.zeros((32, 32, 3), np.uint8)
        a[:, : int(round(32 * frac))] = 255
        Image.fromarray(a, "RGB").save(p)

    save(os.path.join(root, "columbia", "fake", "c1.tif"), 0.0)
    save(os.path.join(root, "columbia", "mask", "c1_gt.png"), 0.5)
    open(os.path.join(root, "columbia", "fake.txt"), "w").write("c1.tif\n")

    save(os.path.join(root, "NIST16", "fake", "NC2016_0001.jpg"), 0.0)
    save(os.path.join(root, "NIST16", "mask", "NC2016_0001_remove_gt.png"), 0.75)
    open(os.path.join(root, "NIST16", "alllist.txt"), "w").write(
        "NC2016_0001.jpg NC2016_0001_remove_gt.png\n")
    return root


@test
def test_eval_root_redirect():
    root = _mk_eval_root()
    m = origapi.orig()
    a = origapi.build_args(crop_size=[64, 64])
    with origapi.eval_root(root):
        ds = m["load_edata"].ValColumbia(a)
        assert ds.image_names, "重定向后应能读到 columbia 清单"
        got = ds.image_names[0].replace("\\", "/").lower()
        want = root.replace("\\", "/").lower()
        assert got.startswith(want), "路径应指向 %s，实际 %s" % (want, got)
    # 退出上下文后应恢复原行为
    _eq(m["load_edata"].BaseData.__init__.__name__, "__init__")


@test
def test_official_loader_shapes():
    root = _mk_eval_root()
    a = origapi.build_args(crop_size=[64, 64])
    loader, label = origapi.official_loader(a, origapi.DOMAIN_TAG["nist16"], root=root)
    _eq(label, "NIST16")
    batch = next(iter(loader))
    assert len(batch) in (4, 5), "原 Val* 返回值是 4 或 5 元组，实际 %d" % len(batch)
    x, mask = batch[0], batch[1]
    _eq(tuple(x.shape[1:]), (3, 64, 64))
    _eq(tuple(mask.shape[1:]), (1, 64, 64))


@test
def test_hamburger_device_follows_input():
    """`network/hamburger.py:155` 把 bases 建在"有 GPU 就用 cuda"上，不看模型在哪。

    在 GPU 机器上跑 CPU 前向必然 bmm 设备不一致（本项目在 pop-os 上就踩到）。
    `origapi._install_hamburger_device_fix()` 只改内存：forward 记下输入设备，
    `_build_bases` 跟随它。这里同时验证"不再依赖 torch.cuda.is_available()"。
    """
    origapi.orig()                              # 确保补丁已安装
    hb = __import__("network.hamburger", fromlist=["NMF2D"])
    NMF2D = hb.NMF2D
    assert getattr(NMF2D._build_bases, "_fed_patched", False), "补丁没装上"

    n = NMF2D()
    n._fed_dev = torch.device("meta")          # 模拟"输入在别的设备"
    # 比 `.type` 而不是 `str(device)`：`torch.rand(...).to('cuda')` 建出来的张量，
    # `str(device)` 是 `'cuda:0'` 而不是 `'cuda'` —— 在 GPU 机上按字符串比会假失败
    # （曾经就这样：本机 CPU 全绿，GPU 机报 'cuda:0' != 'cuda'）。
    _eq(n._build_bases(2, 1, 8, 4).device.type, "meta")   # 跟随输入，而不是看 cuda
    _eq(NMF2D()._build_bases(2, 1, 8, 4).device.type,
        "cuda" if torch.cuda.is_available() else "cpu")   # 没走 forward：保持原作者行为

    # 端到端：假装有 GPU。若补丁失效，这里会去 .to('cuda') 然后抛异常。
    old_avail, old_net = torch.cuda.is_available, None
    torch.cuda.is_available = lambda: True
    try:
        net = hb.HamBurger(64)
        with torch.no_grad():
            y = net(torch.randn(2, 64, 8, 8))
        _eq(tuple(y.shape), (2, 64, 8, 8))
        _eq(y.device.type, "cpu")
    finally:
        torch.cuda.is_available = old_avail


@test
def test_remove_ham_keeps_keys_and_params():
    """去掉 NMF Hamburger 后 state_dict 键、顺序、参数量必须一字不差。

    这是"能拆"的前提：`NMF2D` 有 0 个可学习参数、0 个 buffer（`rand_init=True`
    时 `self.bases` 那个 buffer 根本不注册），所以 `HamBurger` 只有 5 个键。
    只要键集合不变，历史上带 ham 训出来的 ckpt 就能 `strict=True` 直接加载。
    """
    a = origapi.build_model(use_ham=True, head="legacy")
    b = origapi.build_model(use_ham=False, head="legacy")
    _eq(list(a.state_dict().keys()), list(b.state_dict().keys()))     # 顺序也一致
    _eq(sum(p.numel() for p in a.parameters()),
        sum(p.numel() for p in b.parameters()))

    hb = __import__("network.hamburger", fromlist=["HamBurger"])
    ham_a = [m for m in a.modules() if isinstance(m, hb.HamBurger)]
    ham_b = [m for m in b.modules() if isinstance(m, hb.HamBurger)]
    _eq(len(ham_a), 1)
    _eq(len(ham_b), 1)
    assert isinstance(ham_a[0].ham, hb.NMF2D), "use_ham=True 时 ham 应是 NMF2D"
    assert isinstance(ham_b[0].ham, torch.nn.Identity), "use_ham=False 时 ham 应是 Identity"
    # bread/cheese 这些**有参数**的部分必须原样留着（被去掉的只是那段随机重构）
    _eq(len(list(ham_b[0].state_dict().keys())), 5)


@test
def test_no_ham_forward_is_deterministic():
    """关掉 ham 之后前向必须**稳定到 float 噪声量级**（≤1e-5），开着时差 4 个量级。

    这是换数据集的直接原因之一：原实现 eval 也重抽 bases（无 `self.training`
    保护），池化 IoU 在 0.0649 上下漂 ±1e-3，任何小改进都量不出来。

    为什么门槛是 1e-5 而不是 0（实测，不是放宽凑数）：
    `network/convnext.py:84 BayarConv2d.bayarConstraint()` 也在前向里
    `self.kernel.data = self.kernel / column_sum` —— 原地改写参数。它是**归一化**，
    做一次就幂等，所以只漂 float32 eps（实测：前向 1/2/5/10/50 次后输出变化
    恒为 0~1.8e-6，**不累积**）。而 ham 是每次重抽随机基，量级 3.8e-2。
    两者相差 4 个数量级，判据取 1e-5 足以区分，也不会被 bayar 卡的 float 细节误伤。
    单线程测（多线程下 bayar 的 `sum(0)` 归约顺序会让它飘到 2e-5，那是对比噪声）。
    """
    torch.manual_seed(0)
    x = torch.randn(1, 3, 64, 64)
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _det_core(x)
    finally:
        torch.set_num_threads(n_threads)


def _det_core(x):
    def _out(m):
        o = m(x)
        if isinstance(o, (list, tuple)):
            o = o[0]
        return o

    off = origapi.build_model(use_ham=False, head="legacy").eval()
    with torch.no_grad():
        d_off = float((_out(off) - _out(off)).abs().max())
    assert d_off < 1e-5, "无 ham 也复现不了？实测应在 1e-6 量级，现在 %.3e" % d_off

    on = origapi.build_model(use_ham=True, head="legacy").eval()
    with torch.no_grad():
        d_on = float((_out(on) - _out(on)).abs().max())
    assert d_on > 1e-3, "开着 ham 却几乎复现（%.3e）？说明 rand_init 分支没走到" % d_on
    assert d_on > 10 * d_off, "ham 的不确定性应远大于 bayar 的 float 漂移"


@test
def test_config_switch_drives_model():
    """`model.use_ham` 要在**加载配置时**落进运行态，否则评估工具会用错结构。

    坑在于：这个开关影响的是"建模型"，不属于数据管线。任何一个工具忘了读 cfg，
    就会拿"有 ham 的模型"去评估"无 ham 训出来的权重"——数字全废且不报错。
    所以开关在 `C.load_config()` 里统一设置，`build_model()` 每次来问。
    """
    _eq(C.DEFAULTS["model"]["use_ham"], True)          # 默认保持原网络
    import tempfile
    old = C.use_ham()
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False,
                                         encoding="utf-8") as f:
            f.write("model:\n  use_ham: false\n")
            p = f.name
        cfg = C.load_config(p)
        _eq(bool(C.get(cfg, "model.use_ham")), False)
        _eq(C.use_ham(), False)                        # 已同步到运行态
        _eq(origapi.build_model()._fed_use_ham, False)  # 不传参也建对结构

        cfg2 = C.load_config(None)                     # 回到默认配置
        _eq(C.use_ham(), True)
        _eq(origapi.build_model()._fed_use_ham, True)
    finally:
        C.set_use_ham(old)
        if os.path.isfile(locals().get("p", "")):
            os.unlink(p)


@test
def test_unet_head_only_swaps_decoder():
    """`head="unet"` 只换解码头，**编码器与 ΔW 注入面必须一字不动**。

    这是联邦能不能继续用的前提：`delta.stages:[1,2]` 按"stage1/2 的通道级 ΔW"
    取张量并注入，编码器的键名/形状一变，历史 ΔW 与准入集全部失效。
    所以这里钉三件事：
      1) 新头的键集合 ⊂ 旧头的键集合之外**只多出 head_unet.***（编码器键完全相同）；
      2) 旧头专属模块（decoder/fusion_block/p_layer/d_layer/sobel/cls_conv）在新头里不存在；
      3) 参数总量显著下降（43M 的头换成 0.7M），前向/反传仍通。
    """
    import torch as _t
    legacy = origapi.build_model(use_ham=False, head="legacy")
    unet = origapi.build_model(use_ham=False, head="unet")

    old_keys = set(legacy.state_dict())
    new_keys = set(unet.state_dict())
    forward_only = {k for k in new_keys if k.startswith("head_unet.")}
    _eq(new_keys - forward_only, old_keys - {
        k for k in old_keys
        if k.startswith(("decoder.", "fusion_block.", "cls_conv.", "p_layer", "d_layer",
                         "sobel", "attn_block", "compress_up_block", "compress_hier_feat"))
    }, "编码器键集合被改了 —— ΔW 注入面会失效")

    for name in ("decoder", "fusion_block", "cls_conv", "p_layer2", "d_layer1", "sobel1"):
        assert not hasattr(unet, name), "head=unet 不该建旧头模块 %s" % name
    assert hasattr(unet, "head_unet"), "head=unet 缺 head_unet"

    n_old = sum(p.numel() for p in legacy.parameters())
    n_new = sum(p.numel() for p in unet.parameters())
    assert n_new < 0.5 * n_old, "新头应当明显更小：%.1fM vs %.1fM" % (n_new / 1e6, n_old / 1e6)

    unet.train()
    x = _t.randn(1, 3, 96, 96)                          # 96 不是 32 的倍数也能跑
    y = unet(x)
    _eq(tuple(y.shape), (1, 1, 96, 96))
    y.mean().backward()
    head_grad = [p for p in unet.head_unet.parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    assert len(head_grad) > 0.9 * len(list(unet.head_unet.parameters())), "解码头没拿到梯度"
    # 编码器也要被训到（不是只训头）
    enc_grad = sum(1 for p in unet.i_net.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    assert enc_grad > 0.9 * len(list(unet.i_net.parameters())), "编码器没拿到梯度"


@test
def test_old_ckpt_loads_into_no_ham():
    """带 ham 训出来的真实权重，必须能 strict 加载进无 ham 结构。

    只证明"键兼容 + 数值能对上"，**不证明结果可比**：forward 少了一次全局低秩
    重构，同一权重两种结构的输出本来就不同，跨结构比数必须重训。
    """
    root = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.join(root, "runs_fed", "casia2_full_v6", "pretrain.pth"),
             os.path.join(root, "runs_fed", "smoke", "global.pth"),
             os.path.join(root, "runs_fed", "smoke", "pretrain.pth")]
    p = next((c for c in cands if os.path.isfile(c)), None)
    if p is None:
        return
    m = origapi.build_model(use_ham=False, head="legacy")
    obj = torch.load(p, map_location="cpu", weights_only=False)
    sd = obj.get("model", obj.get("state_dict", obj)) if isinstance(obj, dict) else obj
    sd = origapi.strip_prefix(sd)
    m.load_state_dict(sd, strict=True)                 # 多一个/少一个键都会抛
    _eq(m.decoder.ham_attn.lower_bread[0].weight.shape,
        torch.Size([336, 336, 1, 1]))


@test
def test_mask_scale_normalization():
    """0/1 与 1-bit 掩膜必须归一化到 0/255。

    `load_tdata.generate_4masks` 是 `/255` 再 `>0.5` 判正，只认 0~255。
    若直接把 0/1 掩膜喂进去，整张图会被判成"处处无篡改"：训练照跑、loss 照降、
    下游 pred_frac 恒 0 —— 与"掩膜文件本身全黑"外观完全一样，但修法天差地别。
    """
    import numpy as np
    z = np.zeros((4, 4), dtype=np.uint8)
    z[0, :] = 1
    out = Da.mask_to_255(z)
    _eq(int(out.max()), 255)
    _eq(float((out > 127).mean()), 0.25)          # 与原 0/255 掩膜同口径

    bool_mask = np.zeros((4, 4), dtype=bool)      # PIL mode='1' → imageio 读成 bool
    bool_mask[0, :] = True
    _eq(int(Da.mask_to_255(bool_mask).max()), 255)

    _eq(int(Da.mask_to_255(np.zeros((4, 4), np.uint8)).max()), 0)   # 全黑仍是全黑
    full = np.full((4, 4), 255, np.uint8)                            # 0/255 原样返回
    _eq(int(Da.mask_to_255(full).min()), 255)


@test
def test_mask_lookup_robustness():
    """掩膜命名/通道的两类"看起来像全黑"的坑。

    1. 同一份数据被转成 `.jpeg`/`.png` 后，`_MASK_SUFFIX` 里的后缀对不上，
       `_mask_name` 返回 None → `inspect_masks` 报 `gt_frac_mean=0.0`，
       与"掩膜文件全黑"完全同形。必须靠 `_guess_mask` 兜底。
    2. 彩色掩膜（如绿色 `(0,255,0)`）若只取通道 0，会整张读成 0。
    """
    import tempfile
    import numpy as np
    from PIL import Image

    d = tempfile.mkdtemp(prefix="fedmask_")
    os.makedirs(os.path.join(d, "fake"))
    os.makedirs(os.path.join(d, "mask"))
    a = np.zeros((8, 8, 3), np.uint8)
    a[:4, :] = (0, 255, 0)                       # 绿色前景
    Image.fromarray(a, "RGB").save(os.path.join(d, "mask", "x_gt.png"))
    Image.fromarray(np.full((8, 8, 3), 200, np.uint8), "RGB").save(
        os.path.join(d, "fake", "x.jpeg"))
    print("x.jpeg", file=open(os.path.join(d, "fake.txt"), "w"))

    pairs, st = Da.scan_domain(d, "", "casia")
    _eq(len(pairs), 1)
    _eq(int(st["n_missing_mask"]), 0)            # .jpeg 不在规则表里也要配上
    _eq(os.path.basename(pairs[0][1]), "x_gt.png")
    _eq(float(Da.inspect_masks(pairs)["gt_frac_mean"]), 0.5)   # 绿色读到 0.5，不是 0

    # 缺掩膜的样本必须被剔除：当空掩膜训练等于教模型"这张图没有篡改"
    Image.fromarray(np.full((8, 8, 3), 180, np.uint8), "RGB").save(
        os.path.join(d, "fake", "y.jpeg"))
    open(os.path.join(d, "fake.txt"), "w").write("x.jpeg\ny.jpeg\n")
    pairs2, st2 = Da.scan_domain(d, "", "casia")
    _eq(len(pairs2), 1, "缺掩膜样本应被剔除")
    _eq(int(st2["n_missing_mask"]), 1)
    _eq(st2["missing_examples"], ["y.jpeg"])
    pairs3, _ = Da.scan_domain(d, "", "casia", keep_missing=True)
    _eq(len(pairs3), 2, "keep_missing=True 应保留")

    # RGBA 的 alpha 常是 255：取全局 max 会把整张变全白，这里必须仍是 0.5
    b = np.zeros((4, 4, 4), np.uint8)
    b[:2, :, 0] = 255
    b[:, :, 3] = 255
    Image.fromarray(b, "RGBA").save(os.path.join(d, "rgba.png"))
    _eq(float((Da.read_mask(os.path.join(d, "rgba.png")) > 127).mean()), 0.5)


@test
def test_scan_layout_structure():
    """GPU 机 `data_dir` 的六种真实目录形态，一个一个验。

    这六条对应 `data_dir/` 下实际存在的结构（都是"分目录 + 同 stem"），
    任何一条挂了都意味着某条业务线一条样本都扫不到：
      CASIA2   { fake/, mask/(<stem>_gt.png), Authentic/ }
      Coverage { fake/(13t.tif 篡改 + 13.tif 原图), mask/(13forged.tif) }
      IMD2020  { temper/, mask/(<stem>_mask.png) }，`<stem>_orig` 是原图
      AutoSplice { fake|Forged_JPEG*/ 同 stem 多份, Mask/, Authentic/, Caption/ }
      扁平形态  { 图与掩膜同目录，掩膜 `<stem>_mask.png` }
    """
    import tempfile
    import numpy as np
    from PIL import Image

    def save(p, color, size=(8, 8)):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        a = np.zeros((size[1], size[0], 3), np.uint8)
        a[: size[1] // 2, :] = color          # 上半部分为白 → 白区占比 0.5
        Image.fromarray(a, "RGB").save(p)

    # ---- ① CASIA2：fake/ + mask/ + Authentic/（目录名大写也要能认）
    d = tempfile.mkdtemp(prefix="fedcas2_")
    save(os.path.join(d, "fake", "Tp_a.tif"), (200, 200, 200))
    save(os.path.join(d, "mask", "Tp_a_gt.png"), (255, 255, 255))
    save(os.path.join(d, "Authentic", "39436.jpg"), (120, 120, 120))
    pairs, st = Da.scan_domain(d, "CASIA2", "casia2", ddir=d)
    _eq(len(pairs), 2, "CASIA2：1 篡改 + 1 真图")
    _eq(int(st["n_missing_mask"]), 0)
    _eq(int(st["n_auth"]), 1, "Authentic/ 应被当真图")
    _eq(os.path.basename([m for _i, m in pairs if m][0]), "Tp_a_gt.png")

    # ---- ② Coverage：13t.tif 是篡改图，13.tif 是它的原图；掩膜 13forged.tif
    d = tempfile.mkdtemp(prefix="fedcov_")
    save(os.path.join(d, "fake", "13t.tif"), (200, 200, 200))
    save(os.path.join(d, "fake", "13.tif"), (180, 180, 180))
    save(os.path.join(d, "mask", "13forged.tif"), (255, 255, 255))
    pairs, st = Da.scan_domain(d, "Coverage", "coverage", ddir=d)
    _eq(len([1 for _i, m in pairs if m]), 1, "Coverage：只有 13t 该配掩膜")
    _eq(os.path.basename([m for _i, m in pairs if m][0]), "13forged.tif")
    _eq(int(st["n_orig"]), 1, "13.tif 应识别为原图（不是缺掩膜）")
    _eq(int(st["n_missing_mask"]), 0, "原图不能算缺掩膜")

    # ---- ③ IMD2020：temper/ + mask/，`_orig` 是原图
    d = tempfile.mkdtemp(prefix="fedimd_")
    save(os.path.join(d, "temper", "c8zy_0.jpg"), (200, 200, 200))
    save(os.path.join(d, "temper", "c8zy_0_orig.jpg"), (150, 150, 150))
    save(os.path.join(d, "mask", "c8zy_0_mask.png"), (255, 255, 255))
    pairs, st = Da.scan_domain(d, "IMD2020", "imd2020", ddir=d)
    _eq(len(pairs), 2, "IMD2020：1 篡改 + 1 原图")
    _eq(int(st["n_missing_mask"]), 0)
    _eq(int(st["n_orig"]), 1)
    _eq(float(Da.inspect_masks(pairs)["gt_frac_mean"]), 0.5)

    # ---- ④ AutoSplice：同 stem 出现在 Forged_JPEG90/75 里只算一次；
    #      Mask/（大写）里的掩膜要配上；Caption/ 不是图；Authentic/ 是真图
    d = tempfile.mkdtemp(prefix="fedas_")
    save(os.path.join(d, "fake", "1.jpg"), (200, 200, 200))
    save(os.path.join(d, "Forged_JPEG90", "1.jpg"), (199, 199, 199))
    save(os.path.join(d, "Forged_JPEG75", "1.jpg"), (198, 198, 198))
    save(os.path.join(d, "Forged_JPEG75", "2.jpg"), (197, 197, 197))   # 只在 75 里有
    save(os.path.join(d, "Mask", "1_mask.png"), (255, 255, 255))
    save(os.path.join(d, "Mask", "2_mask.png"), (255, 255, 255))
    save(os.path.join(d, "Authentic", "9.jpg"), (120, 120, 120))
    os.makedirs(os.path.join(d, "Caption"), exist_ok=True)
    open(os.path.join(d, "Caption", "1.json"), "w").write("{}")
    pairs, st = Da.scan_domain(d, "AutoSplice", "autosplice", ddir=d)
    _eq(len([1 for _i, m in pairs if m]), 2, "AutoSplice：两个 stem 各配一次")
    _eq(int(st["n_dup"]), 2, "同一 stem 的另外两份应被去重")
    _eq(int(st["n_auth"]), 1)
    _eq(int(st["n_missing_mask"]), 0)
    assert all("Mask/" in m.replace("\\", "/") for _i, m in pairs if m), "掩膜应来自 Mask/"

    # ---- ⑤ 扁平形态（老 IMD2020）：图与掩膜同目录
    d = tempfile.mkdtemp(prefix="fedflat_")
    save(os.path.join(d, "abc123", "k1_0.jpg"), (200, 200, 200))
    save(os.path.join(d, "abc123", "k1_0_mask.png"), (255, 255, 255))
    save(os.path.join(d, "abc123", "k2_0.jpg"), (180, 180, 180))       # 有图无掩膜
    save(os.path.join(d, "abc123", "abc123_orig.jpg"), (150, 150, 150))
    save(os.path.join(d, "abc123", "orphan_mask.png"), (255, 255, 255))
    pairs, st = Da.scan_domain(d, "", "imd2020", ddir=d)
    _eq(len([1 for _i, m in pairs if m]), 1, "扁平形态：只有 k1 该成对")
    _eq(int(st["n_missing_mask"]), 1, "k2 有图无掩膜应计入")
    _eq(int(st["n_orig"]), 1, "orig 底图应单独计数")
    pairs2, _ = Da.scan_domain(d, "", "imd2020", ddir=d, keep_missing=True)
    _eq(len([1 for _i, m in pairs2 if m]), 1)

    # ---- ⑥ 纯真图源：掩膜文件不能被当成真图读进模型
    d = tempfile.mkdtemp(prefix="fedmaskonly_")
    save(os.path.join(d, "q_mask.png"), (255, 255, 255))
    save(os.path.join(d, "q_img.png"), (200, 200, 200))
    pairs, _ = Da.scan_domain(d, "", "authentic", ddir=d)
    _eq(len(pairs), 1, "掩膜文件不能被 authentic 当成真图")
    _eq(os.path.basename(pairs[0][0]), "q_img.png")


@test
def test_manifest_vs_layout():
    """有清单按清单读、没清单按目录结构读，**全程只读不落盘**。

    为什么要这个：GPU 机 `data_dir` 里 columbia/Coverage/DSO/CASIA2/NIST16 带清单
    （作者手写、精确），IMD2020/AutoSplice 没有。两种读法如果各走各的，同一份数据
    会得到不同的样本集，"有清单/没清单"的两次实验就没法对齐。

    三条必须守住：
    ① 有清单 → 用清单；② 没清单 → 结构扫；③ 两种读法在**同一份数据**上结果一致
    （含真图：`Authentic/`、`_orig`、COVERAGE 原图不能因为走清单而丢）。
    另外：扫描过程绝不能在数据集目录里新建/修改任何文件（用户明确要求不生成 txt）。
    """
    import tempfile
    import numpy as np
    from PIL import Image

    def save(p, frac=0.3):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        a = np.zeros((32, 32, 3), np.uint8)
        a[: int(32 * frac), :] = 255
        Image.fromarray(a, "RGB").save(p)

    def snapshot(d):
        out = {}
        for cur, _sub, files in os.walk(d):
            for fn in files:
                p = os.path.join(cur, fn)
                out[os.path.relpath(p, d)] = os.path.getsize(p)
        return out

    # ① columbia：有单列清单 → 只按清单里的 3 条读，多出来的图（c9）不该进来
    d = tempfile.mkdtemp(prefix="fedman_")
    for i in range(4):
        save(os.path.join(d, "fake", "c%d.tif" % i), 0.0)
        save(os.path.join(d, "mask", "c%d_gt.png" % i))
    open(os.path.join(d, "fake.txt"), "w").write("c0.tif\nc1.tif\nc2.tif\n")
    snap = snapshot(d)
    p1, st1 = Da.scan_domain(d, "columbia", "columbia", ddir=d)
    _eq(len(p1), 3, "有清单时只读清单里列的样本")
    _eq(st1.get("list"), "fake.txt")
    _eq(snapshot(d), snap, "读清单不能改动数据集目录")

    # ② 删掉清单 → 按结构读，4 条全进来（两种读法的差就是清单本身）
    os.remove(os.path.join(d, "fake.txt"))
    snap2 = snapshot(d)
    p2, st2 = Da.scan_domain(d, "columbia", "columbia", ddir=d)
    _eq(len(p2), 4)
    _eq(st2.get("list"), "layout")
    _eq(snapshot(d), snap2, "按结构读也不能往目录里写文件（不生成 fake.txt）")
    assert not os.path.isfile(os.path.join(d, "fake.txt")), "不该自动生成清单"

    # ③ IMD2020：两种读法样本集必须一致，`_orig` 原图不能丢
    d2 = tempfile.mkdtemp(prefix="fedman2_")
    for i in range(3):
        save(os.path.join(d2, "temper", "t%d.jpg" % i), 0.0)
        save(os.path.join(d2, "mask", "t%d_mask.png" % i))
        save(os.path.join(d2, "temper", "t%d_orig.jpg" % i), 0.0)
    q1, _s1 = Da.scan_domain(d2, "IMD2020", "imd2020", ddir=d2)
    _eq(len(q1), 6, "3 篡改 + 3 原图")
    open(os.path.join(d2, "fake.txt"), "w").write(
        "t0.jpg mask/t0_mask.png\nt1.jpg mask/t1_mask.png\nt2.jpg mask/t2_mask.png\n")
    q2, _s2 = Da.scan_domain(d2, "IMD2020", "imd2020", ddir=d2)
    _eq(sorted(q1), sorted(q2), "_orig 原图不能因为改走清单而丢掉")


@test
def test_auc_shift_invariance():
    """`img_auc_soft` 对"整体抬升概率"完全不变——这是它能当准入判据的唯一理由。

    `bce` / `bce_bal` 在 p<0.5 的退化区都会奖励"把整幅输出抬高一点"，
    一份只改输出层 bias 的载荷就能骗到正 gain。AUC 只看排序，单调变换不改变它，
    所以常数输出时它精确等于 0.5。哪天有人把 SIGMOID 或翻转逻辑改坏，这一项会先红。
    """
    import math
    import torch
    from fed import metrics as M

    class Const(torch.nn.Module):
        def __init__(self, c):
            super().__init__()
            self.z = math.log(c / (1 - c))

        def forward(self, x):
            return torch.full((x.shape[0], x.shape[-2], x.shape[-1]), self.z)

    class DS(torch.utils.data.Dataset):
        def __init__(self, n=8):
            g = torch.zeros(16, 16)
            g[4:12, 4:12] = 1.0
            self.g, self.n = g, n

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return torch.randn(3, 16, 16), [self.g] * 4, 1

    prev = None
    for c in (0.30, 0.47, 0.60):
        m = M.evaluate(Const(c), DS(), device="cpu", batch_size=4)
        _eq(bool(m["degenerate"]), c != 0.47 or True)      # 只确保字段存在
        assert abs(float(m["img_auc_soft"]) - 0.5) < 1e-9, \
            "常数输出 p=%.2f 的 soft AUC 应精确为 0.5，实际 %r" % (c, m["img_auc_soft"])
        assert 0.0 <= float(m["soft_dice"]) <= 1.0
        prev = m
    # 反向：软 Dice 确实随"抬概率"上升（所以它不是平移不变的，只能算次优判据）
    lo = M.evaluate(Const(0.30), DS(), device="cpu")["soft_dice"]
    hi = M.evaluate(Const(0.60), DS(), device="cpu")["soft_dice"]
    assert hi > lo, "soft_dice 在抬概率时应上升：%.4f vs %.4f" % (lo, hi)


@test
def test_admit_table_loss_wording():
    """准入表必须把 `-bce` 还原成 bce，否则读表的人一定会认为符号写反。

    对应一次真实答疑：表里 `-0.684241 → -0.682943`、`gain +0.001298`，
    数字看着变小、gain 却是正的，第一反应就是"数据写反了"。
    """
    from fed.admit import admit_table
    tau = 0.001492
    recs = [{"client": "columbia", "gain": 0.001298, "score_base": -0.684241,
             "score_after": -0.682943, "n_bytes": 4865392, "accepted": False,
             "thresh": tau, "reason": "gain 0.001298 < 门槛 0.001492"},
            {"client": "NIST16", "gain": 0.006665, "score_base": -0.726859,
             "score_after": -0.720194, "n_bytes": 4865392, "accepted": True,
             "thresh": tau, "reason": "收"}]
    loss_txt = "\n".join(admit_table(recs, metric="bce_bal"))
    assert "Δloss↓" in loss_txt and "基线bce" in loss_txt, loss_txt
    assert "0.684241" in loss_txt and "-0.684241" not in loss_txt, \
        "损失口径下不应再出现负号：%s" % loss_txt
    assert "0.001298" in loss_txt       # Δloss 与 gain 等值

    score_txt = "\n".join(admit_table(recs, metric="miou"))
    assert "Δ分↑" in score_txt and "-0.684241" in score_txt, \
        "越大越好的判据要保持原样：%s" % score_txt


@test
def test_report_rounds_shrinkage():
    """固定 τ 的"参与方名单收缩"必须能从 summary.json 一键摊出来。

    方案 B 的结论就是这条曲线（gain 逐轮衰减、τ 不变 ⇒ 参与方只减不增），
    没有工具就只能人肉翻 8 轮日志。
    """
    import contextlib
    import io
    import json
    import tempfile

    from fed_tools.report_rounds import main as report_main

    tau = 0.001492
    base = {"NIST16": 0.006665, "columbia": 0.001298, "Coverage": 0.000204}
    rounds = []
    for rd, k in enumerate([1.0, 0.8, 0.6, 0.45], start=1):
        recs = []
        for c, g0 in base.items():
            g = g0 * k
            recs.append({"client": c, "ok": True, "gain": g, "score_base": -0.68,
                         "score_after": -0.68 + g, "residual": 1e-13, "problems": [],
                         "accepted": g >= tau, "thresh": tau,
                         "reason": "收" if g >= tau else "拒", "n_bytes": 4865392})
        rounds.append({"round": rd, "sync": True, "g_epoch": rd, "score_base": {},
                       "n_accepted": sum(1 for r in recs if r["accepted"]),
                       "n_clients": len(recs), "payload_mb": 14.0, "records": recs})
    d = tempfile.mkdtemp()
    path = os.path.join(d, "summary.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"federated": {"rounds": rounds, "config": {"tau": tau}}}, fh)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = report_main(["--summary", path, "--csv"])
    out = buf.getvalue()
    _eq(rc, 0, "报告工具返回码")
    assert "逐轮参与方名单" in out and "方案 B 结论要点" in out, out[:400]
    assert ("收 %5.2f×" % (0.006665 / tau)) in out, "首轮 NIST16 应被收：%s" % out[:600]
    assert "拒  0.87×" in out, "首轮 columbia 应被拒：%s" % out[:600]
    assert os.path.exists(os.path.join(d, "report_admit.csv")), "CSV 未导出"


@test
def test_resume_keeps_prev_rounds():
    """`--resume` 不能把已完成轮次的准入记录抹掉。

    2026-11-30 的正式实验吃了这一刀：从第 5 轮续跑，`summary["federated"]` 被整体
    覆盖成只剩 5~8 轮，第 1~4 轮的参与名单永久丢失，参与矩阵只能画一半。
    """
    from fed_train import merge_prev_rounds

    prev = {"rounds": [{"round": 3, "n_accepted": 2},
                       {"round": 1, "n_accepted": 3},
                       {"round": 2, "n_accepted": 2},
                       {"round": 5, "n_accepted": 2}]}
    got = merge_prev_rounds(prev, 5)
    _eq([r["round"] for r in got], [1, 2, 3], "应接回 1~3 轮并按时序排好，且不重复接第 5 轮")
    _eq([r["n_accepted"] for r in got], [3, 2, 2], "记录内容必须原样保留")
    _eq(merge_prev_rounds(prev, 1), [], "全新跑（start_rd=1）不应接任何旧轮")
    _eq(merge_prev_rounds(None, 5), [], "没有旧 summary 时不能崩")
    _eq(merge_prev_rounds({"rounds": [{"round": "x"}]}, 5), [], "脏数据要跳过而不是抛错")


@test
def test_online_tau_contract():
    """方案 A 的在线重标：对照份数、τ = mult×max|gain|、floor、兜底、回滚。

    这条守的是"重标本身不能悄悄失效"：
      * 对照载荷被静默丢弃 → 量到的 max 变小 → τ 偏低 → 误收；
      * 试注入后没回滚 → 下一份对照是在污染过的模型上量的 → 噪声底虚高。
    """
    from fed.admit import DeltaAdmitter
    from fed.recal import online_tau

    net = origapi.build_model()
    cm = D.build_channel_map(net, stages=[1, 2])
    base = {k: v.clone() for k, v in net.state_dict().items()}
    with torch.no_grad():
        for e in cm.entries:
            dict(net.named_parameters())[e.name].add_(0.01)
    pl = D.build_payload(net, base, cm, rho=0.2, dtype="fp32")
    net.load_state_dict(base)

    ref = base["i_net.stages.1.0.dwconv.weight"]

    def sc():
        p = dict(net.named_parameters())["i_net.stages.1.0.dwconv.weight"]
        return float((p - ref).abs().mean())

    ad = DeltaAdmitter(net, None, alpha=0.5, cmap=cm, verbose=False)
    items = [("a", {"admit": None}, pl), ("b", {"admit": None}, pl)]
    det = online_tau(ad, items, {"a": 0.0, "b": 0.0}, lambda dd: sc,
                     draws=4, mult=1.25, seed=1, fallback=9.9, verbose=False)
    _eq(det["n_draws"], 8, "2 客户端 × draws=4 应量到 8 份对照（一份都不许丢）")
    assert abs(det["tau"] - 1.25 * det["noise_max"]) < 1e-12, "τ 必须严格等于 mult×噪声max"
    _eq(sorted(det["per_dom"]), ["a", "b"], "逐域噪声都要记下来")
    assert not det["fallback_used"] and det["tau"] < 9.9, "有对照数据时不该退回兜底"
    for k, v in base.items():
        assert torch.equal(net.state_dict()[k], v), "重标过程必须回滚干净：%s" % k

    det2 = online_tau(ad, items, {"a": 0.0, "b": 0.0}, lambda dd: sc, draws=2, mult=1.25,
                      seed=2, floor=5.0, fallback=0.0, verbose=False)
    _eq(det2["tau"], 5.0, "floor 应压住噪声底")

    det3 = online_tau(ad, items, {}, lambda dd: sc, draws=2, fallback=7.7, verbose=False)
    assert det3["fallback_used"] and det3["tau"] == 7.7, "没有基线分时必须退兜底"


@test
def test_recal_thr_hist_matches_meter():
    """阈值工具的直方图口径必须与训练时的 `BinaryMeter` 同源。

    这条是"能不能信"的底线：如果 t=0.5 处两个实现差出 1e-3 以上，那工具报的
    "注入前后 Δ"里就混着口径差，整张表作废。分箱量化只允许 ≤1e-4 的偏差。
    """
    import numpy as np
    import torch

    from fed.metrics import BinaryMeter
    from fed_tools.recal_thr import BINS, at

    rng = np.random.RandomState(0)
    logits = torch.tensor(rng.randn(6, 1, 96, 96).astype(np.float32) * 2.0)
    gt = torch.zeros(6, 1, 96, 96)
    for i in range(6):
        y, x = rng.randint(10, 40), rng.randint(10, 50)
        gt[i, 0, y:y + 40, x:x + 40] = 1

    m = BinaryMeter()
    m.update(logits, gt)
    ref = m.compute()

    prob = torch.sigmoid(logits).reshape(-1)
    idx = (prob * BINS).clamp_(0, BINS).long().numpy()
    g = (gt > 0.5).reshape(-1).numpy()
    pos = np.bincount(idx[g], minlength=BINS + 1)
    neg = np.bincount(idx[~g], minlength=BINS + 1)
    cur = at(pos, neg, 0.5)
    for k in ("miou", "acc", "f1", "pred_frac"):
        assert abs(cur[k] - ref[k]) < 5e-4, "%s 与 BinaryMeter 差 %.2e" % (k, abs(cur[k] - ref[k]))
    # 单调性：阈值升高 → 预测正例只会减少
    pf = [at(pos, neg, t)["pred_frac"] for t in (0.1, 0.3, 0.5, 0.7, 0.9)]
    assert all(pf[i] > pf[i + 1] for i in range(len(pf) - 1)), pf


@test
def test_recal_thr_pick_and_grid():
    """阈值挑选：峰值并列时取离 0.5 最近的；网格解析要能吃两种写法。"""
    import numpy as np

    from fed_tools.recal_thr import _ms, parse_grid, pick

    g = parse_grid("0.4:0.6:0.1")
    assert list(np.round(g, 6)) == [0.4, 0.5, 0.6], g
    assert list(np.round(parse_grid("0.2,0.5,0.8"), 6)) == [0.2, 0.5, 0.8]

    # 曲线在 0.45 与 0.55 处并列最高（对称平台）→ 必须选 0.55? 不，取离 0.5 最近的是 0.45
    t = np.array([0.35, 0.45, 0.55, 0.65])
    miou = np.array([0.40, 0.50, 0.50, 0.42])
    assert abs(pick({"t": t, "miou": miou})[0] - 0.45) < 1e-9, "并列时应取离 0.5 更近的一侧"
    assert abs(pick({"t": t, "miou": miou})[1] - 0.50) < 1e-12

    v, s = _ms([0.4, 0.6])
    assert abs(v - 0.5) < 1e-12 and abs(s - 0.1414) < 1e-3, (v, s)
    v1, s1 = _ms([0.72])
    assert v1 == 0.72 and s1 == 0.0, "单次重复时 σ 记 0"


@test
def test_viz_heatmap_iou_and_rank():
    """热力图工具的取图口径：IoU 的定义、全背景样本必须排除、挑图排序键。

    这三条错了不会报错，只会**安静地挑错图**——比如把全背景样本算成 IoU=0 混进榜，
    top10 里就会塞满"本来就没篡改区"的图，看起来像模型什么都没检测出来。
    """
    import numpy as np

    from fed_tools.viz_heatmap import _iou, _sanitize, rank_score

    g = np.zeros((8, 8), np.float32)
    g[2:5, 2:5] = 1.0                       # 9 个前景像素
    iou, pf, gf = _iou(g.copy(), g, 0.5)
    _eq(round(iou, 6), 1.0, "完美预测的 IoU")
    _eq(round(gf, 6), 9 / 64.0, "前景占比")
    _eq(round(pf, 6), 9 / 64.0, "预测占比")

    iou2, _, _ = _iou(np.zeros_like(g), g, 0.5)
    _eq(round(iou2, 6), 0.0, "全不预测时 IoU 必须是 0")

    # 半对：只预测对 4.5 个像素做不到，用 3x2 块 → TP=6, FP=0, FN=3
    p = np.zeros_like(g)
    p[2:4, 2:5] = 1.0
    iou3, _, _ = _iou(p, g, 0.5)
    _eq(round(iou3, 6), round(6 / 9.0, 6), "部分命中的 IoU = TP/(TP+FP+FN)")

    empty = np.zeros((8, 8), np.float32)
    iou4, _, _ = _iou(g.copy(), empty, 0.5)
    assert iou4 != iou4, "gt 全背景时 IoU 必须是 nan（否则真图会混进 ΔIoU 排序）"

    # 排序键：nan 压到最低；三种口径各走各的
    a = {"iou_before": 0.10, "iou_after": 0.30}
    b = {"iou_before": 0.40, "iou_after": 0.45}
    c = {"iou_before": float("nan"), "iou_after": float("nan")}
    recs = [a, b, c]
    order = sorted(recs, key=lambda x: rank_score(x, "delta"), reverse=True)
    assert order[0] is a and order[-1] is c, "delta 口径：ΔIoU 大的在前，nan 垫底"
    _eq(round(rank_score(a, "delta"), 6), 0.2, "ΔIoU")
    order2 = sorted(recs, key=lambda x: rank_score(x, "after"), reverse=True)
    assert order2[0] is b, "after 口径：按注入后绝对值排"

    # 文件名必须安全：样本 stem 里有斜杠会写到别的目录去
    for bad in ("a/b c", "x\\y", "sp ace", ""):
        s = _sanitize(bad)
        assert "/" not in s and "\\" not in s and " " not in s and s, bad


@test
def test_viz_heatmap_model_plan():
    """多模型矩阵的列序 / 口径过滤 / 本地权重发现。

    这三条错了都不会报错，只会**安静地把列排错**：本地模型与服务端互换位置、
    或者某个域因为文件系统遍历顺序不同而排到别处——图上完全看不出来，
    但"本地专家更好还是服务端更好"的结论会被读反。
    """
    import tempfile

    import numpy as np

    from fed_tools.viz_heatmap import _mask_rgba, build_model_plan, discover_locals

    models = [
        {"label": "Before (pretrain)", "kind": "before", "path": "p.pth"},
        {"label": "Local DSO", "kind": "local:DSO", "path": "d.pth"},
        {"label": "Local columbia", "kind": "local:columbia", "path": "c.pth"},
        {"label": "Server (global)", "kind": "after", "path": "g.pth"},
    ]
    own = build_model_plan(models, "columbia", "own")
    _eq([m["label"] for m in own],
        ["Before (pretrain)", "Local columbia", "Server (global)"], "own 口径的列序")
    allp = build_model_plan(models, "columbia", "all")
    _eq([m["label"] for m in allp],
        ["Before (pretrain)", "Local DSO", "Local columbia", "Server (global)"],
        "all 口径：本地全上，before 仍在最前、after 仍在最后")
    _eq(len(build_model_plan([models[0], models[-1]], "DSO", "all")), 2,
        "没有本地权重时只留前后两列")

    # 同一域多份权重取轮次最大；列序按 data.domains 走，而不是文件名排序
    d = tempfile.mkdtemp(prefix="vizm_")
    for n in ("client_DSO_r005.pth", "client_DSO_r040.pth",
              "client_columbia_r040.pth", "notes.txt"):
        open(os.path.join(d, n), "wb").close()
    got = discover_locals(d, "auto", order=["columbia", "DSO"])
    _eq([g["client"] for g in got], ["columbia", "DSO"], "本地模型列序按 domains 走")
    _eq(os.path.basename(got[1]["path"]), "client_DSO_r040.pth", "同域取轮次最大那份")
    _eq(got[1]["round"], 40, "轮次解析")
    _eq(discover_locals(d, "none"), [], "none 不返回任何本地权重")
    one = discover_locals(d, "client_DSO_r005.pth", order=[])
    _eq((one[0]["client"], one[0]["round"]), ("DSO", 5), "显式指定路径也能解析出域与轮次")

    # 掩膜叠加层：只有前景有 alpha；背景必须全透明，否则 imshow 会把整张图染色
    m = np.zeros((6, 6), np.float32)
    m[2:4, 2:4] = 1.0
    rgba = _mask_rgba(m)
    _eq(rgba.shape, (6, 6, 4), "RGBA 形状")
    assert rgba[0, 0, 3] == 0.0 and rgba[2, 2, 3] > 0.0, "背景必须透明、前景必须上色"


@test
def test_viz_heatmap_draw_models():
    """多模型矩阵真的能画出来（2 行 × (2+模型数) 列），且文件非空。

    布局类代码最容易出的错是"某个 axes 被关掉后还去 set_xticks"，在带真实数据的
    一次跑里要等十几分钟才暴露；这里用 48×48 的假样本把绘图路径整条走一遍。
    """
    import tempfile

    import numpy as np

    from fed_tools import viz_heatmap as V

    rng = np.random.RandomState(0)
    img = rng.rand(48, 48, 3).astype(np.float32)
    gt = np.zeros((48, 48), np.float32)
    gt[10:30, 12:34] = 1.0
    prob = np.clip(0.5 * gt + 0.25 * rng.rand(48, 48), 0.0, 1.0).astype(np.float16)
    case = {
        "domain": "columbia", "stem": "demo", "thr": 0.5,
        "img": img.astype(np.float16), "gt": gt.astype(np.float16),
        "models": [
            {"label": "Local columbia", "kind": "local:columbia",
             "prob": prob, "iou": 0.42, "pred_frac": 0.18},
            {"label": "Server (global)", "kind": "after",
             "prob": prob, "iou": 0.51, "pred_frac": 0.22},
        ],
    }
    d = tempfile.mkdtemp(prefix="vizd_")
    p1 = os.path.join(d, "case.png")
    p2 = os.path.join(d, "ov.png")
    assert V.draw_models_case(case, p1, dpi=40), "单张多模型图必须画出来"
    assert V.draw_models_overview([case, dict(case, stem="demo2")], p2, dpi=40), "总览图必须画出来"
    for p in (p1, p2):
        assert os.path.getsize(p) > 1000, "图是空的：%s" % p
    # 只有一列模型（--no-models 的回退路径）也不能崩
    assert V.draw_models_case(dict(case, models=case["models"][-1:]), p1, dpi=30)


# --------------------------------------------------------------- 预训练验证集切分
@test
def test_pretrain_val_split_has_positives():
    """预训练验证集必须同时含篡改图与真图。

    回归的是 mainA 踩过的坑：`scan_domain` 把真图追加在 pairs 末尾，旧代码用
    `pairs[-n_val:]` 切验证集，于是"真图数 ≥ n_val"时切出清一色真图 ——
    `bce_bal` 在那里越低越等于"越不预测篡改"，`select_by=bce_bal` 会选中
    "什么都不输出"的 epoch（mainA 的 best_ep=0，实际只训了 1 个 epoch）。
    """
    # 80 张篡改图（带掩膜）+ 20 张真图（mask=None），顺序与 scan_domain 一致
    pairs = [("fake/f%03d.png" % i, "mask/f%03d_gt.png" % i) for i in range(80)]
    pairs += [("auth/a%03d.png" % i, None) for i in range(20)]

    n_val = 10
    old_va = pairs[-n_val:]                      # 旧行为
    _eq(sum(1 for _i, m in old_va if m), 0, "旧切片应当切出清一色真图（这是 bug 本身）")

    tr, va = Da._pretrain_val_split(pairs, n_val)
    _eq(len(va), n_val, "验证集大小")
    _eq(len(tr), len(pairs) - n_val, "训练集大小")
    n_pos = sum(1 for _i, m in va if m)
    assert n_pos > 0, "验证集里必须有篡改图，否则选模无意义"

    # 不重叠、且并集覆盖全部样本
    _eq(len(set(tr) | set(va)), len(pairs), "train ∪ val 应覆盖全部样本")
    _eq(len(set(tr) & set(va)), 0, "train 与 val 不能有交集")

    # 等距抽样：两类都按比例进验证集（80:20 → 10 张里约 8 张篡改）
    assert 6 <= n_pos <= 9, "等距抽样后篡改图占比应接近总体 80%%，实际 %d/%d" % (n_pos, n_val)

    # n_val 非法/过大时退化为"全训练、空验证"，不能抛异常
    tr2, va2 = Da._pretrain_val_split(pairs, 0)
    _eq((len(tr2), len(va2)), (len(pairs), 0), "n_val=0")
    tr3, va3 = Da._pretrain_val_split(pairs[:5], 99)
    _eq((len(tr3), len(va3)), (5, 0), "n_val 超过样本数")


@test
def test_pretrain_val_split_source_disjoint():
    """`--pretrain-split group`：验证集用到的原图不能出现在训练集里。

    CASIA2 的文件名带原图编号（`Tp_D_CND_M_N_art00076_art00077_10289.tif`），
    一张原图会被拼成多张篡改图。按图等距切分时，同一原图的不同变体会分别落进
    训练侧和验证侧，验证分数被近邻撑高 —— 这是"CASIA 同域轻松 0.9"的主要来源之一，
    所以拿它当"主干是否有效"的体检指标时，必须切干净。
    """
    pairs = []
    for s in range(20):                       # 20 张原图，每张拼成 3 个变体
        for k in range(3):
            nm = "Tp_D_CND_M_N_art%05d_ani%05d_%05d.tif" % (s, (s + 7) % 20, s * 3 + k)
            pairs.append((nm, nm.replace(".tif", "_gt.png")))
    pairs += [("%d.jpg" % (40000 + i), None) for i in range(10)]

    tr_g, va_g = Da._pretrain_val_split(pairs, 15, group=True)
    tr_idx = [pairs.index(p) for p in tr_g]
    va_idx = [pairs.index(p) for p in va_g]
    _eq(len(set(tr_idx) & set(va_idx)), 0, "group 切分后 train 与 val 不能有交集")
    _eq(Da._leak_count(pairs, tr_idx, va_idx), 0,
        "group 切分后验证集的原图不该出现在训练集")
    n_pos = sum(1 for _i, m in va_g if m)
    assert n_pos > 0, "验证集必须有篡改图"
    assert len(va_g) >= 15, "按组抽取会略超 n_val（整组进），不应少于 n_val"

    # 对照：按图等距切分在这种结构下必有泄漏，否则这个用例就白测了
    tr_s, va_s = Da._pretrain_val_split(pairs, 15)
    leak_s = Da._leak_count(pairs, [pairs.index(p) for p in tr_s],
                            [pairs.index(p) for p in va_s])
    assert leak_s > 0, "stride 切分在'一源多变体'结构下应当出现泄漏（用来确认指标有效）"

    # 抽不到源图号的样本要各自成组，不能被并成一组（否则整份数据都进验证集）
    plain = [("fake/f%03d.png" % i, "mask/f%03d_gt.png" % i) for i in range(80)]
    _tr, _va = Da._pretrain_val_split(plain, 8, group=True)
    assert len(_va) <= 20, "无源图号的样本被错误并组，验证集膨胀到 %d 张" % len(_va)


@test
def test_pretrain_val_frac_tradeoff():
    """小验证集 + group：既"源图不相交"又"训练集不掉量"。

    论文侧不想因为体检丢数据，这里把两者的取舍量化掉：group 的验证集越小，
    涉及的源图越少，被剔的训练样本越少。val_frac=0.005 时在 CASIA2 上
    训练集与 stride 的 5% 同量（5064 张），泄漏从 83% 降到 0。

    用例守三件事：
      1. val_frac 真的生效（否则小的那份不会是 4 张而会是 5% 的几十张）；
      2. 干净不白给（泄漏必须仍是 0）；
      3. 数据量真的保住（训练集不少于 stride 5% 那份）。
    """
    pairs = []
    for s in range(200):                      # 200 张原图，每张拼成 4 个变体
        for k in range(4):
            # 用真实 CASIA2 命名（两个 5 位原图编号），否则源图号抽不出来、
            # 每张自成一组，stride 也不会泄漏 —— 这个用例就测不出东西了
            nm = "Tp_D_CND_M_N_art%05d_art%05d_%05d.tif" % (
                s, (s + 7) % 200, 10000 + s * 4 + k)
            pairs.append((nm, nm.replace(".tif", "_gt.png")))
    pairs += [("%d.jpg" % (90000 + i), None) for i in range(30)]
    n = len(pairs)

    n_val_small = max(4, int(0.005 * n))
    tr_g, va_g = Da._pretrain_val_split(pairs, n_val_small, group=True)
    tr_s, va_s = Da._pretrain_val_split(pairs, max(4, int(0.05 * n)), group=False)

    assert len(va_g) <= 2 * n_val_small, \
        "val_frac 未生效：验证集 %d 张，预期约 %d 张" % (len(va_g), n_val_small)
    gi = [pairs.index(p) for p in tr_g]
    vi = [pairs.index(p) for p in va_g]
    _eq(Da._leak_count(pairs, gi, vi), 0, "小验证集也必须源图不相交")
    leak_s = Da._leak_count(pairs, [pairs.index(p) for p in tr_s],
                            [pairs.index(p) for p in va_s])
    assert leak_s > 0, "stride 在这种'一源多变体'结构下应当泄漏（确认这把尺子有效）"
    assert len(tr_g) >= len(tr_s), \
        ("小验证集没能保住数据量：group 训练集 %d 张 < stride 训练集 %d 张"
         % (len(tr_g), len(tr_s)))
    print("    [信息] group %.1f%% → 训练集 %d / 泄漏 0；stride 5%% → 训练集 %d / 泄漏 %d（源 %d）"
          % (100.0 * n_val_small / n, len(tr_g), len(tr_s), leak_s, n))


# --------------------------------------------------------------- 评估时的结构判定
@test
def test_diag_resolve_use_ham():
    """`diag_ckpt` 必须能自己判出该用哪种结构，否则会静默给出废数。

    为什么需要它：`remove_ham()` 只把 `HamBurger.ham` 换成 Identity，
    `ham_attn` 的 lower_bread/cheese/upper_bread 仍是兄弟模块 →
    **两种结构的 state_dict 键完全相同**，错了也能 strict 加载，不报错、只出错数。
    所以只能靠来源判：① `module.` 前缀（原 train.py 产物，必有 ham）
    ② 同目录 summary.json 的 recipe.use_ham ③ 都没有就沿用配置并警告。
    """
    import json as _json
    import tempfile
    from fed_tools.diag_ckpt import _find_use_ham, _resolve_use_ham

    # ② summary 里的 recipe 位置随版本变过（top 里 / pretrain 底下），两种都要找到
    _eq(_find_use_ham({"recipe": {"use_ham": False, "batch_size": 16}}), False)
    _eq(_find_use_ham({"pretrain": {"recipe": {"use_ham": True, "lr_strategy": [1e-5]}}}), True)
    _eq(_find_use_ham({"pretrain": {"history": [1, 2]}, "run": {}}), None)
    # 不能把配置里别的 use_ham 误当 recipe（比如 model 段）
    _eq(_find_use_ham({"model": {"use_ham": True}}), None)

    d = tempfile.mkdtemp()
    ckpt = os.path.join(d, "pretrain.pth")
    open(ckpt, "wb").close()
    # 无线索 → 沿用配置（这是唯一允许"猜"的分支，必须能退化）
    f, why = _resolve_use_ham(ckpt, {}, False, True)
    _eq(f, True)
    assert "沿用配置" in why, why
    # 有 summary → 按 summary（配置说的不算）
    with open(os.path.join(d, "summary.json"), "w", encoding="utf-8") as fp:
        _json.dump({"pretrain": {"recipe": {"use_ham": False, "batch_size": 16}}}, fp)
    f, why = _resolve_use_ham(ckpt, {}, False, True)
    _eq(f, False)
    assert "summary.json" in why, why
    # module. 前缀优先级最高：原仓库产物哪怕同目录有 summary 也一定有 ham
    f, why = _resolve_use_ham(ckpt, {}, True, False)
    _eq(f, True)
    assert "module." in why, why

    # 端到端：两个结构的模型键必须一致（这正是判不出来、必须靠来源判的原因）
    a = origapi.build_model(use_ham=True, head="legacy").state_dict()
    b = origapi.build_model(use_ham=False, head="legacy").state_dict()
    _eq(list(a.keys()), list(b.keys()))


# --------------------------------------------------------------- 阶段 1 门禁
@test
def test_gate_check_peak_not_last():
    """门禁必须取 `tr_iou_fg` 的**峰值**，不能取末轮值或 `pretrain.pth` 上的值。

    回归的是这类误判：`select_by: iou_fg_t` 存的是"留出集最好那一轮"，
    它和 `tr_iou_fg` 的峰值不在同一轮；末轮还可能因为 lr 掉档而回落
    （v7 实测 ep298 = 0.7057 → ep299 = 0.6567）。取错了会把"能拟合"读成"不能"。
    """
    import json as _json
    import tempfile
    from fed_tools.gate_check import main as gate_main

    def _doc(vals, gt=0.1004):
        h = [{"epoch": i, "tr_iou_fg": v, "tr_gt_frac": gt, "iou_fg_t": v * 0.3,
              "lr": 2e-5 * (0.5 ** (i // 5))} for i, v in enumerate(vals)]
        return {"pretrain": {"history": h, "epochs": len(h), "n_params": 70960125,
                             "sources": [{"root": "CASIA1", "kind": "casia1"}],
                             "recipe": {"use_ham": False, "train_probe": 150,
                                        "select_by": "iou_fg_t", "lr_strategy": [1e-5],
                                        "batch_size": 16}}}

    d = tempfile.mkdtemp()
    cases = [
        ([0.10, 0.55, 0.86, 0.85, 0.60], "PASS", 0.86),   # 峰值在中段，末轮回落
        ([0.10, 0.50, 0.80, 0.72], "EDGE", 0.80),
        ([0.10, 0.30, 0.60, 0.50], "FAIL", 0.60),
    ]
    for i, (vals, want, want_peak) in enumerate(cases):
        sp = os.path.join(d, "s%d.json" % i)
        with open(sp, "w", encoding="utf-8") as f:
            _json.dump(_doc(vals), f)
        op = os.path.join(d, "o%d.json" % i)
        rc = gate_main([sp, "--json", op])
        with open(op, encoding="utf-8") as f:
            got = _json.load(f)
        _eq(got["verdict"], want, "判定 %s: 期望 %s 实得 %s" % (vals, want, got["verdict"]))
        _eq(round(got["tr_iou_fg_peak"], 4), want_peak,
            "峰值取错：%s" % got["tr_iou_fg_peak"])
        _eq(rc, 0 if want == "PASS" else 1)

    # 探针不是同一批图时必须报警（gt_frac 偏离参照）
    sp = os.path.join(d, "s_gt.json")
    with open(sp, "w", encoding="utf-8") as f:
        _json.dump(_doc([0.1, 0.9], gt=0.0833), f)
    op = os.path.join(d, "o_gt.json")
    gate_main([sp, "--json", op])
    with open(op, encoding="utf-8") as f:
        notes = _json.load(f)["notes"]
    assert sum("gt_frac" in n for n in notes) == 1, notes


# --------------------------------------------------------------- 入口
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default="", help="只跑名字含此子串的用例")
    args = ap.parse_args(argv)

    cases = [t for t in _TESTS if (not args.k or args.k in t.__name__)]
    print("自检：%d 项" % len(cases))
    for t in cases:
        try:
            t()
            print("  PASS  %s" % t.__name__)
        except Exception as e:
            _FAILED.append((t.__name__, e, traceback.format_exc()))
            print("  FAIL  %s —— %s" % (t.__name__, e))
    print("\n%d 项 %d PASS %d FAIL" % (len(cases), len(cases) - len(_FAILED), len(_FAILED)))
    if _FAILED:
        print("\n失败详情：")
        for name, e, tb in _FAILED:
            print("\n--- %s ---\n%s" % (name, tb))
    return 1 if _FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
