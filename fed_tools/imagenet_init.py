#!/usr/bin/env python
"""把 timm 的 ImageNet ConvNeXt-Tiny 权重搬成这个 fork 能直接 `--pretrain-init` 的格式。

为什么需要它
------------
`network/convnext_ding.py` 是 ConvNeXt 的**自写复刻**，没有 `pretrained=` 参数、没有
`model_urls`、也没有任何下载逻辑。仓库里 `checkpoint/` 是空的，`train.py:56-62` 又是

    try:  FENet.load_state_dict(torch.load(.../Convnext.pth))
    except: print('FENet weight-loading fails')      # ← 裸 except，失败只打一行

所以历史上每一次 run 都是**静默随机初始化**。要换成 ImageNet 初始化，只有两条路：
改 `network/`（会动 WATCHED 指纹、也会让历史 ckpt 的口径说不清），或在这里做**离线重映射**
产出一个普通 state_dict —— 本工具走后者，`network/` 一行不动。

键名对应关系（实测）
--------------------
这个 fork 的块命名是 `stages.{s}.{b}.dwconv`，timm 是 `stages.{s}.blocks.{b}.dwconv`；
其余（`downsample_layers.{i}.{j}`、`norm`、`pwconv1/2`、`gamma`）逐个同名同形状。
所以映射只有三条规则：

    丢掉  head.*                              （ImageNet 1000 类分类头，这里没有）
    替换  stages.{s}.blocks.{b}.  →  stages.{s}.{b}.
    加前缀  i_net.                            （主干在这个 fork 里叫 i_net）

**不靠记忆，靠断言**：每个搬过来的张量都要在目标模型里找到同名键、且形状逐维相等，
否则直接失败并打印具体键。这样即使 timm 换了命名，也不会静默搬错。

覆盖率的真实含义
----------------
能填上的是 ConvNeXt 原装那 178 个张量 / 27.82M 参数（全模型 28.85M 的 96.4%）。
填不上的是这个 fork 自己加的 106 个张量（`prompt_*` / `prompt_noise_head.*`，约 1.03M）
—— 它们本来就是论文要训的新结构，随机初始化是对的，不是缺口。

用法
----
    # ① 只校验映射规则，不联网、不下 110MB
    python fed_tools/imagenet_init.py --dry-run

    # ② 真的产出可用的初始化权重（需要联网，或 --timm-ckpt 指向本地 timm 权重）
    python fed_tools/imagenet_init.py --out checkpoint/convnext_t_in1k_fork.pth

    # ③ 拿它跑预训练
    python fed_train.py --config fed_config_casia2_unet.yaml --stage pretrain \
        --tag u_pretrain_casia2_in1k --pretrain-epochs 80 \
        --pretrain-init checkpoint/convnext_t_in1k_fork.pth

注意：`--pretrain-init` 要求**整模型** strict 加载，所以本工具存的是"当前模型结构 + 被覆盖的
主干"这一整份 state_dict，而不是只存主干。换 head/dec_dim 之后要重新生成。
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402


# 这个 fork 在 ConvNeXt 原装结构之外自己加的前缀：出现这些就是"本该随机初始化"的
_NEW_PREFIXES = ("prompt_downsample_layers.", "prompt_stages.", "prompt_down_mlp.",
                 "prompt_up_mlp.", "prompt_noise_head.")


def _fmt_m(n: int) -> str:
    return "%.2fM" % (n / 1e6)


# 映射规则：**按实测真实 timm 权重写，不按记忆写**。
# 源是 `timm.models.convnext.convnext_tiny(pretrained=True).state_dict()`，182 个张量：
#   stem.0/1.*                             4      首层 4×4 conv + LayerNorm
#   stages.{s}.blocks.{b}.{gamma,norm,...} 162    4 个 stage 共 18 个 block
#   stages.{s}.downsample.{0,1}.*          12     stage 间下采样（s=1,2,3）
#   head.{norm,fc}.*                       4      末尾 LayerNorm + 分类头
#
# 三个容易记错的点（记错了不会报错，只会搬错权重）：
#   ① 首层叫 `stem.*`，**不是** `downsample_layers.0.*`；但 stage 间下采样反而叫
#      `stages.{s}.downsample.*`，与这个 fork 的 `downsample_layers.{s}.*` 对应；
#   ② 深度卷积叫 `conv_dw`，MLP 叫 `mlp.fc1/fc2`，**不是** `dwconv` / `pwconv1/2`；
#   ③ `head.norm.*` 在这套结构里**无处可放**：`network/convnext_ding.py:338-339` 把
#      `self.norm = nn.LayerNorm(...)` 和 `self.head = nn.Linear(...)` 整段注释掉了，
#      `forward_features` 直接 return 4 个 stage 输出（outs），末尾没有归一化层。
#      所以 timm 的 `head.norm` 只能丢（1536 个参数），不能硬塞给某个 norm_layer ——
#      那 4 个 `norm_layer{0..3}` 是该 fork 自己加的、timm 里没有对应物。
#      丢它不是"少搬了东西"：是这套架构本来就不存在这一层。代价是下游解码头看到的
#      stage3 特征统计量，与 ImageNet 训练时假设的不同 —— 这是结构差异，不是搬运错误。
#
# 规则按顺序生效，首个命中者胜；都不命中的键会报错（timm 换命名时要人来看，不能静默）。
_RULES = (
    (r"^stem\.0\.", "downsample_layers.0.0."),
    (r"^stem\.1\.", "downsample_layers.0.1."),
    (r"^stages\.(\d+)\.blocks\.(\d+)\.conv_dw\.", r"stages.\1.\2.dwconv."),
    (r"^stages\.(\d+)\.blocks\.(\d+)\.mlp\.fc1\.", r"stages.\1.\2.pwconv1."),
    (r"^stages\.(\d+)\.blocks\.(\d+)\.mlp\.fc2\.", r"stages.\1.\2.pwconv2."),
    # gamma / norm 等其余 block 内张量：只去掉 `.blocks`
    (r"^stages\.(\d+)\.blocks\.(\d+)\.", r"stages.\1.\2."),
    (r"^stages\.(\d+)\.downsample\.", r"downsample_layers.\1."),
)
# 明确丢弃，分两类（混在一起报会让人以为丢了有用的东西）
_DROP_CLS = (r"^head\.fc\.",)     # ImageNet 1000 类分类头：本 fork 没有
_DROP_STRUCT = (r"^head\.norm\.",)  # 末尾 LayerNorm：本 fork 注释掉了这一层


# `_RULES` 的逆表，**只为 --dry-run 伪造源权重用**。它必须与 _RULES 严格互为逆运算，
# 改一边就要改另一边 —— 两边放在相邻位置就是为了让漂移一眼可见。
# 注意：dry-run 用逆表造源、再用顺表映射回来，**只证明规则表自洽**，不证明"timm 真的
# 长这样"。真实命名的校验只能靠实跑（去掉 --dry-run），那次会逐键断言形状。
_REV = (
    (r"^downsample_layers\.0\.0\.", "stem.0."),
    (r"^downsample_layers\.0\.1\.", "stem.1."),
    (r"^stages\.(\d+)\.(\d+)\.dwconv\.", r"stages.\1.blocks.\2.conv_dw."),
    (r"^stages\.(\d+)\.(\d+)\.pwconv1\.", r"stages.\1.blocks.\2.mlp.fc1."),
    (r"^stages\.(\d+)\.(\d+)\.pwconv2\.", r"stages.\1.blocks.\2.mlp.fc2."),
    (r"^stages\.(\d+)\.(\d+)\.", r"stages.\1.blocks.\2."),
    (r"^downsample_layers\.(\d+)\.", r"stages.\1.downsample."),
)


def remap(timm_sd: dict, prefix: str = "i_net.") -> dict:
    """timm ConvNeXt state_dict → 这个 fork 的 i_net.* 键。

    只按 `_RULES` 改名字，不做任何形状猜测：形状对不对由 `verify()` 逐键断言。
    有键既不命中规则也不命中丢弃表 → 直接失败，避免"换了个 timm 版本后静默少搬一半"。
    """
    import re as _re

    out, drop_cls, drop_struct, unmatched = {}, [], [], []
    for k, v in timm_sd.items():
        if any(_re.match(p, k) for p in _DROP_CLS):
            drop_cls.append(k)
            continue
        if any(_re.match(p, k) for p in _DROP_STRUCT):
            drop_struct.append(k)
            continue
        for pat, rep in _RULES:
            m = _re.match(pat, k)
            if m:
                out[prefix + _re.sub(pat, rep, k)] = v
                break
        else:
            unmatched.append(k)
    if drop_cls:
        print("[remap] 丢分类头 %d 个：%s（ImageNet 1000 类，本任务没有）"
              % (len(drop_cls), ", ".join(drop_cls)))
    if drop_struct:
        print("[remap] 丢末尾 LayerNorm %d 个：%s（本 fork 注释掉了这一层，无处可放）"
              % (len(drop_struct), ", ".join(drop_struct)))
    if unmatched:
        msg = ["[remap] %d 个源张量没有被任何规则认领，拒绝继续：" % len(unmatched)]
        for k in unmatched[:10]:
            msg.append("    %-44s %s" % (k, tuple(timm_sd[k].shape)))
        msg.append("  timm 很可能换了块命名。把实测键名补进 _RULES，别猜。")
        raise SystemExit("\n".join(msg))
    return out


def verify(mapped: dict, target: dict) -> tuple:
    """逐键校验。返回 (命中张量数, 命中参数量, 未填的目标键列表)。

    **形状不相等直接抛错**，不降级、不跳过 —— 静默搬错比不搬更糟：
    模型照样能训，只是"ImageNet 初始化"这个前提是假的，而日志里看不出区别。
    """
    bad = []
    for k, v in mapped.items():
        if k not in target:
            bad.append((k, "目标模型里没有这个键", tuple(v.shape), None))
        elif tuple(target[k].shape) != tuple(v.shape):
            bad.append((k, "形状不符", tuple(v.shape), tuple(target[k].shape)))
    if bad:
        msg = ["[remap] %d 个张量对不上，拒绝继续：" % len(bad)]
        for k, why, s, t in bad[:12]:
            msg.append("    %-46s %s  源%s 目标%s" % (k, why, s, t))
        if len(bad) > 12:
            msg.append("    …… 其余 %d 个同类" % (len(bad) - 12))
        msg.append("  多半是 timm 版本换了块命名。先跑 --dry-run 看规则命中率，"
                   "再把 remap() 里的三条规则补上，别手动改形状。")
        raise SystemExit("\n".join(msg))
    hit = sum(v.numel() for v in mapped.values())
    miss = [k for k in target if k not in mapped]
    return len(mapped), hit, miss


def main() -> int:
    ap = argparse.ArgumentParser(
        description="timm ImageNet ConvNeXt-Tiny → 本 fork 可用的 --pretrain-init 权重")
    ap.add_argument("--config", default="fed_config_casia2_unet.yaml",
                    help="按这份配置建目标模型（决定 i_net 之外还有哪些键要一起存）")
    ap.add_argument("--model-name", default="convnext_tiny",
                    help="timm 模型名。**大小写/尺寸必须和本 fork 的 96/192/384/768 对齐**，"
                         "换 convnext_small 之类会因通道数不符被 verify() 拒掉")
    ap.add_argument("--timm-ckpt", default="",
                    help="本地已有的 timm 权重文件；给了就不联网")
    ap.add_argument("--head-mid", type=int, default=None,
                    help="解码头输出层宽度（覆盖 model.head_mid）。**必须和实际训练用的一致**："
                         "`--pretrain-init` 是 strict 加载，head_mid 变了 `head_unet.head.*` 的键"
                         "就变了，这份文件会因缺键/多键直接失败")
    ap.add_argument("--verify-timm", action="store_true",
                    help="存盘后再做一次**语义等价性**验证：把 prompt 支路的回流清零，"
                         "让 fork 退化成纯 ConvNeXt，逐 stage 与 timm 同名网络比输出。"
                         "用 float64 跑 —— float32 下 18 个残差块会累积出 1e-3 的绝对差，"
                         "看着像映射错了，其实是浮点噪声")
    ap.add_argument("--out", default="", help="产出路径（整模型 state_dict）")
    ap.add_argument("--dry-run", action="store_true",
                    help="只按规则反推期望的 timm 键、校验数量和形状，不下载任何东西")
    ap.add_argument("--prefix", default="i_net.", help="主干在目标模型里的前缀")
    args = ap.parse_args()

    from fed import config as C, origapi

    cfg = C.load_config(args.config) if os.path.isfile(args.config) else None
    if cfg is None:
        print("[cfg] %s 不存在，按 fed/config.py 默认值建网" % args.config, flush=True)
    # 命令行覆盖必须同步到运行时：build_model() 读的是 C.head_cfg()，只改 cfg 会静默建旧结构
    if args.head_mid is not None:
        C.set_(cfg, "model.head_mid", int(args.head_mid)) if cfg else None
        C.set_head_cfg(head_mid=int(args.head_mid))
    model = origapi.build_model()
    target = model.state_dict()
    enc = {k: v for k, v in target.items() if k.startswith(args.prefix)}
    print("[target] 全模型 %d 个张量 / %s 参数；其中 %s* 有 %d 个 / %s"
          % (len(target), _fmt_m(sum(v.numel() for v in target.values())),
             args.prefix, len(enc), _fmt_m(sum(v.numel() for v in enc.values()))), flush=True)

    # ---- ① 拿源权重
    if args.dry_run:
        # 不下载：用 _REV 逆表把目标键反推成 timm 键名，再造一份假源走正规映射流程。
        #
        # **它只证明什么**：规则表自洽（每个主干 ConvNeXt 张量都有且只有一条规则认领、
        # head.fc 被正确丢弃、fork 新增的 prompt_* 不会被误认领）。
        # **它不证明什么**：timm 真实命名。这一步只能靠实跑时 verify() 的逐键形状断言。
        # 最初把 stem 写成 downsample_layers.0 时，dry-run 是"全过"的 —— 正是实跑
        # 报出 124 个键对不上才改对。所以别把 dry-run 当最终校验。
        import re as _re

        fake = {}
        n_skip_new = 0
        for k, v in enc.items():
            nk = k[len(args.prefix):]
            if nk.startswith(_NEW_PREFIXES):
                n_skip_new += 1
                continue
            for pat, rep in _REV:
                if _re.match(pat, nk):
                    fake[_re.sub(pat, rep, nk)] = torch.zeros_like(v)
                    break
            else:
                raise SystemExit("[dry-run] 目标键 %s 没有逆规则，_REV 与 _RULES 不同步" % nk)
        fake["head.fc.weight"] = torch.zeros(1000, 768)
        fake["head.fc.bias"] = torch.zeros(1000)
        fake["head.norm.weight"] = torch.zeros(768)
        fake["head.norm.bias"] = torch.zeros(768)
        src_desc = ("dry-run 反推的假 timm 权重（%d 张量，含 head.fc；已排除 %d 个 fork 新增张量）"
                    % (len(fake), n_skip_new))
        timm_sd = fake
    elif args.timm_ckpt:
        obj = torch.load(args.timm_ckpt, map_location="cpu")
        timm_sd = obj.get("state_dict", obj.get("model", obj))
        if not isinstance(timm_sd, dict):
            raise SystemExit("[src] %s 里取不到 state_dict" % args.timm_ckpt)
        src_desc = "%s（%d 张量）" % (args.timm_ckpt, len(timm_sd))
    else:
        try:
            import timm
        except Exception as exc:                                  # noqa: BLE001
            raise SystemExit("[src] 没有 timm（%s）。三种解法：\n"
                             "  · pip install timm\n"
                             "  · 在能联网的机器上下好权重，用 --timm-ckpt 指过来\n"
                             "  · 先用 --dry-run 校验映射规则" % exc)
        # ⚠ 这里**不能**用 `timm.create_model("convnext_tiny")`。
        # `network/convnext.py:391` 给这个 fork 自己的 convnext_tiny 加了
        # `@register_model`，而 timm 的注册表对同名条目是**静默覆盖**；`network/bricks.py`
        # 与 `network/decoder.py` 又都 `from network.convnext import LayerNorm`，
        # 于是只要 import 过这个仓库，timm 的 "convnext_tiny" 就指向 fork 那个只吃
        # `depths/dims` 的实现，`pretrained=` 直接 TypeError。绕法：从 timm 的模块里
        # 直接取函数对象，不经过注册表。
        _src_fn, _how = None, ""
        try:
            from timm.models.convnext import convnext_tiny as _cnx
            if str(getattr(_cnx, "__module__", "")).startswith("timm"):
                _src_fn, _how = _cnx, "timm.models.convnext.convnext_tiny"
        except Exception:                                         # noqa: BLE001
            pass
        if _src_fn is None:
            _src_fn = timm.create_model
            _how = "timm.create_model（未能绕过注册表，若报 pretrained 关键字错误见本文件注释）"
        m_src = _src_fn(pretrained=True) if _src_fn is timm.create_model \
            else _src_fn(pretrained=True, num_classes=1000)
        timm_sd = m_src.state_dict()
        src_desc = "%s pretrained=True 自动下载（%d 张量）" % (args.model_name, len(timm_sd))
        print("[src] 取源方式：%s" % _how, flush=True)
        del m_src
    print("[src] %s" % src_desc, flush=True)

    # ---- ② 映射 + 逐键断言
    # 校验范围只限主干子树（args.prefix）：主干预外的键（norm_layer0-3、head_unet.*、
    # legacy 头的 decoder）本来就该由模型自己的初始化提供，不该进入"未填"统计 ——
    # 否则每次都会报一堆看着像缺口的假警报。
    mapped = remap(timm_sd, prefix=args.prefix)
    n_t, n_p, miss = verify(mapped, enc)

    print("[map] 命中 %d 个张量 / %s（主干 %s 的 %.1f%%）"
          % (n_t, _fmt_m(n_p), _fmt_m(sum(v.numel() for v in enc.values())),
             100.0 * n_p / max(1, sum(v.numel() for v in enc.values()))), flush=True)

    # ---- ③ 主干里未填的部分必须**恰好**是 fork 新增结构，否则说明源权重不完整
    # miss 里的键带 `i_net.` 前缀，_NEW_PREFIXES 是无前缀写法 → 先剥前缀再比
    def _bare(k: str) -> str:
        return k[len(args.prefix):] if k.startswith(args.prefix) else k

    new_struct = [k for k in miss if _bare(k).startswith(_NEW_PREFIXES)]
    other = [k for k in miss if k not in new_struct]
    n_outer = len([k for k in target if not k.startswith(args.prefix)])
    print("[map] 主干未填 %d 个张量：其中 %d 个是本 fork 新增结构（prompt/噪声支路，"
          "本就该随机初始化），%d 个是其它" % (len(miss), len(new_struct), len(other)),
          flush=True)
    print("[map] 另：主干之外还有 %d 个键（norm_layer*/解码头等），由模型自身初始化提供，"
          "不在本工具覆盖范围" % n_outer, flush=True)
    if other:
        print("[map] !! 这些键不属于已知的新增结构，源权重可能不完整：", flush=True)
        for k in other[:10]:
            print("       ", k, tuple(target[k].shape), flush=True)
        if args.out and not args.dry_run:
            raise SystemExit("[map] 拒绝保存：存在来源不明的未填键")

    if args.dry_run:
        print("\n[dry-run] 映射规则自洽：每个主干张量都能在源里找到同名同形状的键，"
              "且 head.* 被正确丢弃。")
        print("[dry-run] 未下载任何东西。要真产出请去掉 --dry-run 并给 --out。")
        return 0

    if not args.out:
        print("\n[out] 没给 --out，只做了校验，未保存。")
        return 0

    # ---- ④ 拼成整模型 state_dict（--pretrain-init 要 strict 加载，缺一个键就会失败）
    out_sd = {k: v.detach().cpu().clone() for k, v in target.items()}
    for k, v in mapped.items():
        out_sd[k] = v.detach().cpu().clone()
    p = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    torch.save(out_sd, p)
    print("[out] 已存 %s（%d 个张量 / %.2f MB）"
          % (p, len(out_sd), os.path.getsize(p) / 1e6))
    # `--pretrain-init` 走的是 strict 加载，少一个键就 RuntimeError。所以这份文件只对
    # **建它时那个结构**有效：head / dec_dim / head_refine / head_edge 任一不同都要重新生成。
    # （最容易踩：head_edge=on 的模型多出 edge_gate 两个键，用这份 322 键的文件会直接失败。）
    print("[out] 本文件只匹配 %s：head=%s, dec_dim=%d, refine=%s, edge=%s, head_mid=%d"
          " —— 换其中任一项都要重新生成，否则 --pretrain-init 会因缺键报错"
          % (args.config, C.head_cfg()["kind"], C.head_cfg()["dec_dim"],
             C.head_cfg()["refine"], C.head_cfg()["edge"],
             int(C.head_cfg().get("head_mid", 0) or 0)), flush=True)

    # ---- ⑤ 立刻回读验一次，避免"存下去了但加载不上"
    m2 = origapi.build_model()
    m2.load_state_dict(torch.load(p, map_location="cpu"))
    got = m2.state_dict()
    nbad = sum(1 for k, v in mapped.items() if not torch.equal(got[k], v))
    print("[check] 回读 strict 加载成功；主干 %d 个张量与源逐位一致（不一致 %d 个）"
          % (len(mapped), nbad), flush=True)
    if nbad:
        raise SystemExit("[check] 回读后权重对不上，别用这份文件")

    # ---- ⑥（可选）语义等价性：参数一字不差 ≠ 语义等价
    # "178 个张量都对上了"只证明**名字和形状**对，不证明搬过去的东西在下游算出来和
    # ImageNet 模型一样。真正要证的是：把 prompt 支路的回流清零（fuse=0）之后，这个
    # fork 的主干应当**逐 stage 等于** timm 的同名网络。等于，说明搬过去的权重在这里
    # 的语义和在 timm 里完全一致；不等，说明块内计算有偏差（LayerNorm eps / LayerScale /
    # 通道序 / 上下采样位置），那种情况下"ImageNet 初始化"只是名义上的。
    if args.verify_timm:
        print("\n[verify] 语义等价性检验（prompt 回流清零，float64）...", flush=True)
        try:
            from timm.models.convnext import convnext_tiny as _cnx2
        except Exception as exc:                                  # noqa: BLE001
            print("[verify] 跳不过：取不到 timm 的 convnext（%s）" % exc)
            return 0
        # 注意：mapped 的键带 `i_net.` 前缀，所以必须装进**整个模型**再取 `.i_net`；
        # 直接往 `model.i_net` 上 load 会因为前缀对不上而一个张量都不生效（strict=False
        # 还不报错，于是验证变成"随机初始化 vs ImageNet"，误差 1.8 倍，看着像映射错了）。
        _mm = origapi.build_model().double().eval()
        _mm.load_state_dict({k: v.double() for k, v in mapped.items()}, strict=False)
        e2 = _mm.i_net
        # 主干之外（prompt_*）在这份 e2 里是随机初始化的，不影响下面的结论：
        # 回流被清零后，prompt 支路的输出根本不进主干。
        with torch.no_grad():
            for mod in e2.prompt_up_mlp:
                for p_ in mod.parameters():
                    p_.zero_()
        ref2 = _cnx2(pretrained=True).double().eval()
        torch.manual_seed(0)
        xx = torch.randn(1, 3, 256, 256).double()
        with torch.no_grad():
            of = e2.forward_features(xx)
            ot, hh = [], ref2.stem(xx)
            for st in ref2.stages:
                hh = st(hh)
                ot.append(hh)
        worst = 0.0
        for i, (a, b) in enumerate(zip(of, ot)):
            rel = float((a - b).abs().mean() / b.abs().mean())
            worst = max(worst, rel)
            print("  stage%d  相对|Δ| = %.3e" % (i, rel))
        print("[verify] 最大相对误差 %.3e → %s"
              % (worst, "语义等价（机器精度量级，映射正确）" if worst < 1e-10 else
                 "不等价！块内计算有偏差，先查 LayerNorm eps / 通道序 / 下采样位置"))
        if worst >= 1e-10:
            raise SystemExit("[verify] 拒绝把这批权重当作 ImageNet 初始化使用")
    return 0


if __name__ == "__main__":
    sys.exit(main())
