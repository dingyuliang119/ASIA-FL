import torch
import torch.nn as nn
from torch.nn import functional as F

import numpy as np
from torchvision import transforms as T
from torch import einsum
from einops import rearrange

from network.convnext_ding import convnext_tiny, LayerNorm
from network.decoder import HamDecoder
from network.bricks import resize

from timm.models.layers import trunc_normal_, DropPath


def normalize_kernel2d(input: torch.Tensor) -> torch.Tensor:
    r"""Normalize both derivative and smoothing kernel."""
    if len(input.size()) < 2:
        raise TypeError(f"input should be at least 2D tensor. Got {input.size()}")
    norm: torch.Tensor = input.abs().sum(dim=-1).sum(dim=-1)
    return input / (norm.unsqueeze(-1).unsqueeze(-1))


def get_sobel(in_chan, out_chan, norm):
    filter_x = np.array([
        [1, 0, -1],
        [2, 0, -2],
        [1, 0, -1],
    ]).astype(np.float32)

    filter_y = np.array([
        [1, 2, 1],
        [0, 0, 0],
        [-1, -2, -1],
    ]).astype(np.float32)

    filter_x = filter_x.reshape((1, 1, 3, 3))
    filter_x = np.repeat(filter_x, in_chan, axis=1)
    filter_x = np.repeat(filter_x, out_chan, axis=0)

    filter_y = filter_y.reshape((1, 1, 3, 3))
    filter_y = np.repeat(filter_y, in_chan, axis=1)
    filter_y = np.repeat(filter_y, out_chan, axis=0)

    filter_x = torch.from_numpy(filter_x)
    filter_y = torch.from_numpy(filter_y)
    if norm == True:
        filter_x = normalize_kernel2d(filter_x)
        filter_y = normalize_kernel2d(filter_y)

    filter_x = nn.Parameter(filter_x, requires_grad=False)
    filter_y = nn.Parameter(filter_y, requires_grad=False)

    conv_x = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, groups=1, bias=False)
    conv_x.weight = filter_x
    conv_y = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, groups=1, bias=False)
    conv_y.weight = filter_y

    sobel_x = nn.Sequential(conv_x, LayerNorm(out_chan, eps=1e-6, data_format="channels_first"))
    sobel_y = nn.Sequential(conv_y, LayerNorm(out_chan, eps=1e-6, data_format="channels_first"))
    return sobel_x, sobel_y


class sobel_extra(nn.Module):
    def __init__(self, in_chan, out_chan, norm):
        super().__init__()

        self.sobel_x, self.sobel_y = get_sobel(in_chan=in_chan, out_chan=out_chan, norm=norm)

    def forward(self, input):
        g_x = self.sobel_x(input)
        g_y = self.sobel_y(input)
        g = torch.sqrt(torch.pow(g_x, 2) + torch.pow(g_y, 2) + 1e-6)

        return torch.sigmoid(g) * input


class FFAttention(nn.Module):
    def __init__(
            self,
            dim,
            heads,
            reduction_ratio,
            attn_drop=0.,
            proj_drop=0.,
    ):
        super().__init__()
        self.scale = (dim // heads) ** -0.5
        self.heads = heads
        self.reduction_ratio = reduction_ratio

        self.to_q = nn.Conv2d(dim, dim, 1, bias=False)
        self.to_kv = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.to_out = nn.Conv2d(dim, dim, 1, bias=False)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        if self.reduction_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=reduction_ratio, stride=reduction_ratio, bias=False)
            self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_first")

        self.gamma_s = nn.Parameter(torch.ones((1)))

    def forward(self, x, up=None):
        h, w = x.shape[-2:]
        heads = self.heads

        if up == None:
            up = x

        if self.reduction_ratio > 1:
            x = self.norm(self.sr(x))

        q, k, v = (self.to_q(up), *self.to_kv(x).chunk(2, dim=1))
        q, k, v = map(lambda t: rearrange(t, 'b (h c) x y -> (b h) (x y) c', h=heads), (q, k, v))

        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale
        attn = sim.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) (x y) c -> b (h c) x y', h=heads, x=h, y=w)
        return up + self.gamma_s * self.proj_drop(self.to_out(out))


class FreqFeatureExtractor(nn.Module):
    """频率域特征提取：捕获JPEG压缩、重采样等痕迹"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        # 频率特征投影
        self.freq_proj = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            LayerNorm(dim, eps=1e-6, data_format="channels_first"),
            nn.GELU()
        )

        # 可学习的频带滤波器
        self.freq_filter = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        B, C, H, W = x.shape

        # 2D FFT
        x_freq = torch.fft.fft2(x, norm='ortho')
        x_freq_real = x_freq.real
        x_freq_imag = x_freq.imag

        # 应用可学习滤波器
        x_freq_real = x_freq_real * self.freq_filter
        x_freq_imag = x_freq_imag * self.freq_filter

        # 拼接实部和虚部
        freq_feat = torch.cat([x_freq_real, x_freq_imag], dim=1)

        # 投影回原始维度
        freq_feat = self.freq_proj(freq_feat)

        # IFFT回到空间域
        x_freq = torch.complex(x_freq_real, x_freq_imag)
        x_spatial = torch.fft.ifft2(x_freq, norm='ortho').real

        return x_spatial + freq_feat


class LocalWindowAttention(nn.Module):
    """局部窗口注意力：捕获局部篡改痕迹"""

    def __init__(self, dim, window_size=7):
        super().__init__()
        self.window_size = window_size
        self.dim = dim

        # 深度可分离卷积作为局部注意力
        self.depthwise_conv = nn.Conv2d(
            dim, dim, kernel_size=window_size,
            padding=window_size // 2, groups=dim, bias=False
        )
        self.pointwise_conv = nn.Conv2d(dim, dim, 1, bias=False)
        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_first")

    def forward(self, x):
        identity = x
        x = self.depthwise_conv(x)
        x = self.pointwise_conv(x)
        x = self.norm(x)
        return identity + x


class EnhancedForgeryAttention(nn.Module):
    """
    增强型篡改识别注意力模块

    整合了三种互补的特征：
    1. 全局注意力：捕获长距离依赖
    2. 局部注意力：聚焦局部篡改痕迹
    3. 频率注意力：检测频域异常

    Args:
        dim: 特征通道数
        heads: 多头注意力头数
        reduction_ratio: 全局注意力的下采样率
        window_size: 局部窗口大小
        attn_drop: 注意力dropout率
        proj_drop: 输出dropout率
    """

    def __init__(
            self,
            dim,
            heads=8,
            reduction_ratio=2,
            window_size=7,
            attn_drop=0.,
            proj_drop=0.,
    ):
        super().__init__()

        # 全局注意力分支
        self.global_attn = FFAttention(
            dim, heads, reduction_ratio,
            attn_drop=attn_drop, proj_drop=proj_drop
        )

        # 局部窗口注意力分支
        self.local_attn = LocalWindowAttention(dim, window_size=window_size)

        # 频率域特征分支
        self.freq_branch = FreqFeatureExtractor(dim)

        # 自适应门控融合
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim * 3, dim * 3, 1, bias=False),
            nn.Sigmoid()
        )

        # 最终融合卷积
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(dim * 3, dim, 1, bias=False),
            LayerNorm(dim, eps=1e-6, data_format="channels_first"),
            nn.GELU()
        )

        # 残差缩放因子
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x, up=None):
        """
        Args:
            x: 输入特征图 [B, C, H, W]
            up: 上采样特征（可选），默认与x相同
        Returns:
            增强后的特征图 [B, C, H, W]
        """
        identity = x

        # 三个并行分支
        global_feat = self.global_attn(x, up)  # 全局上下文
        local_feat = self.local_attn(x)  # 局部细节
        freq_feat = self.freq_branch(x)  # 频域特征

        # 拼接所有特征
        concat_feat = torch.cat([global_feat, local_feat, freq_feat], dim=1)

        # 自适应门控融合
        gate_weights = self.gate(concat_feat)  # [B, 3C, 1, 1]

        # 按通道拆分门控权重
        g_global, g_local, g_freq = gate_weights.chunk(3, dim=1)

        # 加权融合
        fused = (g_global * global_feat +
                 g_local * local_feat +
                 g_freq * freq_feat)

        # 降维并残差连接
        out = self.fusion_conv(concat_feat)
        out = identity + self.gamma * out

        return out

class FFBlock(nn.Module):
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)  # depthwise conv
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim, bias=False)  # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim, bias=False)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)),
                                  requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2).contiguous()

        x = input + self.drop_path(x)
        return x


class compress_up_block(nn.Module):
    def __init__(
            self,
            cur_chan,
            tar_chan,
            norm_or_not=False
    ):
        super().__init__()
        self.conv = nn.Conv2d(cur_chan, tar_chan, kernel_size=1, stride=1, padding=0, bias=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, tar_size=None):
        x = self.conv(x)
        if tar_size != None:
            x = resize(x, size=tar_size)
        x = self.act(x)
        return x


class Fusion_block(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels,
                      kernel_size=3, padding=1, stride=1, bias=False),
            LayerNorm(out_channels, eps=1e-6, data_format="channels_first")
        )

    def forward(self, p, i, d):
        edge_att = torch.sigmoid(d)
        return self.conv(edge_att * p + (1 - edge_att) * i)


# =====================================================================
# ConvNeXt → U-Net 解码头（head="unet"，2026-12-14 新增）
# ---------------------------------------------------------------------
# 旧头（legacy）的四处结构性限制：
#   1) 四级特征全部 resize 到同一个**很小的网格**（原本写死 48×48），
#      在 48×48 上把 1344ch 压成 384ch —— 空间细节在这一步就没了；
#   2) `HamDecoder` 在该网格上做 NMF 全局低秩重构（HamBurger），会进一步抹平局部响应；
#   3) `Fusion_block` 拿 sobel 边沿做 sigmoid 门控去乘特征（边界与"是否篡改"耦合）；
#   4) 头部 43M 参数，占全模型 71M 的 60%。
# 新头：
#   - 四级特征各做 1×1 侧连接（→ dec_dim），在 **原生 stride 4/8/16/32** 上自顶向下
#     相加融合，每级接一个 conv3×3+BN+GELU；
#   - 末端 `refine` 决定 logit 分辨率：off=/4、x2=/2（默认）、x4=/1；
#   - 参数量 ~0.8M，纯卷积，**不碰编码器**（96/192/384/768 与 ΔW 注入面完全不变）。
# 注意：新发明的 `BatchNorm2d` 在小 batch 下比 LayerNorm 稳 —— 薄掩膜的空间统计
#   在 LN 里会被整幅图的均值压掉（旧头 cover 1.4 的超报偏置与此有关，但不是全部原因）。
# =====================================================================


class ConvBlock(nn.Module):
    """conv3×3 → BN → GELU。"""

    def __init__(self, cin: int, cout: int, k: int = 3):
        super(ConvBlock, self).__init__()
        self.c = nn.Conv2d(cin, cout, k, padding=k // 2, bias=False)
        self.n = nn.BatchNorm2d(cout)
        self.a = nn.GELU()

    def forward(self, x):
        return self.a(self.n(self.c(x)))


def _up(x, size=None, scale=None):
    return F.interpolate(x, size=size, scale_factor=scale,
                         mode="bilinear", align_corners=False)


class UNetDecoderHead(nn.Module):
    """FPN/U-Net 解码头：4 级特征 → 逐级上采样相加 → 精化 → 1ch logit。

    `edge=True` 时在 **/4 处接一条轻量门控分支**（2026-12-14 加）：
        g   = sigmoid(conv1x1(p))         # dec_dim → 1，129 参数（0.13K）
        p'  = g * p + (1 - g) * f1        # f1 = stage1 的侧连接特征（同一 /4 分辨率、同 dec_dim）
    这是旧头 `Fusion_block.forward(p, i, d)` 的**同构但极简**版本：
      · 旧头 `edge_att = sigmoid(d)`，`d` 来自输入图上的 sobel 支路（额外一层卷积 + 固定核），
        融合后再过 conv3×3 + LayerNorm；
      · 这里把门控的来源换成 `p` 自己（1×1，129 参数），混的是**编码器侧的同级特征 f1**，
        不再引入 sobel，也不引入任何额外卷积 —— 目的是单变量地问"边界门控的**残差混合**本身
        有没有用"，而不是把旧头 43M 的整套耦合（sobel + NMF + 48 网格）再搬回来。
    初始化按 nn.Conv2d 默认（bias 均匀小量）→ g≈0.5，起点是 p 与 f1 的等权混合，
    训练自己决定往哪边偏；想让它起点更接近无门控行为，把 `edge_gate.bias` 初始化为 +2.0（g≈0.88）。

    `edge_g0` 就是把上面那句话做成可直接设的旋钮：按目标起始门控值反解 bias。
    为什么需要它 —— 这条分支的 A/B 要和 `head_edge: off` 的 run 比，而 off 版起点是
    `p' = p`。若本分支从 g=0.5 起步，`p' = 0.5p + 0.5f1` 在**第 0 步就**和 baseline 不同，
    于是"A/B 差异"里混进了"起点不同"，分不清是门控学出来的还是初始化带进来的。
      · edge_g0 = 1.0 - eps  → p'≈p，与 baseline 数值上几乎重合，差异才可归因于学习
      · edge_g0 = 0.5        → 字面的等权混合（默认），但起点即偏离 baseline
    代价：g0 越接近 1，sigmoid'(logit) = g0(1-g0) 越小，门控梯度越弱
    （0.5→0.25，0.95→0.0475，差 5 倍），可能整段训练都推不动这个标量。
    所以 `gate_stats()` 除了 g0 还报 |w|，用来判定"没效果"到底是"门控没学"还是"学了没用"。

    `head_mid`（2026-12-14 加）是**输出层**的宽度：0 = 原来的单层 1×1（refine=x2 时只有
    65 个参数，占解码头 0.009%），>0 = 换成 `cin→mid→1` 两层 3×3 + GELU。改的是这台
    模型的"判决面"，不是特征融合。理由与参数换算见 `_make_head()` 的说明。
    """

    def __init__(self, dims=(96, 192, 384, 768), dec_dim: int = 128,
                 refine: str = "x2", out_ch: int = 1, edge: bool = False,
                 edge_g0: float = 0.5, head_mid: int = 0):
        super(UNetDecoderHead, self).__init__()
        self.refine = str(refine).lower()
        if self.refine not in ("off", "x2", "x4"):
            raise ValueError("refine 只能是 'off'/'x2'/'x4'，收到 %r" % (refine,))
        self.dec_dim = int(dec_dim)
        self.edge = bool(edge)
        self.head_mid = int(head_mid)
        self.lat = nn.ModuleList([nn.Conv2d(int(d), self.dec_dim, 1, bias=False) for d in dims])
        # td[0]: /32→/16, td[1]: /16→/8, td[2]: /8→/4
        self.td = nn.ModuleList([ConvBlock(self.dec_dim, self.dec_dim) for _ in range(3)])
        if self.edge:
            self.edge_gate = nn.Conv2d(self.dec_dim, 1, 1)      # dec_dim + 1 个参数
            # 按目标起始门控值反解 bias：sigmoid(b) = g0 → b = logit(g0)。
            # weight 保持 nn.Conv2d 默认（kaiming uniform），即起点"空间上一致、可学"。
            _g0 = float(edge_g0)
            if not (0.0 < _g0 < 1.0):
                raise ValueError("edge_g0 必须在 (0,1) 开区间内，收到 %r" % (edge_g0,))
            with torch.no_grad():
                self.edge_gate.bias.fill_(float(np.log(_g0 / (1.0 - _g0))))
            self.edge_g0_init = _g0
        if self.refine == "off":
            self.head = self._make_head(self.dec_dim, out_ch)
        else:
            self.up1 = ConvBlock(self.dec_dim, 64)
            if self.refine == "x2":
                self.head = self._make_head(64, out_ch)
            else:                                     # x4
                self.up2 = ConvBlock(64, 32)
                self.head = self._make_head(32, out_ch)

    def _make_head(self, cin: int, out_ch: int) -> nn.Module:
        """输出层。head_mid=0 是原来的单层 1×1；>0 换成两层 3×3。

        为什么需要这个开关
        ------------------
        head_mid=0 时整个决策层只有 `cin + 1` 个参数（refine=x2 → 65 个），占解码头
        0.009%。实测的后果是判决点完全由 `up1` 的输出分布决定：扫阈值时 IoU 从 0.35
        跳到 0.85（[@0.95→0.85]），意味着这条分布根本没把正负样本推开，阈值一动就翻盘。
        这不是"阈值没调好"，是决策面太窄、几乎不承担学习。

        head_mid>0 时：cin→mid 的 3×3 + GELU + mid→1 的 3×3。
        两层 3×3 串起来感受野 5×5，对"篡改边界是一条线、需要邻域证据"这件事有用；
        参数对比（cin=64）：head_mid=32 → 18,753（+18,688）；head_mid=64 → 36,993。
        比"cin→cin 的单层 3×3 再 1×1"（36,993）参数更少、感受野更大。

        为什么不在 3×3 后加 BatchNorm：解码头其余 ConvBlock 已经带 BN，但这一层紧接
        最后的 BN+GELU 输出，再加 BN 只多一份 running stats（联邦本地训练的 bs 只有 8，
        统计量噪声大）；而且 head 的键一变，`--pretrain-init` 的 strict 加载就得重新生成。
        宁可少一个 BN，也少一个不必要的耦合。
        """
        _m = int(self.head_mid)
        if _m <= 0:
            return nn.Conv2d(cin, out_ch, 1)
        return nn.Sequential(
            nn.Conv2d(cin, _m, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(_m, out_ch, 3, padding=1),
        )

    def forward(self, feats):
        """feats: [s4(96), s8(192), s16(384), s32(768)]，channels_first。"""
        f1, f2, f3, f4 = [self.lat[i](feats[i]) for i in range(4)]
        p = self.td[0](_up(f4, size=f3.shape[-2:]) + f3)
        p = self.td[1](_up(p, size=f2.shape[-2:]) + f2)
        p = self.td[2](_up(p, size=f1.shape[-2:]) + f1)     # /4
        if self.edge:
            g = torch.sigmoid(self.edge_gate(p))
            p = g * p + (1.0 - g) * f1                      # 门控残差混合，无额外卷积
        if self.refine == "off":
            return self.head(p)
        p = self.up1(_up(p, scale=2))                      # /2
        if self.refine == "x2":
            return self.head(p)
        return self.head(self.up2(_up(p, scale=2)))         # /1


class NestedUNet(nn.Module):
    # 解码头二选一（`head`）：
    #   "unet"   —— 2026-12-14 新增：ConvNeXt-T 四级特征直接进 U-Net 解码头（UNetDecoderHead），
    #               全卷积、在 stride 4/8/16/32 上自顶向下融合，末端升到 /2（或 /4、/1）。
    #               参数量 ~0.8M（旧头 43M），无 48 网格、无 NMF、无 sobel 门控。
    #   "legacy" —— 旧头原样保留（HamDecoder + 48 网格 + Fusion_block），
    #               仅用于**复现历史 run**（v6/v7/R0/casia1_v1_256 那批 ckpt 必须走这条）。
    #
    # 输出头网格 `grid_ratio` 只对 legacy 生效（见下）。
    # --------------------------------
    # 2026-12-14 之前这里把网格**写死成 48×48**（`resize(o, size=(48,48))`），
    # 于是 img 512 也只出 48×48 的 logit 再放大 10.7 倍 —— 目标/网格比与 256 完全相同，
    # v7 的"512 实验"因此没测到分辨率（拟合 cover 1.42 vs 1.39、tr_iou 0.671→0.706，
    # 就是这条的指纹）。改成按输入等比以后：
    #   grid_ratio=0.25   → 256 出 64×64、512 出 128×128（legacy 的"修复版"）
    #   grid_ratio=0.1875 → 256 出 48×48，与 v6/v7/R0 那些历史 run 逐位一致（复现用）
    # 只影响 legacy forward 的插值尺寸，**不新增/不改名任何参数**，旧 ckpt 照样加载。
    def __init__(self, grid_ratio: float = 0.25, grid_min: int = 8,
                 head: str = "legacy", dec_dim: int = 128, refine: str = "x2",
                 edge: bool = False, edge_g0: float = 0.5, head_mid: int = 0):
        super(NestedUNet, self).__init__()
        self.grid_ratio = float(grid_ratio)
        self.grid_min = int(grid_min)
        self.head_kind = str(head).lower()
        self.head_edge_g0 = float(edge_g0)
        self.head_mid = int(head_mid)
        self.head_edge = bool(edge)          # 只对 head="unet" 生效（legacy 走 Fusion_block）
        if self.head_kind not in ("unet", "legacy"):
            raise ValueError("head 只能是 'unet' / 'legacy'，收到 %r" % (head,))
        self.enc_embed_dims = [96, 192, 384, 768]

        # 注意构造顺序：legacy 分支保持原有顺序（decoder → norm → p/d/fusion → cls → i_net），
        # 这样 `state_dict()` 的键序与改前完全一致，历史 ckpt 仍可 strict 加载。
        if self.head_kind == "legacy":
            self.decoder = HamDecoder(enc_embed_dims=self.enc_embed_dims)

        self.norm_layer0 = LayerNorm(96, eps=1e-6, data_format="channels_first")
        self.norm_layer1 = LayerNorm(192, eps=1e-6, data_format="channels_first")
        self.norm_layer2 = LayerNorm(384, eps=1e-6, data_format="channels_first")
        self.norm_layer3 = LayerNorm(768, eps=1e-6, data_format="channels_first")

        if self.head_kind == "unet":
            # 只吃四级特征，其余（p_layer / d_layer / sobel / fusion / HamDecoder）全不建，
            # 省下 43M 参数与相应显存。
            self.head_unet = UNetDecoderHead(self.enc_embed_dims,
                                             dec_dim=int(dec_dim), refine=refine,
                                             edge=self.head_edge,
                                             edge_g0=self.head_edge_g0,
                                             head_mid=self.head_mid)
        else:
            self.p_layer2 = nn.Sequential(
                EnhancedForgeryAttention(dim=192, heads=2, reduction_ratio=4),
                FFBlock(dim=192),
                EnhancedForgeryAttention(dim=192, heads=2, reduction_ratio=4),
                FFBlock(dim=192),
                LayerNorm(192, eps=1e-6, data_format="channels_first")
            )
            self.attn_block2 = EnhancedForgeryAttention(dim=384, heads=4, reduction_ratio=2)
            self.compress_up_block2 = compress_up_block(384, 192)

            self.p_layer3 = nn.Sequential(
                nn.Conv2d(192, 384, kernel_size=1, bias=False),
                EnhancedForgeryAttention(dim=384, heads=4, reduction_ratio=4),  # 1
                FFBlock(dim=384),
                EnhancedForgeryAttention(dim=384, heads=4, reduction_ratio=4),
                FFBlock(dim=384),
                LayerNorm(384, eps=1e-6, data_format="channels_first"),
            )
            self.attn_block3 = EnhancedForgeryAttention(dim=768, heads=8, reduction_ratio=1)
            self.compress_up_block3 = compress_up_block(768, 384)

            self.compress_hier_feat = nn.Sequential(
                nn.Conv2d(
                    in_channels=1344,
                    out_channels=1344,  # //8
                    kernel_size=1,
                    stride=1,
                    padding=0, bias=False),
                nn.GELU(),
                nn.Conv2d(
                    in_channels=1344,
                    out_channels=384,  # config.DATASET.NUM_CLASSES,
                    kernel_size=1,  # extra.FINAL_CONV_KERNEL,
                    stride=1,
                    padding=0, bias=False),  # if extra.FINAL_CONV_KERNEL == 3 else 0
                LayerNorm(384, eps=1e-6, data_format="channels_first")
            )

            self.sobel1 = sobel_extra(96, 96, True)
            self.d_layer1 = nn.Sequential(
                FFBlock(dim=96),
                nn.Conv2d(96, 192, kernel_size=1, bias=False),
                LayerNorm(192, eps=1e-6, data_format="channels_first"),
            )

            self.sobel2 = sobel_extra(192, 192, True)
            self.d_layer2 = nn.Sequential(
                FFBlock(dim=192),
                nn.Conv2d(192, 384, kernel_size=1, bias=False),
                LayerNorm(384, eps=1e-6, data_format="channels_first")
            )

            self.sobel3 = sobel_extra(384, 384, True)
            self.d_layer3 = nn.Sequential(
                FFBlock(dim=384),
                LayerNorm(384, eps=1e-6, data_format="channels_first")
            )

            self.fusion_block = Fusion_block(384, 384)

            self.cls_conv = nn.Sequential(
                nn.Conv2d(sum(self.enc_embed_dims[1:]) // 8, 1, kernel_size=1, bias=False))  # //8 nn.Dropout2d(p=0.2),

        self.i_net = convnext_tiny()

    def forward(self, input):
        outputs = self.i_net(input)
        d_out = self.norm_layer0(outputs[0])
        outputs = outputs[1:]

        outputs[0] = self.norm_layer1(outputs[0])
        outputs[1] = self.norm_layer2(outputs[1])
        outputs[2] = self.norm_layer3(outputs[2])

        if self.head_kind == "unet":
            # 四级特征直接进解码头：/4(96) /8(192) /16(384) /32(768)
            logit = self.head_unet([d_out, outputs[0], outputs[1], outputs[2]])
            return resize(logit, size=input.shape[2:], mode='bilinear')

        p_out = self.p_layer2[0](outputs[0],
                                 self.compress_up_block2(self.attn_block2(outputs[1]), outputs[0].shape[2:]))
        p_out = self.p_layer2[1:](p_out)
        p_out = self.p_layer3[0](p_out)
        p_out = self.p_layer3[1](p_out, self.compress_up_block3(self.attn_block3(outputs[2]), p_out.shape[2:]))
        p_out = self.p_layer3[2:](p_out)

        d_out = resize(d_out, size=(d_out.shape[2] // 2, d_out.shape[3] // 2), mode='bilinear')
        d_out = self.d_layer1(self.sobel1(d_out)) + self.sobel2(outputs[0])
        d_out = self.d_layer2(d_out) + self.sobel3(resize(outputs[1], size=(d_out.shape[2:]), mode='bilinear'))
        d_out = self.d_layer3(d_out)

        # 输出网格按输入等比（见类注释）；group 修掉 48×48 的写死
        gh = max(self.grid_min, int(round(input.shape[2] * self.grid_ratio)))
        gw = max(self.grid_min, int(round(input.shape[3] * self.grid_ratio)))
        gh, gw = min(gh, input.shape[2]), min(gw, input.shape[3])
        outputs = [resize(output, size=(gh, gw), mode='bilinear') for output in outputs]
        outputs = torch.cat(outputs, dim=1)
        outputs = self.compress_hier_feat(outputs)

        p_out = resize(p_out, size=(gh, gw), mode='bilinear')
        d_out = resize(d_out, size=(gh, gw), mode='bilinear')
        outputs = self.fusion_block(p_out, outputs, d_out)

        # segmentation head
        output = self.decoder(outputs)
        output = self.cls_conv(output)
        output = resize(output, size=input.shape[2:], mode='bilinear')

        # projection head

        return output
