# -*- coding: utf-8 -*-
"""BiSF-Net architecture: bidirectional spatial-frequency extraction and fusion network."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import numbers
from einops import rearrange


def to_3d(x):
    """Reshape a 4D feature map into a 3D sequence."""
    return rearrange(x, 'b c h w -> b (h w) c')
def to_4d(x, h, w):
    """Reshape a 3D sequence back into a 4D feature map."""
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

class BiasFree_LayerNorm(nn.Module):
    """Bias-free LayerNorm."""

    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight
class WithBias_LayerNorm(nn.Module):
    """LayerNorm with bias."""

    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias
class LayerNorm(nn.Module):
    """LayerNorm wrapper for 4D feature maps."""

    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

class Mlp(nn.Module):
    """Standard MLP feed-forward network."""

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Mlpgated(nn.Module):
    """Gated MLP feed-forward network for 4D feature maps."""

    def __init__(self, dim, ffn_expansion_factor, bias):
        super(Mlpgated, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        if x.size(1) != self.project_in.in_channels:
            raise ValueError(f"Expected input channels {self.project_in.in_channels}, but got {x.size(1)}")
        x = self.project_in(x)  # [B, dim, H, W]→[B, 2×hidden, H, W]
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)  # [B, hidden, H, W]→[B, dim, H, W]
        return x


class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution (lightweight design)."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=bias
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=bias
        )

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x



class SEBlock(nn.Module):
    """Squeeze-and-excitation channel attention block."""

    def __init__(self, channel, reduction=16):
        super().__init__()
        self.reduction = max(reduction, 1)
        mid_channel = max(channel // self.reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, mid_channel, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channel, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        assert c == self.fc[0].in_features, f"SEBlock input channels {c} != fc expected {self.fc[0].in_features}"
        y = self.avg_pool(x).view(b, c)  # [B, C, 1, 1]→[B, C]
        y = self.fc(y).view(b, c, 1, 1)  # [B, C]→[B, C, 1, 1]
        return x * y.expand_as(x)


class SpatialFreqAttention(nn.Module):
    """Joint spatial-frequency attention module."""

    def __init__(self, dim):
        super().__init__()
        self.spatial_att = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        self.freq_att = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, spatial_feat, freq_mag):
        spatial_global = F.adaptive_avg_pool2d(spatial_feat, 1)  # [B, dim, 1, 1]
        spatial_weight = self.spatial_att(spatial_global)  # [B, dim, 1, 1]
        freq_global = F.adaptive_avg_pool2d(freq_mag, 1)  # [B, dim, 1, 1]
        freq_weight = self.freq_att(freq_global)  # [B, dim, 1, 1]

        spatial_out = spatial_feat * spatial_weight
        freq_mag_out = freq_mag * freq_weight
        return spatial_out, freq_mag_out




class UNetConvBlock(nn.Module):
    """UNet convolution block with half-instance normalization and depthwise separable convolutions."""

    def __init__(self, in_size, out_size, relu_slope=0.1, use_HIN=True):
        super(UNetConvBlock, self).__init__()
        self.identity = nn.Conv2d(in_size, out_size, 1, 1, 0)
        self.conv_1 = DepthwiseSeparableConv(in_size, out_size, kernel_size=3, padding=1, bias=True)
        self.relu_1 = nn.LeakyReLU(relu_slope, inplace=False)
        self.conv_2 = DepthwiseSeparableConv(out_size, out_size, kernel_size=3, padding=1, bias=True)
        self.relu_2 = nn.LeakyReLU(relu_slope, inplace=False)
        if use_HIN:
            self.norm = nn.InstanceNorm2d(out_size // 2, affine=True)
        self.use_HIN = use_HIN

    def forward(self, x):
        b, c, h, w = x.shape
        out = self.conv_1(x)
        if self.use_HIN:
            out_1, out_2 = torch.chunk(out, 2, dim=1)
            out = torch.cat([self.norm(out_1), out_2], dim=1)
        out = self.relu_1(out)
        out = self.relu_2(self.conv_2(out))
        out += self.identity(x)
        assert out.shape == (b, out.shape[1], h, w), f"UNetConvBlock output size mismatch: {out.shape}"
        return out

#===================================================================================
class InvBlock(nn.Module):
    """Invertible transform block with size checking."""

    def __init__(self, channel_num, channel_split_num, clamp=0.8):
        super(InvBlock, self).__init__()
        self.split_len1 = channel_split_num
        self.split_len2 = channel_num - channel_split_num
        self.clamp = clamp
        self.F = UNetConvBlock(self.split_len2, self.split_len1)
        self.G = UNetConvBlock(self.split_len1, self.split_len2)
        self.H = UNetConvBlock(self.split_len1, self.split_len2)

    def forward(self, x):
        x1 = x.narrow(1, 0, self.split_len1)
        x2 = x.narrow(1, self.split_len1, self.split_len2)
        y1 = x1 + self.F(x2)
        self.s = self.clamp * (torch.sigmoid(self.H(y1)) * 2 - 1)
        y2 = x2.mul(torch.exp(self.s)) + self.G(y1)
        out = torch.cat((y1, y2), 1)
        assert out.shape == x.shape, f"InvBlock output size mismatch: {out.shape} != {x.shape}"
        return out


class SpaBlock(nn.Module):
    """Spatial branch block."""

    def __init__(self, nc):
        super(SpaBlock, self).__init__()
        self.block = InvBlock(nc, nc // 2)

    def forward(self, x):
        yy = self.block(x)
        return x + yy

#===============================================================
class MagPhaseAttention(nn.Module):
    """Magnitude-phase attention with joint spatial-frequency attention."""

    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.softmax = nn.Softmax(dim=1)
        self.spatial_freq_att = SpatialFreqAttention(dim)

    def forward(self, mag, phase, spatial_feat):
        mag_att = self.conv1(mag)
        phase_att = self.conv2(phase)
        att = self.softmax(mag_att + phase_att)
        phase = phase * att + phase

        spatial_feat, mag = self.spatial_freq_att(spatial_feat, mag)
        return mag, phase, spatial_feat


class FreBlock(nn.Module):
    """Frequency branch block (lightweight, with attention)."""

    def __init__(self, nc):
        super(FreBlock, self).__init__()
        self.processmag = nn.Sequential(
            DepthwiseSeparableConv(nc, nc, kernel_size=1, padding=0),
            nn.LeakyReLU(0.1, inplace=True),
            DepthwiseSeparableConv(nc, nc, kernel_size=1, padding=0)
        )
        self.processpha = nn.Sequential(
            DepthwiseSeparableConv(nc, nc, kernel_size=1, padding=0),
            nn.LeakyReLU(0.1, inplace=True),
            DepthwiseSeparableConv(nc, nc, kernel_size=1, padding=0)
        )
        self.mag_phase_att = MagPhaseAttention(nc)

    def forward(self, x, spatial_feat):
        mag = torch.abs(x)
        pha = torch.angle(x)

        mag = self.processmag(mag)
        pha = self.processpha(pha)

        mag, pha, spatial_feat = self.mag_phase_att(mag, pha, spatial_feat)

        real = mag * torch.cos(pha)
        imag = mag * torch.sin(pha)
        x_out = torch.complex(real, imag)
        return x_out, spatial_feat


class AdaptiveFrequencySampler(nn.Module):
    """Adaptive frequency sampling module."""

    def __init__(self, nc, ratio_range=(0.5, 1.0)):
        super().__init__()
        self.ratio_range = ratio_range
        self.content_analyzer = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(nc, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.shape
        mag = torch.abs(x).float()
        ratio = self.content_analyzer(mag)
        ratio = self.ratio_range[0] + ratio * (self.ratio_range[1] - self.ratio_range[0])

        sampled_x = []
        for i in range(b):
            r = ratio[i].item()
            sample_h = max(1, int(h * r))
            sample_w = max(1, int(w * r))
            sampled = x[i:i + 1, :, :sample_h, :sample_w]
            sampled = F.pad(sampled, (0, w - sample_w, 0, h - sample_h))
            sampled_x.append(sampled)
        return torch.cat(sampled_x, dim=0)




class SFD(nn.Module):
    """Spatial-frequency dual-branch block (SFD block)."""

    def __init__(self, in_nc):
        super(SFD, self).__init__()
        self.spatial_process = SpaBlock(in_nc)
        self.frequency_process = FreBlock(in_nc)
        self.frequency_spatial = DepthwiseSeparableConv(in_nc, in_nc, kernel_size=3, padding=1)
        self.spatial_frequency = DepthwiseSeparableConv(in_nc, in_nc, kernel_size=3, padding=1)
        self.cat = DepthwiseSeparableConv(2 * in_nc, in_nc, kernel_size=1, padding=0)
        self.feedback = nn.Conv2d(in_nc, in_nc, kernel_size=1, bias=False)
        self.attention_gate = SEBlock(in_nc)

    def forward(self, x):
        xori = x
        b, c, H, W = x.shape

        x_spatial = self.spatial_process(x)
        spatial_feat = x_spatial

        x_down = F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=True)
        H_down, W_down = x_down.shape[2], x_down.shape[3]

        x_freq = torch.fft.rfft2(x_down, norm='backward')  # [B, C, H/2, W/2//2+1]

        spatial_guide = self.spatial_frequency(x_spatial)

        spatial_guide_down = F.interpolate(
            spatial_guide,
            size=(H_down, W_down),
            mode='bilinear',
            align_corners=True
        )  # [B, C, H/2, W/2]
        spatial_guide_freq = torch.fft.rfft2(spatial_guide_down, norm='backward')  # [B, C, H/2, W/2//2+1]
        x_freq = x_freq + spatial_guide_freq

        x_freq, spatial_feat = self.frequency_process(x_freq, spatial_feat)

        x_freq_spatial = torch.fft.irfft2(
            x_freq,
            s=(H_down, W_down),
            norm='backward'
        )  # [B, C, H/2, W/2]

        x_freq_spatial = F.interpolate(
            x_freq_spatial,
            size=(H, W),
            mode='bilinear',
            align_corners=True
        )  # [B, C, H, W]

        feedback = self.feedback(x_freq_spatial)
        x_spatial = x_spatial + self.attention_gate(feedback)

        x_spatial = self.attention_gate(x_spatial)
        xcat = torch.cat([x_spatial, x_freq_spatial], 1)
        x_out = self.cat(xcat)

        assert x_out.shape == xori.shape, \
            f"ProcessBlock output size mismatch: {x_out.shape} != {xori.shape}"
        return x_out + xori


class SFT(nn.Module):
    """Spatial feature transform module (lightweight)."""

    def __init__(self, nc):
        super(SFT, self).__init__()
        self.convmul = DepthwiseSeparableConv(nc, nc, kernel_size=3, padding=1)
        self.convadd = DepthwiseSeparableConv(nc, nc, kernel_size=3, padding=1)
        self.convfuse = DepthwiseSeparableConv(2 * nc, nc, kernel_size=1, padding=0)
        self.attention = SEBlock(nc)

    def forward(self, x, res):
        res = F.interpolate(res, size=x.shape[2:], mode='bilinear', align_corners=False)
        mul = self.convmul(res)
        add = self.convadd(res)
        fused = torch.cat([x, mul * x + add], 1)  # [B, 2×nc, H, W]
        fuse = self.convfuse(fused)  # [B, nc, H, W]
        return self.attention(fuse)


class HighNet(nn.Module):
    """High-frequency network (lightweight)."""

    def __init__(self, nc):
        super(HighNet, self).__init__()
        self.conv0 = nn.PixelUnshuffle(2)
        self.conv1 = SFD(12)
        self.conv3 = SFD(12)
        self.conv4 = SFD(12)
        self.conv6 = SFD(12)
        self.conv5 = nn.PixelShuffle(2)
        self.convout = DepthwiseSeparableConv(3, 3, kernel_size=3, padding=1)
        self.trans = DepthwiseSeparableConv(6, 32, kernel_size=1, padding=0)
        self.con_temp1 = DepthwiseSeparableConv(32, 32, kernel_size=3, padding=1)
        self.con_temp2 = DepthwiseSeparableConv(32, 32, kernel_size=3, padding=1)
        self.con_temp3 = DepthwiseSeparableConv(32, 3, kernel_size=3, padding=1)
        self.LeakyReLU = nn.LeakyReLU(0.1, inplace=False)

    def forward(self, x, y_down, y_down_amp, y_down_phase):
        x_ori = x
        x = self.conv0(x)  # [B,3,H,W]→[B,12,H/2,W/2]

        x1 = self.conv1(x)
        x3 = self.conv3(x1)
        x4 = self.conv4(x3)
        x6 = self.conv6(x4)
        x5 = self.conv5(x6)
        assert x5.shape == x_ori.shape, f"HighNet PixelShuffle size mismatch: {x5.shape} != {x_ori.shape}"

        xout_temp = self.convout(x5)
        y_down = F.interpolate(y_down, size=xout_temp.shape[2:], mode='bilinear', align_corners=False)
        y_aff = self.trans(torch.cat([y_down, xout_temp], 1))
        con_temp1 = self.con_temp1(y_aff)
        con_temp2 = self.con_temp2(con_temp1)
        xout = self.con_temp3(con_temp2)

        assert xout.shape == x_ori.shape, f"HighNet output size mismatch: {xout.shape} != {x_ori.shape}"
        return xout


class LowNet(nn.Module):
    """Low-frequency network (multi-scale)."""

    def __init__(self, in_nc, nc):
        super(LowNet, self).__init__()
        self.conv0 = DepthwiseSeparableConv(in_nc, nc, kernel_size=1, padding=0)
        self.conv1 = SFD(nc)
        self.downsample1 = nn.Conv2d(nc, nc * 2, stride=2, kernel_size=2, padding=0)
        self.conv2 = SFD(nc * 2)
        self.downsample2 = nn.Conv2d(nc * 2, nc * 3, stride=2, kernel_size=2, padding=0)
        self.conv3 = SFD(nc * 3)
        self.up1 = nn.ConvTranspose2d(nc * 5, nc * 2, 1, 1)
        self.conv4 = SFD(nc * 2)
        self.up2 = nn.ConvTranspose2d(nc * 3, nc * 1, 1, 1)
        self.conv5 = SFD(nc)
        self.convout = DepthwiseSeparableConv(nc, 12, kernel_size=1, padding=0)
        self.convoutfinal = DepthwiseSeparableConv(12, 3, kernel_size=1, padding=0)
        self.scale1_out = DepthwiseSeparableConv(nc, 12, kernel_size=1, padding=0)
        self.scale2_out = DepthwiseSeparableConv(nc * 2, 12, kernel_size=1, padding=0)
        self.transamp = DepthwiseSeparableConv(12, 12, kernel_size=1, padding=0)
        self.transpha = DepthwiseSeparableConv(12, 12, kernel_size=1, padding=0)

    def forward(self, x):
        b, c, H, W = x.shape
        x = self.conv0(x)  # [B, in_nc, H, W]→[B, nc, H, W]
        x01 = self.conv1(x)

        scale1_feat = self.scale1_out(x01)

        x1 = self.downsample1(x01)
        x12 = self.conv2(x1)

        scale2_feat = self.scale2_out(x12)
        x2 = self.downsample2(x12)
        x3 = self.conv3(x2)

        x3_up = F.interpolate(x3, size=(x12.shape[2], x12.shape[3]), mode='bilinear', align_corners=False)
        x34 = self.up1(torch.cat([x3_up, x12], 1))
        x4 = self.conv4(x34)

        x4_up = F.interpolate(x4, size=(x01.shape[2], x01.shape[3]), mode='bilinear', align_corners=False)
        x4 = self.up2(torch.cat([x4_up, x01], 1))
        x5 = self.conv5(x4)
        xout = self.convout(x5)

        xout_down = F.interpolate(xout, scale_factor=0.5, mode='bilinear', align_corners=False)
        xout_fre = torch.fft.rfft2(xout_down, norm='backward')
        xout_fre_amp, xout_fre_phase = torch.abs(xout_fre), torch.angle(xout_fre)
        xout_fre_amp = F.interpolate(xout_fre_amp, size=xout.shape[2:], mode='bilinear',
                                     align_corners=False)  # [B,12,H,W]
        xout_fre_phase = F.interpolate(xout_fre_phase, size=xout.shape[2:], mode='bilinear',
                                       align_corners=False)  # [B,12,H,W]

        xfinal = self.convoutfinal(xout)  # [B,12,H,W]→[B,3,H,W]
        assert xfinal.shape == (b, 3, H, W), f"LowNet output size mismatch: {xfinal.shape} != {(b, 3, H, W)}"

        return xfinal, self.transamp(xout_fre_amp), self.transpha(xout_fre_phase), scale1_feat, scale2_feat


class BiSFNet(nn.Module):
    """Bidirectional spatial-frequency interaction network (main network)."""

    def __init__(self, nc=16):
        super(BiSFNet, self).__init__()
        self.extract = DepthwiseSeparableConv(3, nc // 2, kernel_size=1, padding=0)
        self.lownet = LowNet(nc // 2, nc * 12)
        self.highnet = HighNet(nc)
        self.scale1_processor = SFD(12)
        self.scale1_processor2 = SFD(12)
        self.scale2_processor = SFD(12)
        self.scale2_processor2 = SFD(12)
        self.scale_fuse = DepthwiseSeparableConv(36, 12, kernel_size=1, padding=0)

    def forward(self, x):
        b, c, H, W = x.shape
        x_f = self.extract(x)
        x_f_down = F.interpolate(x_f, scale_factor=0.5, mode='bilinear', align_corners=False)  # [B,8,H/2,W/2]

        y_down, y_down_amp, y_down_phase, scale1_feat, scale2_feat = self.lownet(x_f_down)
        assert y_down.shape == (b, 3, x_f_down.shape[2], x_f_down.shape[3]), f"LowNet y_down size mismatch"

        target_size = scale1_feat.shape[2:]
        scale1_proc = self.scale1_processor(scale1_feat)
        scale1_proc = self.scale1_processor2(scale1_proc)
        scale2_feat_resized = F.interpolate(scale2_feat, size=target_size, mode='bilinear', align_corners=False)
        scale2_proc = self.scale2_processor(scale2_feat_resized)
        scale2_proc = self.scale2_processor2(scale2_proc)

        y_down_amp_aligned = F.interpolate(y_down_amp, size=target_size, mode='bilinear', align_corners=False)
        fuse_feat = torch.cat([y_down_amp_aligned, scale1_proc, scale2_proc], dim=1)
        y_down_amp_fused = self.scale_fuse(fuse_feat)

        y = self.highnet(x, y_down, y_down_amp_fused, y_down_phase)
        assert y.shape == x.shape, f"BiSFNet final output size mismatch: {y.shape} != {x.shape}"

        return y, y_down


if __name__ == '__main__':
    """Sanity check: verify input/output size compatibility."""
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    x = torch.randn(2, 3, 512, 512).to(device)
    model = BiSFNet().to(device)
    output, y_down = model(x)

    print(f"Input size: {x.shape}")
    print(f"Output size: {output.shape} (expected to match input)")
    print(f"Intermediate y_down size: {y_down.shape}")