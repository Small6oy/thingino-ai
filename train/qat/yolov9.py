# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""YOLOv9-T (v9-t) float detector, DFL/TAL loss, weight loader and OGX-ready ONNX exporter.

Matches the MIT-licensed WongKinYiu / MultimediaTechLab/YOLO v9-t architecture (v1.0-alpha
v9-t.pt, 31 layers: 0..22 Main + 23..30 PGI auxiliary branch) and exports layers 0..22 to
float ONNX with reparameterized RepConv blocks and only ops accepted by tools/onnx2ogx/convert.py:
  Conv (with SiLU fused from Sigmoid+Mul), Slice (axes=[1]), Concat, Add, MaxPool, AveragePool,
  nearest x2 Resize, and raw linear head Convs (box8, cls8, box16, cls16, box32, cls32).

Input: RGB 0..255 float32 (divided by 255.0 inside forward; ONNX input "images" is RGB 0..1).
Checks: python3 train/qat/yolov9.py [v9-t.pt] [--check]
"""
import math
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
BN_EPS = 1e-3
BN_MOM = 0.03
COCO = {'person': [0], 'pet': [15, 16], 'vehicle': [2, 3, 5, 7]}
TEACHERS = ('yolov9_s', 'yolov9_m', 'yolov9_c')
VARIANT_OF = {'yolov9_t': 't', 'yolov9_s': 's', 'yolov9_m': 'm', 'yolov9_c': 'c'}


def weights_path(variant='t'):
    """data/fetch_pretrained.py yolov9_<variant> puts it here (or set THINGINO_PRETRAINED)."""
    name = 'yolov9_' + variant
    fname = 'v9-%s.pt' % variant
    root = os.environ.get('THINGINO_PRETRAINED') or os.path.join(HERE, '..', 'cache', 'pretrained')
    p = os.path.join(root, name, fname)
    if not os.path.exists(p):
        raise SystemExit('%s weights not found: %s (python3 data/fetch_pretrained.py %s --only %s)' % (name, p, root, name))
    return p


def load_state(path):
    """Load v9-t.pt checkpoint -> {name: float32 tensor}."""
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(ck, dict) and 'state_dict' in ck:
        ck = {k.removeprefix('model.model.'): v for k, v in ck['state_dict'].items()}
    elif isinstance(ck, dict) and 'model' in ck and isinstance(ck['model'], dict):
        ck = ck['model']
    return {k: (v.float() if torch.is_floating_point(v) else v) for k, v in ck.items() if hasattr(v, 'shape')}


def fold_conv_bn(conv, bn, double=False):
    """Fold Conv2d (with optional bias) + BatchNorm2d -> (W, B) tensors.

    The fold runs in float64. The result is rounded to float32 unless `double`
    is set: callers that sum several folds (RepConv) round once, at the end."""
    W = conv.weight.detach().double()
    b = conv.bias.detach().double() if conv.bias is not None else torch.zeros(W.shape[0], dtype=torch.float64)
    g = bn.weight.detach().double()
    be = bn.bias.detach().double()
    mu = bn.running_mean.detach().double()
    var = bn.running_var.detach().double()
    k = g / torch.sqrt(var + bn.eps)
    Wf = W * k.view(-1, 1, 1, 1)
    bf = (b - mu) * k + be
    if double:
        return Wf, bf
    return Wf.float(), bf.float()


# ------------------------------------------------------------------ building blocks
T31_VARIANT = 'n_d'      # the arch 'yolov9n' (build_model.py --arch yolov9n): ReLU, T31 6-bit path
_ACT = ['silu']          # activation of the blocks built next: set by YOLOv9.__init__ from the variant's config


def _new_act():
    return nn.ReLU(inplace=True) if _ACT[0] == 'relu' else nn.SiLU(inplace=True)


class Conv(nn.Module):
    """Conv2d (no bias) + BatchNorm2d + SiLU (or Identity when activation=False)."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=None, groups=1, activation=True):
        super().__init__()
        if padding is None:
            padding = (kernel_size - 1) // 2 if isinstance(kernel_size, int) else tuple((k - 1) // 2 for k in kernel_size)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=BN_EPS, momentum=BN_MOM)
        self.act = _new_act() if activation else nn.Identity()
        self.has_act = bool(activation)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fused_wb(self, double=False):
        return fold_conv_bn(self.conv, self.bn, double)


class RepConv(nn.Module):
    """RepConv: 3x3 Conv(act=False) + 1x1 Conv(act=False) -> SiLU. Fuses to a single 3x3 Conv at ONNX export."""

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.act = _new_act()
        self.conv1 = Conv(in_channels, out_channels, kernel_size, padding=1, activation=False)
        self.conv2 = Conv(in_channels, out_channels, 1, padding=0, activation=False)

    def forward(self, x):
        return self.act(self.conv1(x) + self.conv2(x))

    def fused_wb(self):
        w3, b3 = self.conv1.fused_wb(double=True)    # float64 folds, one rounding after the sum
        w1, b1 = self.conv2.fused_wb(double=True)
        w = w3.clone()
        w[:, :, 1, 1] += w1[:, :, 0, 0]
        return w.float(), (b3 + b1).float()


class Bottleneck(nn.Module):
    """RepConv (3x3+1x1) -> Conv (3x3) with optional residual connection."""

    def __init__(self, in_channels, out_channels, residual=True):
        super().__init__()
        self.conv1 = RepConv(in_channels, out_channels, 3)
        self.conv2 = Conv(out_channels, out_channels, 3, padding=1)
        self.residual = residual and (in_channels == out_channels)

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        return x + y if self.residual else y


class RepNCSP(nn.Module):
    """CSP block with RepConv bottlenecks."""

    def __init__(self, in_channels, out_channels, repeat_num=3, csp_expand=0.5, align16=False):
        super().__init__()
        neck_channels = int(out_channels * csp_expand)
        if align16:                      # the T31 engine pads channels to 16 lanes: 8-wide convs cost as much as 16-wide
            neck_channels = max(16, (neck_channels + 15) // 16 * 16)
        self.conv1 = Conv(in_channels, neck_channels, 1, padding=0)
        self.conv2 = Conv(in_channels, neck_channels, 1, padding=0)
        self.conv3 = Conv(2 * neck_channels, out_channels, 1, padding=0)
        self.bottleneck = nn.Sequential(*[Bottleneck(neck_channels, neck_channels) for _ in range(repeat_num)])

    def forward(self, x):
        x1 = self.bottleneck(self.conv1(x))
        x2 = self.conv2(x)
        return self.conv3(torch.cat((x1, x2), dim=1))


class ELAN(nn.Module):
    """ELAN block: 1x1 split -> two 3x3 convs -> concat [x1, x2, x3, x4] -> 1x1."""

    def __init__(self, in_channels, out_channels, part_channels, process_channels=None):
        super().__init__()
        if process_channels is None:
            process_channels = part_channels // 2
        self.part_channels = part_channels
        self.conv1 = Conv(in_channels, part_channels, 1, padding=0)
        self.conv2 = Conv(part_channels // 2, process_channels, 3, padding=1)
        self.conv3 = Conv(process_channels, process_channels, 3, padding=1)
        self.conv4 = Conv(part_channels + 2 * process_channels, out_channels, 1, padding=0)

    def forward(self, x):
        x1, x2 = self.conv1(x).chunk(2, dim=1)
        x3 = self.conv2(x2)
        x4 = self.conv3(x3)
        return self.conv4(torch.cat([x1, x2, x3, x4], dim=1))


class RepNCSPELAN(nn.Module):
    """RepNCSPELAN block: 1x1 split -> two RepNCSP+Conv branches -> concat -> 1x1."""

    def __init__(self, in_channels, out_channels, part_channels, process_channels=None, repeat_num=3, align16=False):
        super().__init__()
        if process_channels is None:
            process_channels = part_channels // 2
        self.part_channels = part_channels
        self.conv1 = Conv(in_channels, part_channels, 1, padding=0)
        self.conv2 = nn.Sequential(
            RepNCSP(part_channels // 2, process_channels, repeat_num=repeat_num, align16=align16),
            Conv(process_channels, process_channels, 3, padding=1),
        )
        self.conv3 = nn.Sequential(
            RepNCSP(process_channels, process_channels, repeat_num=repeat_num, align16=align16),
            Conv(process_channels, process_channels, 3, padding=1),
        )
        self.conv4 = Conv(part_channels + 2 * process_channels, out_channels, 1, padding=0)

    def forward(self, x):
        x1, x2 = self.conv1(x).chunk(2, dim=1)
        x3 = self.conv2(x2)
        x4 = self.conv3(x3)
        return self.conv4(torch.cat([x1, x2, x3, x4], dim=1))


class AConv(nn.Module):
    """AvgPool2d(2, stride=1, pad=0) -> Conv(3x3, stride=2, pad=1)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=1, padding=0)
        self.conv = Conv(in_channels, out_channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(self.avg_pool(x))


class ADown(nn.Module):
    """AvgPool2d(2, s=1) -> split halves -> (3x3/2 conv, 3x3/2 maxpool + 1x1 conv) -> concat."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        half_in = in_channels // 2
        half_out = out_channels // 2
        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=1, padding=0)
        self.conv1 = Conv(half_in, half_out, kernel_size=3, stride=2, padding=1)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.conv2 = Conv(half_in, half_out, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x1, x2 = self.avg_pool(x).chunk(2, dim=1)
        return torch.cat((self.conv1(x1), self.conv2(self.max_pool(x2))), dim=1)


class CBLinear(nn.Module):
    """1x1 conv splitting output channels into multiple feature maps for auxiliary supervision."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, sum(out_channels), kernel_size=1, padding=0)
        self.out_channels = list(out_channels)

    def forward(self, x):
        return self.conv(x).split(self.out_channels, dim=1)


class CBFuse(nn.Module):
    """Interpolate indexed auxiliary splits to target size and sum with target."""

    def __init__(self, index):
        super().__init__()
        self.idx = list(index)

    def forward(self, x_list):
        target = x_list[-1]
        sz = target.shape[2:]
        res = [F.interpolate(x[pid], size=sz, mode='nearest') for pid, x in zip(self.idx, x_list[:-1])]
        return torch.stack(res + [target]).sum(dim=0)


class SPPELAN(nn.Module):
    """SPPELAN: 1x1 -> three sequential 5x5 stride-1 MaxPools -> concat 4 -> 1x1."""

    def __init__(self, in_channels, out_channels, neck_channels=None):
        super().__init__()
        neck_channels = neck_channels or out_channels // 2
        self.conv1 = Conv(in_channels, neck_channels, kernel_size=1, padding=0)
        self.pools = nn.ModuleList([nn.MaxPool2d(kernel_size=5, stride=1, padding=2) for _ in range(3)])
        self.conv5 = Conv(4 * neck_channels, out_channels, kernel_size=1, padding=0)

    def forward(self, x):
        features = [self.conv1(x)]
        for pool in self.pools:
            features.append(pool(features[-1]))
        return self.conv5(torch.cat(features, dim=1))


class UpSample(nn.Module):
    def __init__(self, scale_factor=2, mode='nearest'):
        super().__init__()
        self.UpSample = nn.Upsample(scale_factor=scale_factor, mode=mode)

    def forward(self, x):
        return self.UpSample(x)


class Concat(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return torch.cat(x, dim=self.dim)


class Detection(nn.Module):
    """Single-level YOLOv9 DFL head returning raw (box_logits [B, 4*reg_max, H, W], cls_logits [B, nc, H, W])."""

    def __init__(self, in_channels, num_classes, reg_max=16, anchor_neck=64, class_neck=80, light=False):
        super().__init__()
        groups = 1 if light else 4       # light (T31): the second conv is a 1x1 and nothing is grouped
        k2 = 1 if light else 3
        anchor_channels = 4 * reg_max
        self.anchor_conv = nn.Sequential(
            Conv(in_channels, anchor_neck, 3, padding=1),
            Conv(anchor_neck, anchor_neck, k2, padding=k2 // 2, groups=groups),
            nn.Conv2d(anchor_neck, anchor_channels, 1, groups=groups),
        )
        self.class_conv = nn.Sequential(
            Conv(in_channels, class_neck, 3, padding=1),
            Conv(class_neck, class_neck, k2, padding=k2 // 2),
            nn.Conv2d(class_neck, num_classes, 1),
        )
        self.anchor_conv[-1].bias.data.fill_(1.0)
        self.class_conv[-1].bias.data.fill_(-4.6)

    def forward(self, x):
        return self.anchor_conv(x), self.class_conv(x)


class MultiheadDetection(nn.Module):
    """3-scale Detection heads outputting flat [box8, cls8, box16, cls16, box32, cls32]."""

    def __init__(self, in_channels, num_classes, reg_max=16, class_neck=None, anchor_neck=None, light=False):
        super().__init__()
        if anchor_neck is None:
            anchor_neck = max(((in_channels[0] // 4 + 3) // 4) * 4, 4 * reg_max, reg_max)
        if class_neck is None:
            class_neck = max(in_channels[0], 80)
        self.heads = nn.ModuleList(
            [Detection(c, num_classes, reg_max=reg_max, anchor_neck=anchor_neck, class_neck=class_neck, light=light) for c in in_channels]
        )

    def forward(self, x_list):
        outs = []
        for x, head in zip(x_list, self.heads):
            box, cls = head(x)
            outs.extend((box, cls))
        return outs


# ------------------------------------------------------------------ full v9 models (t / s / m / c)
_V9_CFG = {
    't': dict(c0=16, c1=32, c2=32, c2p=32, elan2=True, down=AConv, rep=3,
              b=(64, 96, 128), d_up=(48, 64), cb=False),
    's': dict(c0=32, c1=64, c2=64, c2p=64, elan2=True, down=AConv, rep=3,
              b=(128, 192, 256), d_up=(96, 128), cb=False),
    # T31 candidates: ReLU (the 6-bit QSUM path), narrower, 1 repeat, slimmer heads (hn = anchor / class neck)
    'n_a': dict(c0=16, c1=32, c2=32, c2p=32, elan2=True, down=AConv, rep=1, act='relu', hn=(32, 32),
                b=(32, 64, 96), d_up=(32, 48), cb=False),
    'n_b': dict(c0=16, c1=32, c2=32, c2p=32, elan2=True, down=AConv, rep=1, act='relu', hn=(48, 48),
                b=(48, 80, 112), d_up=(40, 56), cb=False),
    'n_c': dict(c0=16, c1=32, c2=32, c2p=32, elan2=True, down=AConv, rep=1, act='relu', hn=(48, 48),
                b=(64, 96, 128), d_up=(48, 64), cb=False),
    'n_d': dict(c0=16, c1=32, c2=32, c2p=32, elan2=True, down=AConv, rep=1, act='relu', hn=(32, 32), light=True, align16=True,
                b=(32, 64, 96), d_up=(32, 48), cb=False),
    'n_e': dict(c0=16, c1=32, c2=32, c2p=32, elan2=True, down=AConv, rep=1, act='relu', hn=(32, 32), light=True, align16=True,
                b=(32, 96, 128), d_up=(32, 64), cb=False),
    'n_f': dict(c0=16, c1=32, c2=32, c2p=32, elan2=True, down=AConv, rep=1, act='relu', hn=(48, 48), light=True, align16=True,
                b=(64, 96, 128), d_up=(48, 64), cb=False),
    't_relu': dict(c0=16, c1=32, c2=32, c2p=32, elan2=True, down=AConv, rep=3, act='relu',
                   b=(64, 96, 128), d_up=(48, 64), cb=False),
    'm': dict(c0=32, c1=64, c2=128, c2p=128, elan2=False, down=AConv, rep=1,
              b=(240, 360, 480), d_up=(184, 240), cb=True, aux=(240, 360, 480), auxp=(240, 360, 480)),
    'c': dict(c0=64, c1=128, c2=256, c2p=128, elan2=False, down=ADown, rep=1,
              b=(512, 512, 512), d_up=(256, 512), p3=256, p3p=256, cb=True, aux=(512, 512, 512), auxp=(256, 512, 512)),
}


class YOLOv9(nn.Module):
    """YOLOv9 detector (variants 't', 's', 'm', 'c') matching MultimediaTechLab/YOLO v1.0-alpha.

    forward(img) expects RGB 0..255 float32 tensor.
    In training mode with use_aux=True: returns (main_outs, aux_outs).
    In eval mode (or use_aux=False): returns main_outs = [box8, cls8, box16, cls16, box32, cls32].
    """

    def __init__(self, num_classes, in_h=320, in_w=416, reg_max=16, use_aux=True, variant='t'):
        super().__init__()
        if variant not in _V9_CFG:
            raise ValueError('unknown YOLOv9 variant %r' % variant)
        cfg = _V9_CFG[variant]
        self.act = cfg.get('act', 'silu')
        _ACT[0] = self.act
        try:
            self._build(num_classes, in_h, in_w, reg_max, use_aux, variant, cfg)
        finally:
            _ACT[0] = 'silu'

    def _build(self, num_classes, in_h, in_w, reg_max, use_aux, variant, cfg):
        b3, b4, b5 = cfg['b']
        p3_out = cfg.get('p3', b3)
        p3_part = cfg.get('p3p', b3)
        d34, d45 = cfg['d_up']
        down, rep = cfg['down'], cfg['rep']
        hn = dict(anchor_neck=cfg['hn'][0], class_neck=cfg['hn'][1], light=cfg.get('light', False)) if 'hn' in cfg else {}
        al = cfg.get('align16', False)

        self.num_classes = num_classes
        self.in_h = in_h
        self.in_w = in_w
        self.reg_max = reg_max
        self.strides = [8, 16, 32]
        self.decode_type = 'dfl'
        self.use_aux = use_aux
        self.variant = variant
        self.has_cb_aux = cfg['cb']
        self.aux_head_idx = 38 if self.has_cb_aux else 30

        l2 = (ELAN(cfg['c1'], cfg['c2'], part_channels=cfg['c2p']) if cfg['elan2']
              else RepNCSPELAN(cfg['c1'], cfg['c2'], part_channels=cfg['c2p'], repeat_num=rep, align16=al))
        layers = [
            Conv(3, cfg['c0'], 3, stride=2, padding=1),                               # 0
            Conv(cfg['c0'], cfg['c1'], 3, stride=2, padding=1),                       # 1
            l2,                                                                       # 2
            down(cfg['c2'], p3_out),                                                  # 3
            RepNCSPELAN(p3_out, b3, part_channels=b3 if variant != 'c' else 256, repeat_num=rep, align16=al),  # 4 (B3)
            down(b3, b4),                                                             # 5
            RepNCSPELAN(b4, b4, part_channels=b4, repeat_num=rep, align16=al),                    # 6 (B4)
            down(b4, b5),                                                             # 7
            RepNCSPELAN(b5, b5, part_channels=b5, repeat_num=rep, align16=al),                    # 8 (B5)
            SPPELAN(b5, b5),                                                          # 9 (N3)
            UpSample(2, 'nearest'),                                                   # 10
            Concat(1),                                                                # 11 ([10, 6])
            RepNCSPELAN(b5 + b4, b4, part_channels=b4, repeat_num=rep, align16=al),               # 12 (N4)
            UpSample(2, 'nearest'),                                                   # 13
            Concat(1),                                                                # 14 ([13, 4])
            RepNCSPELAN(b4 + b3, p3_out, part_channels=p3_part, repeat_num=rep, align16=al),      # 15 (P3)
            down(p3_out, d34),                                                        # 16
            Concat(1),                                                                # 17 ([16, 12])
            RepNCSPELAN(d34 + b4, b4, part_channels=b4, repeat_num=rep, align16=al),              # 18 (P4)
            down(b4, d45),                                                            # 19
            Concat(1),                                                                # 20 ([19, 9])
            RepNCSPELAN(d45 + b5, b5, part_channels=b5, repeat_num=rep, align16=al),              # 21 (P5)
            MultiheadDetection([p3_out, b4, b5], num_classes, reg_max=reg_max, **hn),    # 22 (Main)
        ]
        if not self.has_cb_aux:
            layers.extend([
                SPPELAN(b5, b5),                                                      # 23 (A5)
                UpSample(2, 'nearest'),                                               # 24
                Concat(1),                                                            # 25 ([24, 6])
                RepNCSPELAN(b5 + b4, b4, part_channels=b4, repeat_num=rep, align16=al),           # 26 (A4)
                UpSample(2, 'nearest'),                                               # 27
                Concat(1),                                                            # 28 ([27, 4])
                RepNCSPELAN(b4 + b3, p3_out, part_channels=p3_part, repeat_num=rep, align16=al),  # 29 (A3)
                MultiheadDetection([p3_out, b4, b5], num_classes, reg_max=reg_max, **hn),   # 30 (AUX)
            ])
        else:
            a3, a4, a5 = cfg['aux']
            ap3, ap4, ap5 = cfg['auxp']
            layers.extend([
                CBLinear(b3, [p3_out]),                                               # 23 (R3)
                CBLinear(b4, [p3_out, b4]),                                           # 24 (R4)
                CBLinear(b5, [p3_out, b4, b5]),                                       # 25 (R5)
                Conv(3, cfg['c0'], 3, stride=2, padding=1),                           # 26
                Conv(cfg['c0'], cfg['c1'], 3, stride=2, padding=1),                   # 27
                RepNCSPELAN(cfg['c1'], cfg['c2'], part_channels=cfg['c2p'], repeat_num=rep, align16=al),  # 28
                down(cfg['c2'], p3_out),                                              # 29
                CBFuse([0, 0, 0]),                                                    # 30
                RepNCSPELAN(p3_out, a3, part_channels=ap3, repeat_num=rep, align16=al),           # 31 (A3)
                down(a3, b4),                                                         # 32
                CBFuse([1, 1]),                                                       # 33
                RepNCSPELAN(b4, a4, part_channels=ap4, repeat_num=rep, align16=al),               # 34 (A4)
                down(a4, b5),                                                         # 35
                CBFuse([2]),                                                          # 36
                RepNCSPELAN(b5, a5, part_channels=ap5, repeat_num=rep, align16=al),               # 37 (A5)
                MultiheadDetection([a3, a4, a5], num_classes, reg_max=reg_max, **hn),       # 38 (AUX)
            ])
        self.model = nn.ModuleList(layers)

    def _run_main(self, x01):
        m = self.model
        y0 = m[0](x01)
        y1 = m[1](y0)
        y2 = m[2](y1)
        b3 = m[4](m[3](y2))
        b4 = m[6](m[5](b3))
        b5 = m[8](m[7](b4))
        n3 = m[9](b5)
        n4 = m[12](m[11]([m[10](n3), b4]))
        p3 = m[15](m[14]([m[13](n4), b3]))
        p4 = m[18](m[17]([m[16](p3), n4]))
        p5 = m[21](m[20]([m[19](p4), n3]))
        main_outs = m[22]([p3, p4, p5])
        return main_outs, b3, b4, b5

    def forward(self, x):
        x01 = x / 255.0
        main_outs, b3, b4, b5 = self._run_main(x01)
        if self.training and self.use_aux:
            m = self.model
            if not self.has_cb_aux:
                a5 = m[23](b5)
                a4 = m[26](m[25]([m[24](a5), b4]))
                a3 = m[29](m[28]([m[27](a4), b3]))
                aux_outs = m[30]([a3, a4, a5])
            else:
                r3, r4, r5 = m[23](b3), m[24](b4), m[25](b5)
                z = m[29](m[28](m[27](m[26](x01))))
                a3 = m[31](m[30]([r3, r4, r5, z]))
                a4 = m[34](m[33]([r4, r5, m[32](a3)]))
                a5 = m[37](m[36]([r5, m[35](a4)]))
                aux_outs = m[38]([a3, a4, a5])
            return main_outs, aux_outs
        return main_outs


class YOLOv9T(YOLOv9):
    """YOLOv9-T alias for backwards compatibility."""

    def __init__(self, num_classes, in_h=320, in_w=416, reg_max=16, use_aux=True):
        super().__init__(num_classes, in_h, in_w, reg_max=reg_max, use_aux=use_aux, variant='t')


# ------------------------------------------------------------------ weight loading / init
def _init_cls_head(conv, W_coco, b_coco, classes, gen):
    """Map 80-class COCO class_conv.2 weights -> our classes."""
    W = torch.zeros(len(classes), W_coco.shape[1], 1, 1, dtype=W_coco.dtype)
    B = torch.full((len(classes),), -4.6, dtype=b_coco.dtype)
    std = float(W_coco.std()) * 0.1
    for k, name in enumerate(classes):
        src = COCO.get(name)
        if src:
            W[k] = W_coco[src].mean(0)
            B[k] = b_coco[src].mean()
        else:
            W[k] = torch.randn(W_coco.shape[1], 1, 1, generator=gen) * std
    conv.weight.copy_(W)
    conv.bias.copy_(B)


@torch.no_grad()
def from_yolov9(path, classes, in_h=320, in_w=416, seed=0, sd=None, variant='t'):
    """Build YOLOv9(variant) holding MIT v9-{t,s,m,c} COCO weights adapted to `classes`."""
    sd = sd if sd is not None else load_state(path)
    net = YOLOv9(len(classes), in_h, in_w, variant=variant)
    dst = net.state_dict()
    gen = torch.Generator().manual_seed(seed)

    # Verify all non-final-cls keys exist and match shapes
    missing, mismatched = [], []
    for k, v in dst.items():
        sk = k.removeprefix('model.')
        if sk.endswith('.class_conv.2.weight') or sk.endswith('.class_conv.2.bias'):
            if sk not in sd:
                missing.append(sk)
            continue
        if sk not in sd:
            missing.append(sk)
        elif tuple(sd[sk].shape) != tuple(v.shape):
            mismatched.append((sk, tuple(sd[sk].shape), tuple(v.shape)))
        else:
            dst[k].copy_(sd[sk])

    if missing or mismatched:
        raise RuntimeError('v9-%s weight mismatch: missing=%s mismatched=%s' % (variant, missing[:5], mismatched[:5]))
    net.load_state_dict(dst)

    for layer_idx in (22, net.aux_head_idx):
        for hi, head in enumerate(net.model[layer_idx].heads):
            p = '%d.heads.%d.class_conv.2.' % (layer_idx, hi)
            _init_cls_head(head.class_conv[2], sd[p + 'weight'], sd[p + 'bias'], classes, gen)
    return net


@torch.no_grad()
def scratch_float(classes, in_h=320, in_w=416, seed=0, variant='t'):
    """Randomly initialized YOLOv9 for training from scratch."""
    torch.manual_seed(seed)
    return YOLOv9(len(classes), in_h, in_w, variant=variant)


def build_teacher(size_or_path, classes, in_h=320, in_w=416, seed=0):
    """Build a YOLOv9 teacher ('yolov9_s', 'yolov9_m', 'yolov9_c', or a .pt path)."""
    if size_or_path in VARIANT_OF:
        v = VARIANT_OF[size_or_path]
        path = weights_path(v)
    else:
        path = size_or_path
        b = os.path.basename(path).lower()
        v = next((vv for vv in ('s', 'm', 'c', 't') if 'v9-' + vv in b or 'yolov9_' + vv in b), 'm')
    t = from_yolov9(path, classes, in_h, in_w, seed=seed, variant=v)
    t.source = os.path.basename(path)
    return t


# ------------------------------------------------------------------ DFL decode & TAL loss
_ANCHOR_CACHE = {}


def _grid_anchors(dev, in_h, in_w, strides=(8, 16, 32)):
    key = (str(dev), in_h, in_w, tuple(strides))
    cached = _ANCHOR_CACHE.get(key)
    if cached is not None:
        return cached
    anchors, scalers = [], []
    for s in strides:
        gh, gw = in_h // s, in_w // s
        gy, gx = torch.meshgrid(torch.arange(gh, device=dev), torch.arange(gw, device=dev), indexing='ij')
        anc = torch.stack((gx.reshape(-1) + 0.5, gy.reshape(-1) + 0.5), dim=-1) * float(s)
        anchors.append(anc)
        scalers.append(torch.full((gh * gw,), float(s), device=dev))
    res = (torch.cat(anchors, dim=0), torch.cat(scalers, dim=0))
    _ANCHOR_CACHE[key] = res
    return res


def _dfl_dist(box_logits, reg_max=16):
    """[B, N, 64] -> [B, N, 4] distances (l, t, r, b) in grid units via softmax expectation."""
    b, n, _ = box_logits.shape
    prob = F.softmax(box_logits.view(b, n, 4, reg_max), dim=-1)
    bins = torch.arange(reg_max, device=box_logits.device, dtype=prob.dtype)
    return (prob * bins).sum(dim=-1)


def _unpack_heads(outs, nc, reg_max=16, strides=(8, 16, 32)):
    """[box8, cls8, box16, cls16, box32, cls32] -> (pred_cls [B, N, nc], pred_anc [B, N, 4, reg_max], pred_box_xyxy [B, N, 4], anchor_grid, scaler)."""
    dev = outs[0].device
    b = outs[0].shape[0]
    in_h = outs[0].shape[2] * strides[0]
    in_w = outs[0].shape[3] * strides[0]
    anchor_grid, scaler = _grid_anchors(dev, in_h, in_w, strides)
    box_list, cls_list = [], []
    for l in range(len(strides)):
        bx = outs[2 * l].float().permute(0, 2, 3, 1).reshape(b, -1, 4 * reg_max)
        cl = outs[2 * l + 1].float().permute(0, 2, 3, 1).reshape(b, -1, nc)
        box_list.append(bx)
        cls_list.append(cl)
    pred_anc_raw = torch.cat(box_list, dim=1)
    pred_cls = torch.cat(cls_list, dim=1)
    dist = _dfl_dist(pred_anc_raw, reg_max=reg_max) * scaler.view(1, -1, 1)
    lt, rb = dist.chunk(2, dim=-1)
    pred_xyxy = torch.cat((anchor_grid[None] - lt, anchor_grid[None] + rb), dim=-1)
    return pred_cls, pred_anc_raw.view(b, -1, 4, reg_max), pred_xyxy, anchor_grid, scaler


@torch.no_grad()
def decode_dfl(outs, conf=0.05, nc=None, iou=0.45, reg_max=16, strides=(8, 16, 32)):
    """Decode DFL heads -> list per image of [M, 6] (x1, y1, x2, y2, score, cls) matching train.decode()."""
    from torchvision.ops import nms
    if isinstance(outs, tuple):
        outs = outs[0]
    if nc is None:
        nc = outs[1].shape[1]
    pred_cls, _, pred_xyxy, _, _ = _unpack_heads(outs, nc, reg_max=reg_max, strides=strides)
    scores_all = pred_cls.sigmoid()
    max_scores, cls_ids = scores_all.max(dim=-1)
    pred_xyxy = pred_xyxy.cpu()
    max_scores = max_scores.cpu()
    cls_ids = cls_ids.cpu()
    out = []
    for b in range(pred_xyxy.shape[0]):
        m = max_scores[b] > conf
        if not m.any():
            out.append(torch.zeros((0, 6)))
            continue
        boxes = pred_xyxy[b][m]
        sc = max_scores[b][m]
        cl = cls_ids[b][m]
        keep = []
        for c in range(nc):
            cm = cl == c
            if cm.any():
                bc, sc_c = boxes[cm], sc[cm]
                k = nms(bc, sc_c, iou)[:100]
                keep.append(torch.cat((bc[k], sc_c[k, None], torch.full((len(k), 1), float(c))), dim=1))
        out.append(torch.cat(keep) if keep else torch.zeros((0, 6)))
    return out


def _ciou_diag(b1, b2, eps=1e-7):
    """Element-wise CIoU for matched pairs b1, b2: [M, 4] xyxy."""
    ix1 = torch.max(b1[:, 0], b2[:, 0])
    iy1 = torch.max(b1[:, 1], b2[:, 1])
    ix2 = torch.min(b1[:, 2], b2[:, 2])
    iy2 = torch.min(b1[:, 3], b2[:, 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    a1 = (b1[:, 2] - b1[:, 0]).clamp(min=0) * (b1[:, 3] - b1[:, 1]).clamp(min=0)
    a2 = (b2[:, 2] - b2[:, 0]).clamp(min=0) * (b2[:, 3] - b2[:, 1]).clamp(min=0)
    iou = inter / (a1 + a2 - inter + eps)
    cx1, cy1 = (b1[:, 0] + b1[:, 2]) * 0.5, (b1[:, 1] + b1[:, 3]) * 0.5
    cx2, cy2 = (b2[:, 0] + b2[:, 2]) * 0.5, (b2[:, 1] + b2[:, 3]) * 0.5
    rho2 = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2
    cw = torch.max(b1[:, 2], b2[:, 2]) - torch.min(b1[:, 0], b2[:, 0])
    ch = torch.max(b1[:, 3], b2[:, 3]) - torch.min(b1[:, 1], b2[:, 1])
    c2 = cw ** 2 + ch ** 2 + eps
    w1, h1 = (b1[:, 2] - b1[:, 0]).clamp(min=eps), (b1[:, 3] - b1[:, 1]).clamp(min=eps)
    w2, h2 = (b2[:, 2] - b2[:, 0]).clamp(min=eps), (b2[:, 3] - b2[:, 1]).clamp(min=eps)
    v = (4.0 / (math.pi ** 2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)) ** 2
    with torch.no_grad():
        alpha = v / (v - iou + 1.0 + eps)
    return iou - (rho2 / c2 + v * alpha)


def _iou_matrix(gt_xyxy, pred_xyxy, eps=1e-7):
    """gt_xyxy: [B, T, 4], pred_xyxy: [B, N, 4] -> [B, T, N] IoU."""
    g = gt_xyxy.unsqueeze(2)
    p = pred_xyxy.unsqueeze(1)
    ix1 = torch.max(g[..., 0], p[..., 0])
    iy1 = torch.max(g[..., 1], p[..., 1])
    ix2 = torch.min(g[..., 2], p[..., 2])
    iy2 = torch.min(g[..., 3], p[..., 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    ag = (g[..., 2] - g[..., 0]).clamp(min=0) * (g[..., 3] - g[..., 1]).clamp(min=0)
    ap = (p[..., 2] - p[..., 0]).clamp(min=0) * (p[..., 3] - p[..., 1]).clamp(min=0)
    return inter / (ag + ap - inter + eps)


def _tal_assign(gt_cls, gt_xyxy, gt_valid, pred_cls, pred_xyxy, anchor_grid, scaler, nc, reg_max=16, topk=10):
    """Vectorized Task-Aligned Assigner (alpha=0.5, beta=6.0).

    Returns (target_cls [B, N, nc], target_xyxy [B, N, 4], fg_mask [B, N]).
    """
    b, n, _ = pred_cls.shape
    t = gt_xyxy.shape[1]
    dev = pred_cls.device
    if t == 0 or not gt_valid.any():
        return (torch.zeros((b, n, nc), device=dev),
                torch.zeros((b, n, 4), device=dev),
                torch.zeros((b, n), dtype=torch.bool, device=dev))

    with torch.no_grad():
        # Check anchor center inside gt box and distance <= reg_max - 1.01
        ax, ay = anchor_grid[:, 0].view(1, 1, n), anchor_grid[:, 1].view(1, 1, n)
        x1, y1, x2, y2 = gt_xyxy.unbind(-1)
        lt_rb = torch.stack((ax - x1[..., None], ay - y1[..., None],
                             x2[..., None] - ax, y2[..., None] - ay), dim=-1) / scaler.view(1, 1, n, 1)
        in_box = (lt_rb.amin(dim=-1) >= 0) & (lt_rb.amax(dim=-1) <= reg_max - 1.01)
        in_box = in_box & gt_valid[:, :, None]

        ious = _iou_matrix(gt_xyxy, pred_xyxy).clamp(0.0, 1.0)
        probs = pred_cls.sigmoid().transpose(1, 2)  # [B, nc, N]
        cls_scores = torch.gather(probs, 1, gt_cls.clamp(0, nc - 1).unsqueeze(-1).expand(-1, -1, n))
        align_metric = (cls_scores ** 0.5) * (ious ** 6.0)
        align_metric = align_metric * gt_valid[:, :, None]

        k = min(topk, n)
        topk_vals, topk_idx = (align_metric * in_box).topk(k, dim=-1)
        topk_mask = torch.zeros_like(align_metric, dtype=torch.bool)
        topk_mask.scatter_(-1, topk_idx, topk_vals > 0)

        # Ensure every valid target gets at least one anchor if it has positive alignment
        best_val, best_idx = align_metric.max(dim=-1)
        no_anchor = (topk_mask.sum(dim=-1) == 0) & gt_valid & (best_val > 0)
        if no_anchor.any():
            fallback = torch.zeros_like(topk_mask)
            fallback.scatter_(-1, best_idx.unsqueeze(-1), True)
            topk_mask = torch.where(no_anchor.unsqueeze(-1), fallback, topk_mask)

        # Resolve anchors matched to multiple ground-truth boxes by highest IoU
        multi = topk_mask.sum(dim=1, keepdim=True) > 1
        if multi.any():
            best_gt = (ious * topk_mask).argmax(dim=1, keepdim=True)
            one_gt = torch.zeros_like(topk_mask)
            one_gt.scatter_(1, best_gt, True)
            topk_mask = torch.where(multi, one_gt, topk_mask)

        fg_mask = topk_mask.any(dim=1)
        matched_gt = topk_mask.to(torch.uint8).argmax(dim=1)  # [B, N]

        target_xyxy = torch.gather(gt_xyxy, 1, matched_gt.unsqueeze(-1).expand(-1, -1, 4))
        matched_cls = torch.gather(gt_cls.clamp(0, nc - 1), 1, matched_gt)
        target_cls = torch.zeros((b, n, nc), device=dev)
        target_cls.scatter_(-1, matched_cls.unsqueeze(-1), 1.0)

        # Soft target normalization
        masked_metric = align_metric * topk_mask
        masked_iou = ious * topk_mask
        max_metric = masked_metric.amax(dim=-1, keepdim=True).clamp_min(1e-9)
        max_iou = masked_iou.amax(dim=-1, keepdim=True)
        norm = (masked_metric / max_metric) * max_iou
        norm_per_anchor = torch.gather(norm.transpose(1, 2), 2, matched_gt.unsqueeze(-1))
        target_cls = target_cls * norm_per_anchor * fg_mask.unsqueeze(-1)
    return target_cls, target_xyxy, fg_mask


def _single_head_loss(outs, gt_cls, gt_xyxy, gt_valid, nc, reg_max=16, strides=(8, 16, 32)):
    """Compute (loss_iou, loss_dfl, loss_cls) for one 6-tensor head set."""
    pred_cls, pred_anc, pred_xyxy, anchor_grid, scaler = _unpack_heads(outs, nc, reg_max=reg_max, strides=strides)
    target_cls, target_xyxy, fg_mask = _tal_assign(
        gt_cls, gt_xyxy, gt_valid, pred_cls.detach(), pred_xyxy.detach(), anchor_grid, scaler, nc, reg_max=reg_max
    )
    cls_norm = target_cls.sum().clamp_min(1.0)
    loss_cls = F.binary_cross_entropy_with_logits(pred_cls, target_cls, reduction='sum') / cls_norm

    if not fg_mask.any():
        zero = pred_cls.sum() * 0.0
        return zero, zero, loss_cls

    box_weight = target_cls.sum(dim=-1)[fg_mask]
    s_fg = scaler.view(1, -1).expand_as(fg_mask)[fg_mask]
    p_box = pred_xyxy[fg_mask] / s_fg.unsqueeze(-1)
    t_box = target_xyxy[fg_mask] / s_fg.unsqueeze(-1)
    loss_iou = ((1.0 - _ciou_diag(p_box, t_box)) * box_weight).sum() / cls_norm

    anc_norm = (anchor_grid / scaler.unsqueeze(-1)).view(1, -1, 2).expand(pred_cls.shape[0], -1, 2)[fg_mask]
    t_dist = torch.cat((anc_norm - t_box[:, :2], t_box[:, 2:] - anc_norm), dim=-1).clamp(0.0, reg_max - 1.01)
    p_anc = pred_anc[fg_mask].reshape(-1, reg_max)
    td = t_dist.reshape(-1)
    tl = td.floor()
    tr = tl + 1.0
    wl = tr - td
    wr = td - tl
    dfl = (F.cross_entropy(p_anc, tl.long(), reduction='none') * wl
           + F.cross_entropy(p_anc, tr.long().clamp_max(reg_max - 1), reduction='none') * wr)
    loss_dfl = (dfl.view(-1, 4).mean(dim=-1) * box_weight).sum() / cls_norm
    return loss_iou, loss_dfl, loss_cls


def _pack_targets(targets, b, dev):
    """targets [M, 6] (img_idx, cls, cx, cy, w, h) -> per image, padded to the largest count:
    gt_cls [b, T] long, gt_xyxy [b, T, 4] float32, gt_valid [b, T] bool. Image i's rows keep their order;
    rows whose img_idx is not one of 0..b-1 are dropped.

    One host sync (T) and a fixed number of kernels: a loop over the images with a .item() per image
    stalls the CPU until the GPU catches up b times per step, and the step is CPU-bound."""
    if not len(targets):
        return (torch.zeros((b, 0), dtype=torch.long, device=dev),
                torch.zeros((b, 0, 4), dtype=torch.float32, device=dev),
                torch.zeros((b, 0), dtype=torch.bool, device=dev))
    targets = targets.to(dev)
    img = targets[:, 0].long()
    keep = (img >= 0) & (img < b) & (targets[:, 0] == img)
    img = torch.where(keep, img, torch.full_like(img, b))     # dropped rows go to a spare image b, cut below
    cnt = torch.bincount(img, minlength=b + 1)
    t_max = int(cnt[:b].max())                                # the one sync
    order = torch.argsort(img, stable=True)                   # stable: each image's rows keep their order
    t, img, keep = targets[order], img[order], keep[order]
    pos = torch.arange(len(t), device=dev) - (torch.cumsum(cnt, 0) - cnt)[img]
    pos = torch.where(keep, pos, torch.zeros_like(pos))
    n = max(t_max, 1)
    gt_cls = torch.zeros((b + 1, n), dtype=torch.long, device=dev)
    gt_xyxy = torch.zeros((b + 1, n, 4), dtype=torch.float32, device=dev)
    gt_valid = torch.zeros((b + 1, n), dtype=torch.bool, device=dev)
    cx, cy, w, h = t[:, 2], t[:, 3], t[:, 4], t[:, 5]
    gt_cls[img, pos] = t[:, 1].long()
    gt_xyxy[img, pos] = torch.stack((cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5), dim=-1).to(gt_xyxy.dtype)
    gt_valid[img, pos] = keep
    return gt_cls[:b, :t_max], gt_xyxy[:b, :t_max], gt_valid[:b, :t_max]


def yolov9_loss(outs, targets, nc, min_box=12, reg_max=16, strides=(8, 16, 32), aux_w=0.25):
    """YOLOv9 PGI + TAL + CIoU + DFL + BCE loss.

    outs: (main_outs, aux_outs) or main_outs.
    targets: [M, 6] (img_idx, cls, cx, cy, w, h) in pixels.
    Returns (total_loss, detached_3vec[lbox, ldfl, lcls]).
    """
    if isinstance(outs, tuple):
        main_outs, aux_outs = outs
    else:
        main_outs, aux_outs = outs, None
    b = main_outs[0].shape[0]
    dev = main_outs[0].device

    if len(targets):
        ok = (torch.isfinite(targets).all(1) & (targets[:, 1] >= 0) & (targets[:, 1] < nc)
              & (targets[:, 4] > 0) & (targets[:, 5] > 0))
        if min_box > 0:
            ok = ok & ((targets[:, 4] * targets[:, 5]).sqrt() >= min_box)
        targets = targets[ok]

    gt_cls, gt_xyxy, gt_valid = _pack_targets(targets, b, dev)

    m_iou, m_dfl, m_cls = _single_head_loss(main_outs, gt_cls, gt_xyxy, gt_valid, nc, reg_max=reg_max, strides=strides)
    if aux_outs is not None:
        a_iou, a_dfl, a_cls = _single_head_loss(aux_outs, gt_cls, gt_xyxy, gt_valid, nc, reg_max=reg_max, strides=strides)
        l_iou = 7.5 * (m_iou + aux_w * a_iou)
        l_dfl = 1.5 * (m_dfl + aux_w * a_dfl)
        l_cls = 0.5 * (m_cls + aux_w * a_cls)
    else:
        l_iou = 7.5 * m_iou
        l_dfl = 1.5 * m_dfl
        l_cls = 0.5 * m_cls
    total = l_iou + l_dfl + l_cls
    return total, torch.stack((l_iou.detach(), l_dfl.detach(), l_cls.detach()))


def _kd_head_loss(pred_outs, touts, reg_max=16, T=2.0):
    """Per-head DFL KL + soft class BCE distillation between 6-tensor student and teacher outputs."""
    dev = pred_outs[0].device
    l_cls = torch.zeros((), device=dev)
    l_dfl = torch.zeros((), device=dev)
    for l in range(3):
        sb = pred_outs[2 * l].float()
        sc = pred_outs[2 * l + 1].float()
        tb = touts[2 * l].detach().float()
        tc = touts[2 * l + 1].detach().float()
        tp = tc.sigmoid()
        l_cls = l_cls + F.binary_cross_entropy_with_logits(sc, tp, reduction='sum') / tp.sum().clamp_min(1.0)
        b, _, h, w_h = sb.shape
        log_ps = F.log_softmax(sb.view(b, 4, reg_max, h, w_h) / T, dim=2)
        pt = F.softmax(tb.view(b, 4, reg_max, h, w_h) / T, dim=2)
        kl = F.kl_div(log_ps, pt, reduction='none').sum(dim=2).mean(dim=1) * (T * T)
        fg_w = tp.max(dim=1).values
        l_dfl = l_dfl + (kl * fg_w).sum() / fg_w.sum().clamp_min(1.0)
    return l_dfl, l_cls


def kd_loss_dfl(outs, touts, nc=None, reg_max=16, T=2.0, aux_w=0.25):
    """YOLOv9 DFL + class distillation loss matching train/qat/train.py kd_loss style."""
    if isinstance(outs, tuple):
        main_outs, aux_outs = outs
    else:
        main_outs, aux_outs = outs, None
    m_dfl, m_cls = _kd_head_loss(main_outs, touts, reg_max=reg_max, T=T)
    if aux_outs is not None:
        a_dfl, a_cls = _kd_head_loss(aux_outs, touts, reg_max=reg_max, T=T)
        l_dfl = 1.5 * (m_dfl + aux_w * a_dfl)
        l_cls = 0.5 * (m_cls + aux_w * a_cls)
    else:
        l_dfl = 1.5 * m_dfl
        l_cls = 0.5 * m_cls
    return l_dfl + l_cls, torch.stack((l_dfl.detach(), l_cls.detach()))


# ------------------------------------------------------------------ YOLOv9 teacher for anchor-head students
def v9_to_anchor_heads(outs, anchors, nc, reg_max=16, strides=(8, 16, 32)):
    """YOLOv9 raw heads [box8, cls8, box16, cls16, box32, cls32] -> {stride: (N, 3*(5+nc), gh, gw)} logits in the
    YOLOv5/YOLOX anchor parameterisation of train.decode, so train.kd_loss can distil them into an anchor-based
    student (yoloxn, yoloxt, mnv4n) unchanged.
      box:   the teacher's DFL box (expected ltrb distances), re-expressed per anchor as the student's sigmoid
             outputs (x, y: offset in the cell; w, h: sqrt(size / anchor) / 2), clamped to the range the student can reach.
      obj:   the teacher has no objectness; its best class probability stands in, for the anchors whose size
             is within 4x of the teacher box (the YOLOv5 assignment rule), else 0.
      class: p_c / max p, so the student's obj x cls product reproduces the teacher's class score."""
    heads = {}
    for l, s in enumerate(strides):
        box = outs[2 * l].float()
        cls = outs[2 * l + 1].float()
        n, _, gh, gw = cls.shape
        dist = (F.softmax(box.view(n, 4, reg_max, gh, gw), dim=2)
                * torch.arange(reg_max, device=box.device, dtype=box.dtype).view(1, 1, -1, 1, 1)).sum(2) * s
        gy, gx = torch.meshgrid(torch.arange(gh, device=box.device, dtype=box.dtype),
                                torch.arange(gw, device=box.device, dtype=box.dtype), indexing='ij')
        x1 = (gx + 0.5) * s - dist[:, 0]; y1 = (gy + 0.5) * s - dist[:, 1]
        x2 = (gx + 0.5) * s + dist[:, 2]; y2 = (gy + 0.5) * s + dist[:, 3]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        bw, bh = (x2 - x1).clamp_min(1e-3), (y2 - y1).clamp_min(1e-3)
        p = cls.sigmoid()
        pmax = p.max(1, keepdim=True).values                                  # N,1,gh,gw
        cprob = p / pmax.clamp_min(1e-6)
        sx = ((cx / s - gx + 0.5) / 2).clamp(0, 1).unsqueeze(1)
        sy = ((cy / s - gy + 0.5) / 2).clamp(0, 1).unsqueeze(1)
        per_anchor = []
        for aw, ah in anchors[s]:
            rw, rh = bw / aw, bh / ah
            match = ((rw < 4) & (rw > 0.25) & (rh < 4) & (rh > 0.25)).unsqueeze(1).to(p.dtype)
            sw = (rw.sqrt() / 2).clamp(0, 1).unsqueeze(1)
            sh = (rh.sqrt() / 2).clamp(0, 1).unsqueeze(1)
            t = torch.cat((sx, sy, sw, sh, pmax * match, cprob), dim=1)       # N,5+nc,gh,gw as probabilities
            per_anchor.append(torch.logit(t.clamp(1e-6, 1 - 1e-6)))
        heads[s] = torch.stack(per_anchor, dim=1).reshape(n, 3 * (5 + nc), gh, gw)
    return heads


class AnchorTeacher(nn.Module):
    """A YOLOv9 net as a distillation teacher for an anchor-head student: forward gives the three head tensors
    of v9_to_anchor_heads in stride order, so train.head_dict / teacher_outs / kd_loss treat it like a YOLOX teacher."""

    def __init__(self, net, anchors, nc):
        super().__init__()
        self.net = net
        self.anchors = {int(s): [tuple(a) for a in v] for s, v in anchors.items()}
        self.nc = nc
        self.strides = list(net.strides)
        self.reg_max = net.reg_max
        self.source = getattr(net, 'source', 'yolov9')

    def forward(self, x):
        outs = self.net(x)
        if isinstance(outs, tuple):
            outs = outs[0]
        h = v9_to_anchor_heads(outs, self.anchors, self.nc, self.reg_max, self.strides)
        return [h[s] for s in self.strides]


# ------------------------------------------------------------------ ONNX export (OGX-safe)
def build_onnx_yolov9(net, in_h, in_w):
    """Build float ONNX (layers 0..22) with fused RepConv & BN and only OGX-supported ops."""
    import onnx
    from onnx import helper, numpy_helper, shape_inference, TensorProto

    assert getattr(net, 'variant', 't') in ('t', 's', 'n_a', 'n_b', 'n_c', 'n_d', 'n_e', 'n_f', 't_relu'), 'ONNX export supports yolov9t / yolov9s / the ReLU n variants only'
    relu = getattr(net, 'act', 'silu') == 'relu'

    net = net.eval().cpu()
    nodes, inits = [], []
    seen = set()

    def const(name, arr, dtype=np.float32):
        if name in seen:
            return name
        seen.add(name)
        inits.append(numpy_helper.from_array(np.asarray(arr, dtype=dtype), name))
        return name

    def emit_conv(tag, x, W, B, stride=1, pad=0, group=1, act=True, out_name=None):
        Wn = W.detach().float().cpu().numpy()
        Bn = B.detach().float().cpu().numpy()
        w_name = const(tag + '.w', Wn)
        b_name = const(tag + '.b', Bn)
        kh, kw = int(Wn.shape[2]), int(Wn.shape[3])
        conv_out = out_name if (out_name and not act) else (tag + '.conv')
        nodes.append(helper.make_node(
            'Conv', [x, w_name, b_name], [conv_out], name=tag,
            dilations=[1, 1], group=int(group), kernel_shape=[kh, kw],
            pads=[pad, pad, pad, pad], strides=[stride, stride],
        ))
        if not act:
            return conv_out
        if relu:
            relu_out = out_name or (tag + '.act')
            nodes.append(helper.make_node('Relu', [conv_out], [relu_out], name=tag + '_relu'))
            return relu_out
        sig_out = tag + '.sig'
        mul_out = out_name or (tag + '.act')
        nodes.append(helper.make_node('Sigmoid', [conv_out], [sig_out], name=tag + '_sig'))
        nodes.append(helper.make_node('Mul', [conv_out, sig_out], [mul_out], name=tag + '_mul'))
        return mul_out

    def emit_conv_mod(tag, x, mod):
        W, B = mod.fused_wb()
        pad = mod.conv.padding[0] if isinstance(mod.conv.padding, tuple) else int(mod.conv.padding)
        stride = mod.conv.stride[0] if isinstance(mod.conv.stride, tuple) else int(mod.conv.stride)
        return emit_conv(tag, x, W, B, stride=stride, pad=pad, group=mod.conv.groups, act=mod.has_act)

    def emit_repconv(tag, x, mod):
        W, B = mod.fused_wb()
        return emit_conv(tag, x, W, B, stride=1, pad=1, group=1, act=True)

    def emit_slice(tag, x, c0, c1):
        s_n = const(tag + '.starts', [c0], np.int64)
        e_n = const(tag + '.ends', [c1], np.int64)
        a_n = const(tag + '.axes', [1], np.int64)
        out = tag + '.out'
        nodes.append(helper.make_node('Slice', [x, s_n, e_n, a_n], [out], name=tag))
        return out

    def emit_concat(tag, xs):
        out = tag + '.cat'
        nodes.append(helper.make_node('Concat', list(xs), [out], name=tag, axis=1))
        return out

    def emit_repncsp(tag, x, mod):
        x1 = emit_conv_mod(tag + '.c1', x, mod.conv1)
        for bi, b in enumerate(mod.bottleneck):
            bt = '%s.b%d' % (tag, bi)
            h = emit_repconv(bt + '.c1', x1, b.conv1)
            h = emit_conv_mod(bt + '.c2', h, b.conv2)
            if b.residual:
                r_out = bt + '.add'
                nodes.append(helper.make_node('Add', [x1, h], [r_out], name=bt + '_add'))
                x1 = r_out
            else:
                x1 = h
        x2 = emit_conv_mod(tag + '.c2', x, mod.conv2)
        cat = emit_concat(tag + '.cat', [x1, x2])
        return emit_conv_mod(tag + '.c3', cat, mod.conv3)

    def emit_elan(tag, x, mod):
        c1 = emit_conv_mod(tag + '.c1', x, mod.conv1)
        half = mod.part_channels // 2
        x1 = emit_slice(tag + '.s0', c1, 0, half)
        x2 = emit_slice(tag + '.s1', c1, half, mod.part_channels)
        x3 = emit_conv_mod(tag + '.c2', x2, mod.conv2)
        x4 = emit_conv_mod(tag + '.c3', x3, mod.conv3)
        cat = emit_concat(tag + '.cat', [x1, x2, x3, x4])
        return emit_conv_mod(tag + '.c4', cat, mod.conv4)

    def emit_repncspelan(tag, x, mod):
        c1 = emit_conv_mod(tag + '.c1', x, mod.conv1)
        half = mod.part_channels // 2
        x1 = emit_slice(tag + '.s0', c1, 0, half)
        x2 = emit_slice(tag + '.s1', c1, half, mod.part_channels)
        x3 = emit_repncsp(tag + '.c2_csp', x2, mod.conv2[0])
        x3 = emit_conv_mod(tag + '.c2_cv', x3, mod.conv2[1])
        x4 = emit_repncsp(tag + '.c3_csp', x3, mod.conv3[0])
        x4 = emit_conv_mod(tag + '.c3_cv', x4, mod.conv3[1])
        cat = emit_concat(tag + '.cat', [x1, x2, x3, x4])
        return emit_conv_mod(tag + '.c4', cat, mod.conv4)

    def emit_aconv(tag, x, mod):
        ap = tag + '.avg'
        nodes.append(helper.make_node(
            'AveragePool', [x], [ap], name=tag + '_avg',
            kernel_shape=[2, 2], pads=[0, 0, 0, 0], strides=[1, 1],
        ))
        return emit_conv_mod(tag + '.cv', ap, mod.conv)

    def emit_sppelan(tag, x, mod):
        f0 = emit_conv_mod(tag + '.c1', x, mod.conv1)
        feats = [f0]
        for pi in range(len(mod.pools)):
            mp = '%s.p%d' % (tag, pi)
            nodes.append(helper.make_node(
                'MaxPool', [feats[-1]], [mp], name='%s_p%d' % (tag, pi),
                ceil_mode=0, dilations=[1, 1], kernel_shape=[5, 5], pads=[2, 2, 2, 2], strides=[1, 1],
            ))
            feats.append(mp)
        cat = emit_concat(tag + '.cat', feats)
        return emit_conv_mod(tag + '.c5', cat, mod.conv5)

    def emit_resize(tag, x):
        sc = const('resize_scales_x2', [1.0, 1.0, 2.0, 2.0], np.float32)
        out = tag + '.up'
        nodes.append(helper.make_node(
            'Resize', [x, '', sc], [out], name=tag,
            mode='nearest', coordinate_transformation_mode='asymmetric', nearest_mode='floor',
        ))
        return out

    m = net.model
    y0 = emit_conv_mod('n0', 'images', m[0])
    y1 = emit_conv_mod('n1', y0, m[1])
    y2 = emit_elan('n2', y1, m[2])
    b3 = emit_repncspelan('n4', emit_aconv('n3', y2, m[3]), m[4])
    b4 = emit_repncspelan('n6', emit_aconv('n5', b3, m[5]), m[6])
    b5 = emit_repncspelan('n8', emit_aconv('n7', b4, m[7]), m[8])
    n3 = emit_sppelan('n9', b5, m[9])
    n4 = emit_repncspelan('n12', emit_concat('n11', [emit_resize('n10', n3), b4]), m[12])
    p3 = emit_repncspelan('n15', emit_concat('n14', [emit_resize('n13', n4), b3]), m[15])
    p4 = emit_repncspelan('n18', emit_concat('n17', [emit_aconv('n16', p3, m[16]), n4]), m[18])
    p5 = emit_repncspelan('n21', emit_concat('n20', [emit_aconv('n19', p4, m[19]), n3]), m[21])

    out_infos = []
    nc = net.num_classes
    bch = 4 * net.reg_max
    for li, (s, feat) in enumerate(zip(net.strides, (p3, p4, p5))):
        hd = m[22].heads[li]
        tag = 'h%d' % s
        ax = emit_conv_mod(tag + '.b0', feat, hd.anchor_conv[0])
        ax = emit_conv_mod(tag + '.b1', ax, hd.anchor_conv[1])
        b2 = hd.anchor_conv[2]
        b_name = 'box%d' % s
        emit_conv(tag + '.b2', ax, b2.weight, b2.bias, stride=1, pad=0, group=b2.groups, act=False, out_name=b_name)

        cx = emit_conv_mod(tag + '.c0', feat, hd.class_conv[0])
        cx = emit_conv_mod(tag + '.c1', cx, hd.class_conv[1])
        c2 = hd.class_conv[2]
        c_name = 'cls%d' % s
        emit_conv(tag + '.c2', cx, c2.weight, c2.bias, stride=1, pad=0, group=1, act=False, out_name=c_name)

        out_infos.append(helper.make_tensor_value_info(b_name, TensorProto.FLOAT, [1, bch, in_h // s, in_w // s]))
        out_infos.append(helper.make_tensor_value_info(c_name, TensorProto.FLOAT, [1, nc, in_h // s, in_w // s]))

    graph = helper.make_graph(
        nodes, 'thingino_ai_yolov9t',
        [helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, in_h, in_w])],
        out_infos, inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], producer_name='thingino-ai')
    model.ir_version = 8
    model = shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    return model


ONNX_REL_TOL = 1e-3     # max |onnx - torch| / max(1, max |torch|): clean v9-t <= 2e-5, fold/graph bugs >= 3e-2


def export_yolov9_onnx(net, in_h, in_w, path, check_frames=None):
    """Export YOLOv9T (Main branch 0..22) to float ONNX at `path`. Returns report dict."""
    import onnx
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    net = net.eval().cpu()
    model = build_onnx_yolov9(net, in_h, in_w)
    onnx.save(model, path)
    rep = dict(onnx_bytes=os.path.getsize(path), opset=13, outputs=['box8', 'cls8', 'box16', 'cls16', 'box32', 'cls32'])
    if check_frames:
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        except ImportError:
            sess = None
        worst = worst_rel = 0.0
        for f in check_frames:
            x = torch.from_numpy(f).permute(2, 0, 1)[None].float()
            with torch.no_grad():
                tor = net(x)
            if sess is not None:
                ort_out = sess.run(rep['outputs'], {'images': (x / 255.0).numpy()})
                for o, t in zip(ort_out, tor):
                    d = float(np.abs(o - t.numpy()).max())
                    worst = max(worst, d)
                    worst_rel = max(worst_rel, d / max(1.0, float(t.abs().max())))
        rep['onnx_vs_torch_max_diff'] = worst if sess is not None else None
        # float32 conv sums differ between onnxruntime and PyTorch in proportion to the output
        # size (trained v9-t: ~1e-4..1e-3 absolute on outputs up to ~85); gate on the relative diff
        rep['onnx_vs_torch_rel_diff'] = worst_rel if sess is not None else None
    return rep


# ------------------------------------------------------------------ self-check
def macs(net, in_h=320, in_w=416):
    """Multiply-accumulates of one eval forward pass (layers 0..22)."""
    was_training = net.training
    net.eval()
    tot = [0]
    hooks = []
    for m in net.model[:23].modules():
        if isinstance(m, nn.Conv2d):
            def h(mod, inp, o):
                tot[0] += o.numel() // o.shape[0] * mod.weight[0].numel()
            hooks.append(m.register_forward_hook(h))
    try:
        with torch.no_grad():
            net(torch.zeros(1, 3, in_h, in_w))
    finally:
        for h in hooks:
            h.remove()
        net.train(was_training)
    return tot[0]


def check(path=None, in_h=320, in_w=416, classes=('person', 'pet', 'vehicle')):
    import tempfile
    classes = list(classes)
    if path:
        net = from_yolov9(path, classes, in_h, in_w)
    else:
        net = scratch_float(classes, in_h, in_w)
    torch.manual_seed(0)
    x = torch.rand(2, 3, in_h, in_w) * 255.0

    # Train forward + loss
    net.train()
    outs = net(x)
    assert isinstance(outs, tuple) and len(outs) == 2 and len(outs[0]) == 6 and len(outs[1]) == 6
    targets = torch.tensor([[0.0, 0.0, 100.0, 100.0, 40.0, 80.0],
                            [1.0, 1.0, 200.0, 150.0, 60.0, 50.0]])
    loss, parts = yolov9_loss(outs, targets, len(classes))
    assert torch.isfinite(loss), 'non-finite loss'
    loss.backward()

    # Eval forward + decode
    net.eval()
    with torch.no_grad():
        eouts = net(x)
    assert isinstance(eouts, list) and len(eouts) == 6
    dets = decode_dfl(eouts, nc=len(classes))
    assert len(dets) == 2

    # ONNX export + ORT parity + convert.check_ops
    with tempfile.TemporaryDirectory() as td:
        onnx_path = os.path.join(td, 'v9t.onnx')
        frame = x[0].permute(1, 2, 0).byte().numpy()
        rep = export_yolov9_onnx(net, in_h, in_w, onnx_path, check_frames=[frame])
        sys.path.insert(0, os.path.join(HERE, '..', '..', 'tools', 'onnx2ogx'))
        import convert as cv
        cv.check_ops(cv.load_model(onnx_path))

    n_params = sum(p.numel() for p in net.model[:23].parameters())
    print('yolov9t: %5.2fM eval params, %5.2f GMACs at %dx%d, onnx %.1f MB, max ort diff %s, check_ops ok' % (
        n_params / 1e6, macs(net, in_h, in_w) / 1e9, in_w, in_h,
        rep['onnx_bytes'] / 2 ** 20, rep.get('onnx_vs_torch_max_diff')))
    return rep


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('weights', nargs='?', help='optional v9-t.pt path')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    check(a.weights)
