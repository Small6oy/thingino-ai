#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""T31 6-bit QSUM fake-quantisation for the ReLU YOLOv9 net (build_model.py --arch yolov9n).

Mirrors the quantised compute of tools/onnx2ogx/convert.py's QSUM path (`--target t31`):
  * activations quantise to `qmax` codes (63 for the T31 6-bit path) with a per-tensor scale
    and zero point 0 (the net is ReLU, so every activation is >= 0);
  * weights quantise per output channel to int8 (`max|W| / 127`, then the per-channel integer
    accumulator factor T = floor(4 s_out / (s_in sw)) from convert.py, which rescales the step to
    4 s_out / (s_in T));
  * the conv output requantises with round-half-up onto the s_out grid and the ReLU post-table
    clamps the code to [0, qmax].

The forward is exact for the device; the backward uses straight-through estimators so the net
trains like a float net (standard QAT). BN is folded into the weights at surgery time, so the
exported float ONNX is unchanged by the fake-quant wrappers (clear `enabled` to export).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

T31_QMAX = 63            # the T31 6-bit activation code range (convert.py --target t31 -> abits 6)
IMG_SCALE = 1.0 / 255.0  # the image input quantises at 1/255 (convert.py: table[img] = (1/255, 0))


def ste_round(x):
    """round() in the forward, identity in the backward (straight-through estimator)."""
    return x + (torch.round(x) - x).detach()


class FakeQConv(nn.Module):
    """A fused Conv2d (BN folded in) with T31 QSUM fake-quantisation.

    `enabled` gates the quantised forward; while disabled the module is a plain fused conv, which
    is what calibration and the final ONNX export use. s_in / s_out are per-tensor activation
    scales set by calibrate(); qmax is the activation code range, in_qmax the input code range
    (the first layer sees the raw image, codes 0..255, everything else sees 0..qmax).
    """

    def __init__(self, W, B, stride, padding, groups, qmax=T31_QMAX, in_qmax=None, relu=True,
                 i16_budget=True):
        super().__init__()
        oc, ic, kh, kw = W.shape
        self.conv = nn.Conv2d(ic, oc, (kh, kw), stride=stride, padding=padding, groups=groups, bias=True)
        with torch.no_grad():
            self.conv.weight.copy_(W)
            self.conv.bias.copy_(B)
        self.has_act = relu
        self.act = nn.ReLU(inplace=True) if relu else nn.Identity()
        self.qmax = qmax
        self.in_qmax = qmax if in_qmax is None else in_qmax
        # convert.py --target t31 lowers the per-channel T so the int16 accumulator budget holds.
        # Master switch only; the x_span <= 127 test runs in forward() on the *current* in_qmax,
        # because calibrate() raises the image conv's in_qmax to 255 after construction.
        self.i16_budget = bool(i16_budget)
        self.register_buffer('s_in', torch.tensor(IMG_SCALE))
        self.register_buffer('s_out', torch.tensor(0.5))
        self.enabled = False

    @staticmethod
    def from_conv(conv, qmax=T31_QMAX, in_qmax=None, relu=None):
        import yolov9
        W, B = yolov9.fold_conv_bn(conv.conv, conv.bn)
        relu = conv.has_act if relu is None else relu
        return FakeQConv(W, B, conv.conv.stride, conv.conv.padding, conv.conv.groups,
                         qmax=qmax, in_qmax=in_qmax, relu=relu)

    @staticmethod
    def from_repconv(rc, qmax=T31_QMAX, in_qmax=None, relu=None):
        W, B = rc.fused_wb()
        return FakeQConv(W, B, (1, 1), (1, 1), 1, qmax=qmax, in_qmax=in_qmax,
                         relu=True if relu is None else relu)

    def fused_wb(self, double=False):
        return self.conv.weight, self.conv.bias

    def forward(self, x):
        if not self.enabled:
            return self.act(self.conv(x))
        s_in = self.s_in.to(x.dtype)
        s_out = self.s_out.to(x.dtype)
        u = torch.clamp(ste_round(x / s_in), 0.0, float(self.in_qmax))
        W = self.conv.weight
        B = self.conv.bias
        oc = W.shape[0]
        f = W.abs().reshape(oc, -1).amax(1).clamp_min(1e-12).detach() / 127.0
        T = torch.clamp(torch.floor(4.0 * s_out / (s_in * f)), min=1.0).detach()
        if self.i16_budget and self.in_qmax <= 127:
            # convert.py's int16 accumulator budget: keep sum(|wq|) per channel <= 65535 // in_qmax.
            # sum(|round(W/sw)|) ~ sum(|W|) / sw = sum(|W|) * s_in * T / (4 s_out), so the budget
            # caps T at w_budget * 4 s_out / (s_in sum(|W|)); closed form stands in for the loop.
            # The image conv (in_qmax 255, x_span > 127) is exempt, as on the device.
            w_budget = 65535.0 // float(self.in_qmax)
            l1 = W.abs().reshape(oc, -1).sum(1).detach().clamp_min(1e-12)
            T = torch.minimum(T, torch.clamp(w_budget * 4.0 * s_out / (s_in * l1), min=1.0))
        sw = (4.0 * s_out / (s_in * T)).detach().view(-1, 1, 1, 1)
        r = W / sw
        wq = torch.clamp(r + (torch.round(r) - r).detach(), -127.0, 127.0) * sw
        acc = F.conv2d(u * s_in, wq, bias=None, stride=self.conv.stride,
                       padding=self.conv.padding, groups=self.conv.groups)
        real = acc + B.view(1, -1, 1, 1)
        q = real / s_out + 0.5
        code = torch.clamp(q + (torch.floor(q) - q).detach(), 0.0, float(self.qmax))
        return self.act(code * s_out)


def _replace_convs(mod, qmax, relu, out):
    """Recursively replace every Conv / RepConv under `mod` with a FakeQConv (in place)."""
    import yolov9
    for name, child in list(mod._modules.items()):
        if isinstance(child, yolov9.RepConv):
            mod._modules[name] = FakeQConv.from_repconv(child, qmax=qmax, relu=relu)
            out.append(mod._modules[name])
        elif isinstance(child, yolov9.Conv):
            mod._modules[name] = FakeQConv.from_conv(child, qmax=qmax, relu=relu)
            out.append(mod._modules[name])
        elif isinstance(child, nn.Conv2d):
            pass                                   # raw head-output conv: stays float
        else:
            _replace_convs(child, qmax, relu, out)


def make_qat_net(net, qmax=T31_QMAX, main_layers=23):
    """Fold BN and replace every backbone / head-neck conv of the main branch (layers 0..main_layers-1)
    with a FakeQConv. Returns (net, [FakeQConv, ...]) with the list in forward order. The auxiliary
    branch (layers >= main_layers) is left float: it only feeds the training loss, never the export."""
    import yolov9
    relu = getattr(net, 'act', 'silu') == 'relu'
    fq = []
    for i in range(main_layers):
        layer = net.model[i]
        if isinstance(layer, yolov9.Conv):          # top-level conv layers (n0, n1): replace the layer
            net.model[i] = FakeQConv.from_conv(layer, qmax=qmax, relu=relu)
            fq.append(net.model[i])
        elif isinstance(layer, yolov9.RepConv):
            net.model[i] = FakeQConv.from_repconv(layer, qmax=qmax, relu=relu)
            fq.append(net.model[i])
        else:
            _replace_convs(layer, qmax, relu, fq)   # blocks: replace the Conv / RepConv inside
    return net, fq


def calibrate(net, fq, batches, qmax=T31_QMAX, device='cpu', kmax=5):
    """Set each FakeQConv's s_in / s_out the way the device calibrates (tools/onnx2ogx/quant.py
    scale_table): the k-th largest *per-image* max of the activation (kmax=5), divided by qmax.
    Taking the k-th largest per-image max (rather than a global percentile or the raw max) drops
    the few outlier frames, which is what keeps the device's PTQ AP above a max-calibrated net.
    ReLU net: the min activation is 0, so the zero point is 0 and s = hi / qmax. The first layer's
    input is the raw image and keeps the device's 1/255 scale."""
    import numpy as np
    net.eval()
    for m in fq:
        m.enabled = False
    mx = {id(m): [[], []] for m in fq}              # [per-image input maxes, per-image output maxes]
    hooks = []
    for m in fq:
        def mk(mod):
            def hook(_m, inp, out):
                s = mx[id(mod)]
                s[0].append(inp[0].abs().amax(dim=tuple(range(1, inp[0].dim()))).detach().float().cpu().numpy())
                s[1].append(out.abs().amax(dim=tuple(range(1, out.dim()))).detach().float().cpu().numpy())
            return hook
        hooks.append(m.register_forward_hook(mk(m)))
    n_img = 0
    with torch.no_grad():
        for x, _t in batches:
            n_img += int(x.shape[0])
            net(x.to(device))
    for h in hooks:
        h.remove()
    k = max(1, min(kmax, n_img))
    for m in fq:
        for j, buf in ((0, m.s_in), (1, m.s_out)):
            allmax = np.concatenate(mx[id(m)][j]) if mx[id(m)][j] else np.array([0.0])
            hi = float(np.sort(allmax)[-k])         # k-th largest per-image max
            buf.fill_(max(hi / qmax, 1e-8))
    if fq:
        fq[0].s_in.fill_(IMG_SCALE)          # the image input quantises at 1/255, codes 0..255
        fq[0].in_qmax = 255
    return net


def enable_qat(net, fq):
    for m in fq:
        m.enabled = True
    return net


def disable_qat(net, fq):
    for m in fq:
        m.enabled = False
    return net