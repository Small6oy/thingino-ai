"""Checks that the training-step speedups give exactly the results of the code they replace (bit for bit).

    python train/qat/check_speedups.py [--device cuda]

  yolov9_loss target packing: yolov9._pack_targets vs the per-image loop it replaced, on random batches with
  empty images, many boxes per image and rows the loss filters out; packed tensors and the loss must be equal.
  ModelEMA: the foreach update vs the per-tensor loop it replaced, over training steps of yolov9t, with a
  channels_last conversion of the net halfway (its tensors move: the EMA must follow); all tensors must be equal.
"""
import argparse
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train as T  # noqa: E402
import yolov9  # noqa: E402


def pack_targets_loop(targets, b, dev):
    """The packing yolov9_loss used before _pack_targets (one .item() per image)."""
    counts = [int((targets[:, 0] == i).sum().item()) for i in range(b)] if len(targets) else [0] * b
    max_t = max(counts) if counts else 0
    gt_cls = torch.zeros((b, max_t), dtype=torch.long, device=dev)
    gt_xyxy = torch.zeros((b, max_t, 4), dtype=torch.float32, device=dev)
    gt_valid = torch.zeros((b, max_t), dtype=torch.bool, device=dev)
    for i in range(b):
        if counts[i]:
            ti = targets[targets[:, 0] == i]
            k = len(ti)
            gt_cls[i, :k] = ti[:, 1].long()
            cx, cy, w, h = ti[:, 2], ti[:, 3], ti[:, 4], ti[:, 5]
            gt_xyxy[i, :k] = torch.stack((cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5), dim=-1)
            gt_valid[i, :k] = True
    return gt_cls, gt_xyxy, gt_valid


def random_targets(g, b, many):
    rows = []
    for i in range(b):
        for _ in range(int(torch.randint(0, 40 if many else 3, (1,), generator=g))):
            rows.append([i, int(torch.randint(0, T.NC, (1,), generator=g)),
                         float(torch.rand(1, generator=g)) * T.W, float(torch.rand(1, generator=g)) * T.H,
                         float(torch.rand(1, generator=g)) * 200 + 1, float(torch.rand(1, generator=g)) * 150 + 1])
    return torch.tensor(rows, dtype=torch.float32).view(-1, 6)


def check_loss(dev, trials=20):
    net = yolov9.scratch_float(T.CLASSES, T.H, T.W).to(dev).train()
    with torch.no_grad():
        like = net(torch.rand((1, 3, T.H, T.W), device=dev) * 255)   # the head outputs' structure and shapes

    def head_outputs(o, b):
        if torch.is_tensor(o):
            return torch.randn((b,) + tuple(o.shape[1:]), device=dev)
        return type(o)(head_outputs(v, b) for v in o)
    g = torch.Generator().manual_seed(0)
    bad = 0
    for k in range(trials):
        b = 64 if k % 2 else 16
        t = random_targets(g, b, many=k % 3 == 0)
        if k == 5:
            t = t[:0]                                  # no boxes at all
        if k == 7 and len(t):
            t[0, 1] = -1; t[-1, 4] = 0                 # rows yolov9_loss filters out
            t[1, 0] = b + 3                            # an image index outside the batch
        t = t.to(dev)
        for a, c in zip(pack_targets_loop(t, b, dev), yolov9._pack_targets(t, b, dev)):
            bad += not (a.shape == c.shape and a.dtype == c.dtype and torch.equal(a, c))
        torch.manual_seed(k)
        outs = head_outputs(like, b)
        new = yolov9.yolov9_loss(outs, t, T.NC, reg_max=net.reg_max, strides=net.strides)
        fast, yolov9._pack_targets = yolov9._pack_targets, pack_targets_loop
        try:
            old = yolov9.yolov9_loss(outs, t, T.NC, reg_max=net.reg_max, strides=net.strides)
        finally:
            yolov9._pack_targets = fast
        bad += not (torch.equal(new[0], old[0]) and torch.equal(new[1], old[1]))
    return bad == 0, '%d batches of 16/64 images, 0-40 boxes each' % trials


class ModelEMALoop(T.ModelEMA):
    """ModelEMA.update as it was before the foreach version."""

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(src)


def flat(o):
    return [o] if torch.is_tensor(o) else [z for v in o for z in flat(v)]


def check_ema(dev, steps=12):
    torch.manual_seed(0)
    net = yolov9.scratch_float(T.CLASSES, T.H, T.W).to(dev).train()
    new, old = T.ModelEMA(net), ModelEMALoop(net)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    for k in range(steps):
        if k == steps // 2:
            net.to(memory_format=torch.channels_last)    # moves the conv weights' storage
        loss = sum(o.float().square().mean() for o in flat(net(torch.rand((2, 3, 128, 160), device=dev))))
        opt.zero_grad()
        loss.backward()
        opt.step()
        new.update(net)
        old.update(net)
    a, b = new.ema.state_dict(), old.ema.state_dict()
    return all(torch.equal(a[k], b[k]) for k in a), '%d updates, %d tensors' % (steps, len(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    dev = torch.device(ap.parse_args().device)
    ok = True
    for name, fn in (('yolov9_loss target packing', check_loss), ('ModelEMA foreach update', check_ema)):
        good, info = fn(dev)
        ok &= good
        print('%-32s %s  (%s, %s)' % (name, 'OK' if good else 'FAIL', info, dev), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
