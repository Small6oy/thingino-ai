#!/usr/bin/env python3
"""Full-validation AP50 for a finished OGX run (yolov9n): float PyTorch + OGX int8 over the ENTIRE
val split (6223 images), no 3000/600-frame caps. Writes full_val_eval.json next to the checkpoint.

    train/.venv-eval/bin/python train/eval_full.py --model-dir ~/Downloads/open3-yolov9n-384x224-kd-yolov9_m-r1

Reuses build_model.py's dataset helpers (val split only) and train.py's DetSet / evaluate / ap50.
The dataset is downloaded to train/work/dataset and kept, like a build's.
"""
import argparse, gzip, json, os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('THINGINO_AI_CLASSES', 'person,pet,vehicle')
os.environ.setdefault('THINGINO_AI_INPUT', '384x224')
sys.path.insert(0, os.path.join(HERE, 'qat'))
sys.path.insert(0, os.path.join(HERE, '..', 'tools', 'onnx2ogx'))
import build_model  # noqa: E402  (dataset helpers; imports no torch)


def aps_str(aps, classes):
    return '  '.join('%s %.3f' % (c, aps.get(c, float('nan'))) for c in classes)


def download_val(root, jobs):
    """The val branch of build_model.get_dataset, without the train split."""
    import numpy  # noqa: F401
    split = 'val'
    rows = build_model.manifest(split)
    for d in ('images', 'labels'):
        os.makedirs(os.path.join(root, split, d), exist_ok=True)
    build_model.refresh_labels(root, split, rows)
    todo = [r for r in rows if not os.path.exists(os.path.join(root, split, 'images', r[0] + '.jpg'))]
    rf = [r for r in todo if r[0].startswith('rf_')]
    if rf:
        build_model.unpack_bundle('roboflow', root, split, rf)
    todo = [r for r in todo if not r[0].startswith('rf_')]
    ok = len(rows) - len(todo)
    t0 = time.time()
    if todo:
        print('  val: %d images, %d already here, downloading %d (COCO + Open Images servers)'
              % (len(rows), ok, len(todo)), flush=True)
    bad = 0
    with ThreadPoolExecutor(jobs) as ex:
        for k, good in enumerate(ex.map(lambda r: build_model.save_one(split, root, *r), todo)):
            ok += good; bad += not good
            if (k + 1) % 250 == 0 or k == len(todo) - 1:
                rate = (k + 1) / max(1e-6, time.time() - t0)
                print('  val %d/%d  %.0f img/s  failed %d' % (ok + bad, len(rows), rate, bad), flush=True)
    idx_path = os.path.join(root, split, 'index.txt')
    with open(idx_path + '.tmp', 'w') as f:
        f.writelines(r[0] + '\n' for r in rows if os.path.exists(os.path.join(root, split, 'images', r[0] + '.jpg')))
    os.replace(idx_path + '.tmp', idx_path)
    if bad > 0.03 * len(rows):
        sys.exit('%d downloads failed (> 3%%). Check the connection and run again; finished images are kept.' % bad)
    print('  val: %d of %d images ready' % (len(rows) - bad, len(rows)), flush=True)


def eval_ogx_full(ogx_path, net, data_root, dev):
    """model.ogx (tools/ogx/ogx -e cpu if built, else the NumPy golden) vs float PyTorch, full val."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    import yolov9
    from train import DetSet, ap50, CLASSES
    import ogx as ogx_mod

    m = ogx_mod.read(ogx_path)
    out_names = ['box8', 'cls8', 'box16', 'cls16', 'box32', 'cls32']
    out_idx = {t.name: i for i, t in enumerate(m.tensors) if t.flags & 2}
    out_shapes = {t.name: tuple(t.dims[1:]) for t in m.tensors if t.flags & 2}
    ogx_bin = os.path.join(HERE, '..', 'tools', 'ogx', 'ogx')
    use_c = os.access(ogx_bin, os.X_OK)

    ds = DetSet(data_root, 'val', False)               # the entire val split
    n = len(ds)
    print('  OGX int8 evaluation on %d validation frames (%s)' % (n, 'tools/ogx/ogx -e cpu' if use_c else 'NumPy golden'), flush=True)
    frames = np.empty((n, 224, 384, 3), np.uint8)
    gts = []
    for i in range(n):
        x, t = ds[i]
        frames[i] = np.ascontiguousarray(x.permute(1, 2, 0).numpy().astype(np.uint8))
        gts.append(t[:, 1:])

    net = net.eval().to(dev)
    t0 = time.time()
    dets_f, dets_q = [], []
    cos = {nm: [] for nm in out_names}
    jobs = max(1, min(8, (os.cpu_count() or 2) - 1))
    CH = 512

    def run_one(k, td):
        inp = os.path.join(td, 'in_%d.rgb' % k)
        pre = os.path.join(td, 'out_%d' % k)
        frames[k].tofile(inp)
        r = subprocess.run([ogx_bin, '-e', 'cpu', ogx_path, inp, pre], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError('ogx -e cpu failed: ' + r.stderr[-300:])
        res = [np.fromfile('%s.%d' % (pre, out_idx[nm]), '<f4').reshape(out_shapes[nm]).transpose(2, 0, 1)
               for nm in out_names]
        os.remove(inp)
        for nm in out_names:
            os.remove('%s.%d' % (pre, out_idx[nm]))
        return res

    with tempfile.TemporaryDirectory() as td:
        for lo in range(0, n, CH):
            hi = min(lo + CH, n)
            if use_c:
                with ThreadPoolExecutor(jobs) as ex:
                    per_frame = list(ex.map(lambda k: run_one(k, td), range(lo, hi)))
                qs = [torch.from_numpy(np.stack([pf[j] for pf in per_frame])) for j in range(len(out_names))]
            else:
                per_frame = []
                for k in range(lo, hi):
                    v = ogx_mod.run(m, {0: frames[k]})
                    per_frame.append([v[out_idx[nm]].astype(np.float32).transpose(2, 0, 1) for nm in out_names])
                qs = [torch.from_numpy(np.stack([pf[j] for pf in per_frame])) for j in range(len(out_names))]
            xf = torch.from_numpy(frames[lo:hi]).permute(0, 3, 1, 2).float()
            with torch.no_grad():
                batches = [net(xf[k:k + 32].to(dev)) for k in range(0, hi - lo, 32)]
            fs = [torch.cat([b[j] for b in batches]) for j in range(len(out_names))]
            for nm, a, b in zip(out_names, qs, fs):
                cos[nm].append(float(F.cosine_similarity(a.flatten(1).cpu(), b.flatten(1).cpu()).mean()))
            dets_f += yolov9.decode_dfl(fs, nc=len(CLASSES), reg_max=net.reg_max, strides=net.strides)
            dets_q += yolov9.decode_dfl(qs, nc=len(CLASSES), reg_max=net.reg_max, strides=net.strides)
            print('    %d/%d frames (%.0f s)' % (hi, n, time.time() - t0), flush=True)

    def score(outs):
        return dict(zip(CLASSES, ap50(outs, gts)))

    rep = dict(frames=n, seconds=round(time.time() - t0), runner='ogx_cpu' if use_c else 'numpy_golden',
               cosine_int8_vs_float={nm: round(float(np.mean(v)), 4) for nm, v in cos.items()},
               ap50=dict(float=score(dets_f), ogx_int8=score(dets_q)))
    for k, lab in (('float', 'Float PT'), ('ogx_int8', 'OGX int8')):
        print('  %-10s AP50 %s   (%d frames)' % (lab, aps_str(rep['ap50'][k], CLASSES), n), flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--work', default=os.path.join(HERE, 'work'))
    ap.add_argument('--jobs', type=int, default=32)
    ap.add_argument('--device', default=None)
    a = ap.parse_args()
    model_dir = os.path.abspath(os.path.expanduser(a.model_dir))
    ck_path = os.path.join(model_dir, 'checkpoint.pt')
    ogx_path = os.path.join(model_dir, 'model.ogx')
    for p in (ck_path, ogx_path):
        if not os.path.exists(p):
            sys.exit('missing %s' % p)

    import torch
    from train import DetSet, collate, evaluate, float_start_net, pick_device, LAST_EVAL, CLASSES
    from torch.utils.data import DataLoader
    dev = a.device or pick_device()
    print('device: %s, classes %s, input %s' % (dev, ','.join(CLASSES), os.environ['THINGINO_AI_INPUT']))

    data_root = os.path.join(a.work, 'dataset')
    download_val(data_root, a.jobs)

    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    net = float_start_net('yolov9n', 'scratch')
    run_dir = os.path.join(a.work, 'runs', os.path.basename(model_dir))
    float_ck_path = os.path.join(run_dir, 'best.pt')
    try:
        net.load_state_dict(ck['net'])
    except RuntimeError:
        if not os.path.exists(float_ck_path):
            sys.exit('checkpoint.pt does not match the float net (QAT folded-BN checkpoint) and %s is missing' % float_ck_path)
        import qsum
        fq = None
        net.load_state_dict(torch.load(float_ck_path, map_location='cpu', weights_only=True)['net'])
        net, fq = qsum.make_qat_net(net, qmax=63)
        net.load_state_dict(ck['net'])
        qsum.disable_qat(net, fq)
    print('checkpoint: epoch %d, mean %.4f, classes %s' % (ck['epoch'], ck['mean'], ','.join(ck['classes'])))

    t0 = time.time()
    va = DataLoader(DetSet(data_root, 'val', False), 32, num_workers=2, collate_fn=collate)
    aps = evaluate(net.to(dev), va, dev)
    float_ap = dict(zip(CLASSES, aps))
    sized = {k: {c: round(v_, 4) for c, v_ in d.items()} for k, d in LAST_EVAL.items()}
    print('  float AP50 (full val, %d images, %.0f s): %s' % (len(va.dataset), time.time() - t0,
                                                              aps_str(float_ap, CLASSES)), flush=True)

    int8_rep = eval_ogx_full(ogx_path, net, data_root, dev)

    out = dict(model_dir=model_dir, device=dev, classes=list(CLASSES),
               input=os.environ['THINGINO_AI_INPUT'],
               checkpoint=dict(epoch=ck['epoch'], mean=ck['mean']),
               val_images=len(va.dataset),
               float_ap50={c: round(v, 4) for c, v in float_ap.items()},
               float_ap50_sized=sized,
               ogx_int8=int8_rep,
               total_seconds=round(time.time() - t0))
    out_path = os.path.join(model_dir, 'full_val_eval.json')
    with open(out_path + '.tmp', 'w') as f:
        json.dump(build_model.clean(out), f, indent=1)
    os.replace(out_path + '.tmp', out_path)
    print('\nwrote %s (total %.0f s)' % (out_path, time.time() - t0))


if __name__ == '__main__':
    main()