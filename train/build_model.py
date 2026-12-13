#!/usr/bin/env python3
"""Build the person / pet / package detector for Thingino cameras, end to end: one trained model,
exported twice (T31: JZDL .bin, bit-exact; T41: float ONNX -> Ingenic converter -> NNA .bin).

    python build_model.py            # full build: check, download, self-test, train, verify, package
    python build_model.py --quick    # 10-minute smoke test on a small subset (do this first)

Every step is resumable: run the same command again after an interruption and it picks up
where it stopped (downloaded images are kept, training resumes from the last epoch).

Options:
    --work DIR        working directory (default: train/work)  - needs ~4 GB free
    --coco-root DIR   local COCO 2017 root (train2017/ val2017/ test2017/); default $COCO_ROOT
    --epochs N        default 30
    --bs N --lr X     batch size / learning rate (default: 64 / 1e-3 on CUDA and XPU, 16 / 5e-4 otherwise)
    --workers N       data-loading processes (default: CPU cores - 2, max 16)
    --device D        cuda | xpu | mps | cpu (default: best available)
    --jobs N          parallel image downloads (default 32)
    --name NAME       run name (default: full, or quick with --quick); same name = resume
    --limit N         use only N training images (testing)
    --force           continue even if the GPU self-test is not exact
    --calib DIR       T41 calibration frames (your camera's day + IR snapshots; default: validation images)
    --t41-convert     also try the T41 converter on a non-x86-64 machine (Docker with amd64 emulation)
    --t41-calib M     T41 activation calibration: mse (default) or kl (the converter's own default;
                      KL loses more score on yoloxn, so fewer detections clear the camera thresholds)
    --t41-eval N      validation frames for the int8 NNA simulation check (default 600, 0 = skip)
    --t41-from S      which network the T41 export starts from: qat (default: the QAT best.pt, with the
                      T31's activation ceilings emulated) or float (the float stage's float_last.pt,
                      plain ReLU, no T31 ceilings; needs a float stage). float is for T41-only models
                      such as yoloxt, whose QAT form is squeezed by the T31's int16 accumulator: more
                      accurate and faster on the NNA, but the camera needs raptor-hal#25 >= 2a8f52b.
                      The T31 model always comes from QAT. Re-running a finished run with another
                      --t41-from re-exports only (training resumes at its end)
    --classes LIST    train only these manifest classes, in this order, e.g. person,pet,vehicle
                      (default: all of manifest/classes.json); boxes of the others are dropped
    --input WxH       model input size, yoloxn / yoloxt / mnv4n / yolov9t (default 416x320; multiples of 32).
                      384x224 keeps the camera's 16:9 and needs ~65 % of the compute
    --arch A          persondet (default), yolon (Ingenic's YOLOv5 sample graph), yoloxn (YOLOX-Nano:
                      3 heads, strides 8/16/32; qat/yoloxn.py), yoloxt (YOLOX-Tiny: width 0.375, dense
                      3x3, T41-oriented; qat/yoloxn.py), mnv4n (MobileNetV4-conv-small-0.5
                      backbone + YOLOX-Nano neck/heads; qat/mnv4.py; heavy on the T31's slow conv path),
                      yolov9t (MIT WongKinYiu / MultimediaTechLab v9-t, SiLU: float -> ONNX -> OGX;
                      qat/yolov9.py, tools/onnx2ogx/convert.py), or yolov9n (native-ReLU GELAN net
                      for the T31, from scratch, use --distill yolov9_m; OGX --target t31).
                      Which one fits which chip: docs/training-guide.md
    --init I          persondet / yolon: persondet (default: fine-tune Ingenic's weights; models stay
                      private) or, persondet only, scratch (random start, float pre-training then QAT).
                      yoloxn / yoloxt: yolox (default: Megvii's Apache-2.0 COCO weights, float fine-tune
                      then QAT) or scratch. mnv4n: mnv4 (default: timm's Apache-2.0 ImageNet backbone +
                      YOLOX-Nano neck/heads) or scratch. yolov9t: yolov9 (default: MIT v9-t COCO weights)
                      or scratch. scratch, yolox, mnv4 and yolov9 use no Ingenic weights, so the models
                      can be shared. Default run name: full[-INIT][-ARCH].
    --ogx-act M       activation table for OGX conversion (yolov9t): lut (default; exact SiLU LUTs, 7.4 MB) or pwl (2.2 MB but loses 20-30 AP50)
    --ogx-eval N      validation frames for the OGX int8 evaluation check (default 600, 0 = skip)
    --min-box PX      leave boxes smaller than PX (sqrt(w*h) at 416x320) out of the loss (default 12, 0 = off)
    --float-epochs N  float stage epochs (default 120 with --init scratch, 80 with --init yolox / mnv4;
                      the 20-epoch runs of 2026-11-25 were still improving when the float stage ended)
    --distill T       learn from a teacher as well as from the labels (default none):
                      float      the run's own float network teaches the quantised one (QAT stage only;
                                 targets the accuracy lost when quantisation switches on)
                      yolox_tiny | yolox_s | yolox_m | yolox_l  (yoloxn / yoloxt / mnv4n only)
                                 a bigger YOLOX as Megvii released it (SiLU, SPP; Apache-2.0) with our
                                 heads: first trained in float on our classes (teacher stage), then it
                                 teaches both the float stage and QAT. qat/teacher.py. GPU memory: see
                                 docs/distillation.md (16 GB: yolox_s; 32 GB+ or unified memory: yolox_m / l)
                      yolov9_s | yolov9_m | yolov9_c  (yolov9t, or yoloxn / yoloxt / mnv4n via an anchor-head adapter)
                                 a bigger MIT YOLOv9 (MultimediaTechLab/YOLO v1.0-alpha) fine-tuned in
                                 float on our classes first, then teaching yolov9t via DFL KL + class BCE
    --teacher-ckpt P  yolov9_* teacher (any student): load this fine-tuned teacher_best.pt instead of
                      training the teacher (phase 0)
    --kd W            weight of the distillation loss (default 1.0)
    --no-ema          disable ModelEMA during yolov9t float training (enabled by default)
    --teacher-epochs N  teacher stage epochs (default 30)
    --teacher-bs N --teacher-lr X  teacher stage batch size / learning rate (default: --bs / 1e-3)
    --qat            fake-quant QAT stage for OGX-only archs (yolov9n): after the float stage, fold
                     BN, calibrate T31 6-bit activation scales on the training split and fine-tune
                     with straight-through fake-quant (qat/qsum.py). The ONNX/OGX export then comes
                     from the QAT best checkpoint. Options: --qat-epochs N (default 30),
                     --qat-lr X (default 5e-4), --qat-bs N (default --bs),
                     --qat-calib-batches N (default 16)
     --qat-from P     start the QAT stage from a float checkpoint (e.g. a previous round's
                      checkpoint.pt): phase 1 is skipped, P is copied to the run's best.pt and QAT
                      fine-tunes from it (the ONNX/OGX export folds it the same way)
    --float-lr X      float pre-training learning rate (default 2e-3 on CUDA/XPU, 1e-3 otherwise)

Status: a live line in the terminal, plus WORK/runs/NAME/status.json (stage, epoch, speed,
ETA, accuracy so far) that anyone can read while it runs. Results land in train/out/NAME/:
model_t31.bin, model_t41.onnx (+ model_t41.bin when Docker on x86-64 is available), report.json, log.txt,
checkpoint.pt.
"""
import gzip, hashlib, http.client, io, json, os, platform, shutil, sys, threading, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'qat'))
sys.path.insert(0, os.path.join(HERE, '..', 'tools', 'jzdl'))

SOURCES = json.load(open(os.path.join(HERE, 'sources.json')))
LABEL_CLASSES = json.load(open(os.path.join(HERE, 'manifest', 'classes.json')))['classes']   # ids in the manifest
CLASSES = list(LABEL_CLASSES)   # what the model detects: --classes, set in main (same list as qat/train.py)


def aps_str(ap):
    return '  '.join('%s %.3f' % (c, ap.get(c, float('nan'))) for c in CLASSES)
UA = {'User-Agent': 'thingino-ai-build/1.0', 'Connection': 'keep-alive'}
_TLS = threading.local()
MAX_SIDE = 640
COCO_ROOT = None
TTY = sys.stdout.isatty()


# ------------------------------------------------------------------ output helpers
def arg(a, k, d):
    if k not in a:
        return d
    v = a[a.index(k) + 1]
    return v if d is None else type(d)(v)


def t41_calib(a):
    m = arg(a, '--t41-calib', 'mse').lower()
    if m not in ('mse', 'kl'):
        sys.exit('--t41-calib must be mse or kl, not %r' % m)
    return m


def t41_from(a):
    s = arg(a, '--t41-from', 'qat').lower()
    if s not in ('qat', 'float'):
        sys.exit('--t41-from must be qat or float, not %r' % s)
    return s


def step(n, total, title):
    print('\n[%d/%d] %s' % (n, total, title), flush=True)


def fmt_t(s):
    s = int(max(0, s))
    return '%dh%02dm' % (s // 3600, s % 3600 // 60) if s >= 3600 else '%dm%02ds' % (s // 60, s % 60)


class Status:
    """Live terminal line + status.json."""

    def __init__(self, path):
        self.path, self.data, self.last_line, self.last_write = path, {}, 0.0, 0.0

    KEEP = ('device', 'gpu', 'epochs', 'bs', 'lr')

    def update(self, force=False, **kw):
        if kw.get('stage', self.data.get('stage')) != self.data.get('stage'):
            self.data = {k: v for k, v in self.data.items() if k in self.KEEP}      # drop the old stage's fields
        self.data.update(kw, updated=time.strftime('%Y-%m-%d %H:%M:%S'))
        now = time.time()
        if force or now - self.last_write > 5:
            tmp = self.path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(clean(self.data), f, indent=1)
            os.replace(tmp, self.path)
            self.last_write = now

    def line(self, text, force=False):
        now = time.time()
        if TTY:
            if force or now - self.last_line > 1:
                print('\r' + text[:shutil.get_terminal_size((120, 20)).columns - 1].ljust(
                    shutil.get_terminal_size((120, 20)).columns - 1), end='', flush=True)
                self.last_line = now
        elif force or now - self.last_line > 60:
            print(text, flush=True)
            self.last_line = now

    def done(self):
        if TTY:
            print(flush=True)


def clean(o):
    """NaN (a class with no validation boxes) -> null, so the JSON stays valid."""
    if isinstance(o, float):
        return None if o != o else round(o, 4)
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def _get_conn(scheme, netloc):
    pool = getattr(_TLS, 'conns', None)
    if pool is None:
        pool = _TLS.conns = {}
    key = (scheme, netloc)
    conn = pool.get(key)
    if conn is None:
        cls = http.client.HTTPSConnection if scheme == 'https' else http.client.HTTPConnection
        conn = cls(netloc, timeout=60)
        pool[key] = conn
    return conn


def _drop_conn(scheme, netloc):
    pool = getattr(_TLS, 'conns', None)
    if pool is not None:
        conn = pool.pop((scheme, netloc), None)
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass


def _fetch_once(url, redirects=5):
    cur = url
    for _ in range(redirects + 1):
        u = urllib.parse.urlsplit(cur)
        path = u.path or '/'
        if u.query:
            path += '?' + u.query
        conn = _get_conn(u.scheme, u.netloc)
        try:
            conn.request('GET', path, headers=UA)
            resp = conn.getresponse()
            data = resp.read()
        except Exception:
            _drop_conn(u.scheme, u.netloc)
            raise
        if resp.status in (301, 302, 303, 307, 308):
            loc = resp.getheader('Location')
            if not loc:
                raise http.client.HTTPException('HTTP %d without Location' % resp.status)
            cur = urllib.parse.urljoin(cur, loc)
            continue
        if resp.status != 200:
            raise http.client.HTTPException('HTTP %d for %s' % (resp.status, cur))
        if resp.will_close:
            _drop_conn(u.scheme, u.netloc)
        return data
    raise http.client.HTTPException('too many redirects for %s' % url)


def fetch(url, tries=4):
    """Fetch URL bytes using per-thread HTTP(S) Keep-Alive connections."""
    err = None
    for k in range(tries):
        try:
            return _fetch_once(url)
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(1.5 * (k + 1))
    raise err


# ------------------------------------------------------------------ 1. environment
def cuda_arch_ok(cap, arch_list):
    """sm_XY code runs on the same major with minor >= Y (sm_120 on a DGX Spark's sm_121);
    compute_XY (PTX) is JIT-compiled for anything >= XY."""
    have = cap[0] * 10 + cap[1]
    for a in arch_list:
        kind, _, v = a.partition('_')
        if not v.isdigit():
            continue
        v = int(v)
        if kind == 'sm' and v // 10 == cap[0] and v <= have:
            return True
        if kind == 'compute' and v <= have:
            return True
    return False


def check_env(a, work, need_ort=False):
    try:
        import numpy, PIL, torch, torchvision, onnx  # noqa: F401
        if need_ort:
            import onnxruntime  # noqa: F401
    except ImportError as e:
        raise SystemExit('missing Python package: %s\nInstall the requirements first, see README.md.' % e.name)
    import torch
    from train import pick_device
    dev = arg(a, '--device', None) or pick_device()
    print('  python %s, torch %s, torchvision %s, %s' % (platform.python_version(), torch.__version__,
                                                         __import__('torchvision').__version__, platform.platform()))
    gpu = None
    if dev.startswith('cuda'):
        if not torch.cuda.is_available():
            raise SystemExit('--device %s but torch.cuda.is_available() is False (CPU-only torch build?). See README.md.' % dev)
        idx = int(dev.partition(':')[2] or 0)
        cap = torch.cuda.get_device_capability(idx)
        gpu = torch.cuda.get_device_name(idx)
        arch = 'sm_%d%d' % cap
        print('  GPU: %s (%s, %.1f GB)' % (gpu, arch, torch.cuda.get_device_properties(idx).total_memory / 2 ** 30))
        if not cuda_arch_ok(cap, torch.cuda.get_arch_list()):
            raise SystemExit('this torch build has no kernels for %s (%s). RTX 50xx / DGX Spark need a CUDA 12.8+ build: '
                             'see README.md.' % (arch, ', '.join(torch.cuda.get_arch_list())))
        x = torch.ones(1, 3, 8, 8, device=dev)               # fails early on driver / kernel problems
        torch.nn.functional.conv2d(x, torch.ones(4, 3, 3, 3, device=dev)).sum().item()
    elif dev.startswith('xpu'):
        if not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
            raise SystemExit('--device %s but torch.xpu.is_available() is False (no Intel XPU torch build?). See README.md.' % dev)
        idx = int(dev.partition(':')[2] or 0)
        gpu = torch.xpu.get_device_name(idx)
        print('  GPU: %s (Intel XPU, %.1f GB)' % (gpu, torch.xpu.get_device_properties(idx).total_memory / 2 ** 30))
        x = torch.ones(1, 3, 8, 8, device=dev)               # fails early on driver / kernel problems
        torch.nn.functional.conv2d(x, torch.ones(4, 3, 3, 3, device=dev)).sum().item()
    elif dev == 'mps':
        print('  GPU: Apple MPS')
    else:
        print('  no GPU found: training on the CPU will take a very long time (days).')
    free = shutil.disk_usage(work).free / 2 ** 30
    print('  free disk in %s: %.1f GB' % (work, free))
    if free < 4:
        raise SystemExit('need about 4 GB free for the images and checkpoints')
    return dev, gpu


# ------------------------------------------------------------------ 2. persondet template
def get_template(key='template', fname='magik_model_persondet.bin', env='JZDL_TEMPLATE', what='persondet'):
    t = SOURCES[key]
    path = os.path.join(HERE, 'cache', fname)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not (os.path.exists(path) and hashlib.md5(open(path, 'rb').read()).hexdigest() == t['md5']):
        print('  downloading %s (%d KB) from gtxaspec/magik_models' % (what, t['bytes'] // 1024))
        data = fetch(t['url'])
        if hashlib.md5(data).hexdigest() != t['md5']:
            raise SystemExit('%s download has the wrong md5 (%s); upstream file changed?' % (what, hashlib.md5(data).hexdigest()))
        open(path + '.tmp', 'wb').write(data)
        os.replace(path + '.tmp', path)
    print('  %s OK (md5 %s)' % (what, t['md5']))
    os.environ[env] = path
    return path


# ------------------------------------------------------------------ 3. dataset
def manifest(split):
    rows = []
    with gzip.open(os.path.join(HERE, 'manifest', split + '.tsv.gz'), 'rt') as f:
        for line in f:
            line = line.rstrip('\n')
            if line:
                name, _, labels = line.partition('\t')
                if not name or name == '.' or '/' in name or '\\' in name or '..' in name or '\x00' in name:
                    raise SystemExit('invalid manifest entry name: %r' % (name,))
                rows.append((name, labels.split('|') if labels else []))
    return rows


def image_url(split, name):
    src, _, ident = name.partition('_')
    u = SOURCES['images']
    if src == 'coco':
        return u['coco'].format(split=split, id=ident)
    return u['oi_' + split].format(id=ident)


def local_coco_image(split, name):
    """Path to the original COCO 2017 image, if the local store has it."""
    if not COCO_ROOT or not name.startswith('coco_'):
        return None
    try:
        ident = int(name[5:])
    except ValueError:
        return None
    p = os.path.join(COCO_ROOT, split + '2017', '%012d.jpg' % ident)
    return p if os.path.exists(p) else None


def save_one(split, root, name, labels):
    from PIL import Image
    img = os.path.join(root, split, 'images', name + '.jpg')
    lbl = os.path.join(root, split, 'labels', name + '.txt')
    if os.path.exists(img):
        return True
    try:
        local = local_coco_image(split, name)
        im = None
        if local:
            try:
                im = Image.open(io.BytesIO(open(local, 'rb').read())).convert('RGB')
            except Exception:  # noqa: BLE001 - unreadable local file: use the network
                im = None
        if im is None:
            im = Image.open(io.BytesIO(fetch(image_url(split, name)))).convert('RGB')
    except Exception:  # noqa: BLE001
        return False
    s = MAX_SIDE / max(im.size)
    if s < 1:
        im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BILINEAR)
    with open(lbl, 'w') as f:                       # label first: an image never exists without one
        f.write(''.join(l + '\n' for l in labels))
    im.save(img + '.tmp', 'JPEG', quality=90)
    os.replace(img + '.tmp', img)
    return True


def get_bundle(key):
    """Download a pinned image bundle (sources.json "bundles") once into cache/, md5-checked."""
    import hashlib, urllib.request
    b = SOURCES['bundles'][key]
    os.makedirs(os.path.join(HERE, 'cache'), exist_ok=True)
    path = os.path.join(HERE, 'cache', os.path.basename(urllib.parse.urlparse(b['url']).path))
    if os.path.exists(path) and os.path.getsize(path) == b['bytes']:
        return path
    print('  downloading the %s image bundle (%d MB, once)' % (key, b['bytes'] >> 20))
    h = hashlib.md5()
    with urllib.request.urlopen(b['url'], timeout=120) as r, open(path + '.part', 'wb') as f:
        for chunk in iter(lambda: r.read(1 << 20), b''):
            f.write(chunk); h.update(chunk)
    if h.hexdigest() != b['md5']:
        raise SystemExit('%s bundle md5 mismatch: delete %s and run again' % (key, path + '.part'))
    os.replace(path + '.part', path)
    return path


def unpack_bundle(key, root, split, rows):
    """Put the bundle's images for rows (name, labels) into root/split, with their manifest labels."""
    import tarfile
    want = {r[0]: r[1] for r in rows}
    n = 0
    with tarfile.open(get_bundle(key)) as t:
        for m in t:
            name = os.path.basename(m.name)[:-4]
            if not m.isfile() or not m.name.endswith('.jpg') or name not in want:
                continue
            with open(os.path.join(root, split, 'labels', name + '.txt'), 'w') as f:
                f.write(''.join(l + '\n' for l in want[name]))
            img = os.path.join(root, split, 'images', name + '.jpg')
            with t.extractfile(m) as src, open(img + '.tmp', 'wb') as dst:
                shutil.copyfileobj(src, dst)
            os.replace(img + '.tmp', img); n += 1
    return n


def refresh_labels(root, split, rows):
    """Labels always come from the manifest: images already on disk (e.g. from a v1 build in the same
    work dir) get their label files rewritten when the manifest changed them. Also refuses a manifest
    with a class id the model doesn't have (that would crash training with 'index out of bounds')."""
    nc, fixed = len(LABEL_CLASSES), 0
    for name, labels in rows:
        for l in labels:
            c = int(l.split()[0])
            if not 0 <= c < nc:
                raise SystemExit('manifest row %s has class %d, but classes.json lists %d classes (%s). '
                                 'Run git pull in the thingino-ai folder so code and manifest match.'
                                 % (name, c, nc, ', '.join(LABEL_CLASSES)))
        lbl = os.path.join(root, split, 'labels', name + '.txt')
        if not os.path.exists(os.path.join(root, split, 'images', name + '.jpg')):
            continue
        want = ''.join(l + '\n' for l in labels)
        try:
            have = open(lbl).read()
        except OSError:
            have = None
        if have != want:
            open(lbl, 'w').write(want); fixed += 1
    if fixed:
        print('  %s: refreshed %d label files from the manifest (images kept)' % (split, fixed))


def get_dataset(root, jobs, limit, status):
    counts = {}
    for split in ('train', 'val'):
        rows = manifest(split)
        if limit:                                    # spread over the list so every source/class is sampled
            n = limit if split == 'train' else max(200, limit // 5)
            rows = [rows[i * len(rows) // n] for i in range(min(n, len(rows)))]
        for d in ('images', 'labels'):
            os.makedirs(os.path.join(root, split, d), exist_ok=True)
        refresh_labels(root, split, rows)
        todo = [r for r in rows if not os.path.exists(os.path.join(root, split, 'images', r[0] + '.jpg'))]
        rf = [r for r in todo if r[0].startswith('rf_')]
        if rf:                                       # Roboflow Universe images come from our pinned bundle
            unpack_bundle('roboflow', root, split, rf)
        miss_rf = sum(not os.path.exists(os.path.join(root, split, 'images', r[0] + '.jpg')) for r in rf)
        todo = [r for r in todo if not r[0].startswith('rf_')]
        ok = len(rows) - len(todo) - miss_rf; bad = miss_rf; t0 = time.time()
        if todo:
            print('  %s: %d images, %d already here, downloading %d (COCO + Open Images servers)'
                  % (split, len(rows), ok, len(todo)))
        with ThreadPoolExecutor(jobs) as ex:
            for k, good in enumerate(ex.map(lambda r: save_one(split, root, *r), todo)):
                ok += good; bad += not good
                rate = (k + 1) / max(1e-6, time.time() - t0)
                txt = '  %s %d/%d  %.0f img/s  failed %d  ETA %s' % (split, ok + bad, len(rows), rate, bad,
                                                                      fmt_t((len(todo) - k - 1) / rate))
                status.line(txt, force=k == len(todo) - 1)
                status.update(stage='download', split=split, done=ok + bad, total=len(rows), failed=bad,
                              eta_s=round((len(todo) - k - 1) / rate))
        status.done()
        print('  %s: %d of %d images ready' % (split, ok, len(rows)))
        if bad > 0.03 * len(rows):
            raise SystemExit('%d downloads failed (> 3%%). Check the connection and run again; finished images are kept.' % bad)
        idx_path = os.path.join(root, split, 'index.txt')
        with open(idx_path + '.tmp', 'w') as f:       # exactly this build's images (atomic replace)
            f.writelines(r[0] + '\n' for r in rows if os.path.exists(os.path.join(root, split, 'images', r[0] + '.jpg')))
        os.replace(idx_path + '.tmp', idx_path)
        counts[split] = dict(images=ok, missing=len(rows) - ok)
    return counts


# ------------------------------------------------------------------ 4/6. exactness checks
def val_frames(root, n):
    import numpy as np
    from train import DetSet
    ds = DetSet(root, 'val', False)
    step_ = max(1, len(ds) // n)
    return [np.ascontiguousarray(ds[i * step_][0].permute(1, 2, 0).numpy().astype(np.uint8)) for i in range(n)]


def bitwise_check(net, model, frames):
    """PyTorch (CPU) fake-quant net == integer reference of the exported .bin, bit for bit."""
    import numpy as np, torch, jzdl_ref
    net = net.eval().cpu()
    worst, exact = 0.0, True
    for rgb in frames:
        with torch.no_grad():
            outs = net(torch.from_numpy(rgb).permute(2, 0, 1)[None].float())
        ref = jzdl_ref.forward(model, rgb)
        blobs = [model.layers[i].tops[0] for i in net.head_layers] if hasattr(net, 'head_layers') else [22, 28]
        for th, blob in zip(outs, blobs):
            p = np.ascontiguousarray(th[0].permute(1, 2, 0).numpy())
            r = ref[blob]
            exact &= np.array_equal(r.view(np.uint32), p.view(np.uint32))
            worst = max(worst, float(np.abs(r - p).max()))
    return exact, worst


def selftest(root, dev, force, init='persondet', arch='persondet'):
    import numpy as np, torch, jzdl
    from export import export
    from train import setup_exact_math, H as TH, W as TW, build_net, export_any
    setup_exact_math()
    if arch in ('yoloxn', 'yoloxt', 'mnv4n'):       # float start, BatchNorm folded, scales calibrated
        from train import float_start_net
        from calib import bn_stats, fold_bn, calibrate_acts
        net = float_start_net(arch, init, root).eval()
        frames = torch.from_numpy(np.stack(val_frames(root, 8))).permute(0, 3, 1, 2).float()
        bn_stats(net, [frames])                     # the T31 changes (ReLU, stem, pads) move the statistics
        fold_bn(net)
        for c in net.convs.values():
            c.bn = None
        calibrate_acts(net, [torch.from_numpy(np.stack(val_frames(root, 4))).permute(0, 3, 1, 2).float()])
        from calib import fit_requant
        fit_requant(net)                            # new (random) layers can start past the requant limit
    elif arch != 'persondet':
        net = build_net(arch)
    elif init == 'scratch':                         # random weights, BatchNorm folded, scales calibrated
        from train import scratch_detector
        from calib import fold_bn, calibrate_acts
        net = scratch_detector(len(CLASSES)).eval()
        fold_bn(net)
        for c in net.L.values():
            c.bn = None
        calibrate_acts(net, [torch.from_numpy(np.stack(val_frames(root, 4))).permute(0, 3, 1, 2).float()])
    else:
        from init_persondet import from_persondet
        net = from_persondet(len(CLASSES))
    m, rep = export_any(net)
    assert jzdl.Model.parse(m.to_bytes()).to_bytes() == m.to_bytes()
    frames = val_frames(root, 3)
    exact, worst = bitwise_check(net, m, frames)
    print('  export -> .bin -> integer reference == PyTorch: %s (max diff %g)' % ('bit-exact' if exact else 'NOT exact', worst))
    if not exact:
        raise SystemExit('the integer pipeline is not exact on this machine; please send us this output')
    dev_diff = 0.0
    if dev != 'cpu':
        x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float()
        with torch.no_grad():
            c = net.cpu()(x)
            g = net.to(dev)(x.to(dev))
        dev_diff = max(float((a - b.cpu()).abs().max()) for a, b in zip(c, g))
        ok = dev_diff < 1e-3
        print('  %s forward vs CPU: max logit diff %.2g (%s)' % (dev, dev_diff, 'OK' if ok else 'TOO LARGE'))
        if not ok and not force:
            raise SystemExit('the GPU forward does not match the CPU one; re-run with --device cpu, or --force to train anyway')
    return dict(bit_exact=exact, device_vs_cpu_max_diff=dev_diff, acc_bound_max=int(max(rep.values())))


def selftest_ogx(root, dev, force, init='yolov9', arch='yolov9t'):
    """Verify float ONNX export parity, OGX op coverage (convert.check_ops), and GPU vs CPU forward."""
    import tempfile, numpy as np, torch, yolov9
    from train import float_start_net, setup_exact_math, H as TH, W as TW
    setup_exact_math()                              # no TF32 in the GPU vs CPU check below
    net = float_start_net(arch, init, root).eval()
    frames = val_frames(root, 2)
    with tempfile.TemporaryDirectory() as td:
        tmp_onnx = os.path.join(td, 'selftest.onnx')
        rep = yolov9.export_yolov9_onnx(net, TH, TW, tmp_onnx, check_frames=frames)
        d = rep.get('onnx_vs_torch_max_diff')
        dr = rep.get('onnx_vs_torch_rel_diff')
        ok_ort = dr is not None and dr < yolov9.ONNX_REL_TOL
        print('  float ONNX vs PyTorch: max diff %s, relative %s (%s)' % (
            '%.2e' % d if d is not None else 'n/a', '%.2e' % dr if dr is not None else 'n/a', 'OK' if ok_ort else 'TOO LARGE'))
        if not ok_ort and not force:
            raise SystemExit('ONNX export does not match PyTorch; pass --force to ignore')
        ogx_tools = os.path.join(HERE, '..', 'tools', 'onnx2ogx')
        if ogx_tools not in sys.path:
            sys.path.insert(0, ogx_tools)
        import convert as ogx_convert
        ogx_convert.check_ops(ogx_convert.load_model(tmp_onnx))
        print('  OGX op coverage (tools/onnx2ogx/convert.py): OK')
    dev_diff = 0.0
    if dev != 'cpu':
        x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float()
        with torch.no_grad():
            c = net.cpu()(x)
            g = net.to(dev)(x.to(dev))
        dev_diff = max(float((a - b.cpu()).abs().max()) / max(1.0, float(a.abs().max())) for a, b in zip(c, g))
        ok = dev_diff < 1e-3                        # relative, as for the ONNX check: v9-t outputs reach ~85
        print('  %s forward vs CPU: max relative logit diff %.2g (%s)' % (dev, dev_diff, 'OK' if ok else 'TOO LARGE'))
        if not ok and not force:
            raise SystemExit('the GPU forward does not match the CPU one; re-run with --device cpu, or --force to train anyway')
    return dict(onnx_vs_torch_max_diff=d, onnx_vs_torch_rel_diff=dr, device_vs_cpu_max_diff=dev_diff, ogx_ops_ok=True)


# ------------------------------------------------------------------ 5. training with status
def make_progress(status, epochs):
    t_start = time.time()
    epoch_secs = []

    def progress(p):
        ep, it, iters = p['epoch'], p['it'], p['iters']
        if p['stage'] == 'epoch_done':
            epoch_secs.append(p['t_epoch'])
        per_epoch = (sum(epoch_secs) / len(epoch_secs)) if epoch_secs else (
            iters * p['bs'] / p['img_s'] * 1.08 if p.get('img_s') else None)
        if per_epoch:
            left_this = 0 if p['stage'] == 'epoch_done' else max(0.0, per_epoch - p['t_epoch'])
            eta = left_this + (epochs - ep - 1) * per_epoch
        else:
            eta = None
        hist = [h for h in p['history'] if h['epoch'] >= 0]
        last = hist[-1] if hist else None
        ap = ('  AP50 ' + ' '.join('%s %.2f' % (c, v) for c, v in last['ap'].items())
              if last else '')
        if p['stage'] == 'epoch_done':
            status.line('  epoch %d/%d done in %s.%s  best mean %.3f  ETA %s'
                        % (ep + 1, epochs, fmt_t(p['t_epoch']), ap, p['best'], fmt_t(eta) if eta is not None else '?'), force=True)
            status.done()
        else:
            status.line('  epoch %d/%d  it %d/%d  %s  %s  ETA %s%s' % (
                ep + 1, epochs, it, iters,
                'evaluating' if p['stage'] == 'eval' else '%.0f img/s  loss %.3f' % (p['img_s'], p['loss']),
                fmt_t(time.time() - t_start), fmt_t(eta) if eta is not None else '?', ap))
        status.update(force=p['stage'] == 'epoch_done', stage=p.get('phase', 'train'), epoch=ep + 1, epochs=epochs, it=it, iters=iters,
                      img_s=round(p.get('img_s') or 0, 1), eta_s=round(eta) if eta is not None else None,
                      elapsed_s=round(time.time() - t_start), best_mean_ap50=round(p['best'], 4), history=p['history'])
    return progress


# ------------------------------------------------------------------ 7. T41 export + conversion
MAGIK_IMAGE = 'thingino-ai-magik:2.0.4'


def calib_frames(a, data_root, n=100):
    """Calibration set for the NNA's int8 quantiser: --calib DIR (your camera's frames, day + IR,
    recommended) or n validation images. Each is cropped to 16:9 and stretched to 416x320 like raptor."""
    import glob, numpy as np
    from PIL import Image
    from train import H as TH, W as TW
    d = arg(a, '--calib', None)
    if not d:
        return val_frames(data_root, n), 'validation images'
    files = sorted(f for e in ('jpg', 'jpeg', 'png') for f in glob.glob(os.path.join(d, '*.' + e)))
    if not files:
        raise SystemExit('--calib %s: no .jpg/.png files' % d)
    out = []
    for f in files[:400]:
        im = Image.open(f).convert('RGB'); iw, ih = im.size
        cw, ch = (ih * 16 / 9, ih) if iw / ih > 16 / 9 else (iw, iw * 9 / 16)
        x0, y0 = (iw - cw) / 2, (ih - ch) / 2
        im = im.crop((round(x0), round(y0), round(x0 + cw), round(y0 + ch))).resize((TW, TH), Image.BILINEAR)
        out.append(np.asarray(im, np.uint8))
    return out, d


def convert_t41(t41_dir, force=False):
    """Run Ingenic's converter in Docker (x86-64 only). Returns (path or None, message)."""
    import subprocess
    if not shutil.which('docker'):
        return None, 'skipped: no docker on this machine (we convert it on our side)'
    if platform.machine().lower() not in ('x86_64', 'amd64') and not force:
        return None, 'skipped: the converter is an x86-64 program (%s here; we convert it on our side)' % platform.machine()
    if subprocess.run(['docker', 'image', 'inspect', MAGIK_IMAGE], capture_output=True).returncode != 0:
        print('  building the converter image (downloads Ingenic\'s tool, ~1 GB with Ubuntu, once)')
        r = subprocess.run(['docker', 'build', '-t', MAGIK_IMAGE, os.path.join(HERE, 't41')])
        if r.returncode:
            return None, 'converter image build failed'
    user = ['-u', '%d:%d' % (os.getuid(), os.getgid())] if hasattr(os, 'getuid') else []
    cmd = ('magik-transform-tools --inputpath model_t41.onnx --outputpath model_t41.mk.h --config magik_t41.cfg '
           '--save_quantize_model true > convert.log 2>&1; '
           'cp save-magik/model_quant.mgk model_t41_quant.mgk 2>/dev/null; rm -rf ./*.mk.h save-magik; true')
    print('  converting (post-training int8 quantisation, ~2 min)')
    subprocess.run(['docker', 'run', '--rm', '-e', 'HOME=/tmp', '-v', '%s:/work' % os.path.abspath(t41_dir)] + user
                   + [MAGIK_IMAGE, 'sh', '-c', cmd])
    b = os.path.join(t41_dir, 'model_t41.bin')          # the tool exits 1 even on success: judge by the file
    if os.path.exists(b) and os.path.getsize(b) > 0:
        return b, 'ok'
    tail = open(os.path.join(t41_dir, 'convert.log'), errors='replace').read()[-600:] if os.path.exists(
        os.path.join(t41_dir, 'convert.log')) else ''
    return None, 'converter produced no .bin; log tail: ' + tail.replace('\n', ' | ')


def eval_t41_int8(t41_dir, net, data_root, n, limit, clip='add', t31_net=None):
    """Score the converted model with Ingenic's PC executor (int8 simulation of the NNA), next to the
    float ONNX twin and the exact T31 model, on the same n validation frames.
    net: the network the T41 export came from (exported with clip); t31_net: the QAT network for the
    T31 score when that is a different one (--t41-from float)."""
    import subprocess, numpy as np, torch
    from concurrent.futures import ThreadPoolExecutor
    from export_t41 import FloatDetector, FloatGraph, head_names
    from train import DetSet, decode, ap50, CLASSES, head_dict, anchors_of
    ds = DetSet(data_root, 'val', False, (limit // 5) if limit else 3000)
    n = min(n, len(ds))
    frames, gts = [], []
    for i in np.linspace(0, len(ds) - 1, n).astype(int):
        x, t = ds[i]
        frames.append(x.permute(1, 2, 0).numpy().astype(np.uint8)); gts.append(t[:, 1:])
    F_ = np.stack(frames)
    jobs = max(1, min(16, (os.cpu_count() or 2) - 1, n))
    ed = os.path.join(t41_dir, 'eval')
    os.makedirs(ed, exist_ok=True)
    shards = np.array_split(np.arange(n), jobs)
    for j, sh in enumerate(shards):
        F_[sh].tofile(os.path.join(ed, 's%d.u8' % j))
    user = ['-u', '%d:%d' % (os.getuid(), os.getgid())] if hasattr(os, 'getuid') else []
    t0 = time.time()
    print('  int8 simulation of the NNA on %d validation frames (%d parallel, ~2.5 s per frame each)' % (n, jobs))

    def run(j):
        return subprocess.run(['docker', 'run', '--rm', '-v', '%s:/work' % os.path.abspath(t41_dir)] + user
                              + [MAGIK_IMAGE, 'mgkrun', 'model_t41_quant.mgk', str(F_.shape[1]), str(F_.shape[2]),
                                 'eval/s%d.u8' % j, 'eval/s%d' % j], capture_output=True, text=True)
    with ThreadPoolExecutor(jobs) as ex:
        res = list(ex.map(run, range(jobs)))
    if any(r.returncode for r in res):
        shutil.rmtree(ed, ignore_errors=True)
        return dict(error='mgkrun failed: ' + res[0].stderr[-300:])
    shapes, heads = {}, head_names(net)
    for l in res[0].stdout.splitlines():
        p = l.split()
        if len(p) == 5:
            for h in heads:
                if p[0] == h or p[0].startswith(h + '_'):
                    shapes[h] = (p[0], [int(v) for v in p[2:]])

    def load(k):
        name, (hh, ww, cc) = shapes[k]
        return torch.from_numpy(np.concatenate([np.fromfile(os.path.join(ed, 's%d.%s.f32' % (j, name)), np.float32)
                                                .reshape(-1, hh, ww, cc) for j in range(jobs)])).permute(0, 3, 1, 2)
    qs = [load(h) for h in heads]
    shutil.rmtree(ed, ignore_errors=True)
    x = torch.from_numpy(F_).permute(0, 3, 1, 2).float()
    net = net.eval().cpu(); fd = FloatGraph(net, clip=bool(clip)) if hasattr(net, 'spec') else FloatDetector(net, clip=bool(clip))
    t31_net = (t31_net if t31_net is not None else net).eval().cpu()
    anchors = anchors_of(net)

    def run_net(m):
        with torch.no_grad():
            o = [m(x[k:k + 32]) for k in range(0, n, 32)]
        return [torch.cat([p[j] for p in o]) for j in range(len(heads))]

    def score(outs):
        dets = []
        for k in range(0, n, 64):
            dets += decode(head_dict(net, [o[k:k + 64] for o in outs]), anchors=anchors)
        return dict(zip(CLASSES, ap50(dets, gts)))
    fs = run_net(fd)
    cos = {h: float(torch.nn.functional.cosine_similarity(a.flatten(1), b.flatten(1)).mean()) for h, a, b in zip(heads, qs, fs)}
    rep = dict(frames=n, seconds=round(time.time() - t0), cosine_int8_vs_float=cos,
               ap50=dict(t31_exact=score(run_net(t31_net)), t41_float=score(fs), t41_int8=score(qs)))
    print('  int8 vs float outputs: cosine ' + ', '.join('%s %.4f' % kv for kv in cos.items()) + ' (Ingenic: > 0.98 is good)')
    for k, lab in (('t31_exact', 'T31 exact'), ('t41_float', 'T41 float'), ('t41_int8', 'T41 int8 (NNA sim)')):
        v = rep['ap50'][k]
        print('  %-19s AP50 %s   (%d frames)' % (lab, aps_str(v), n))
    return rep


def export_t41_stage(a, net, data_root, out, dev, limit, clip='add', t31_net=None):
    import numpy as np
    from torch.utils.data import DataLoader
    from export_t41 import export_t41, FloatDetector, FloatGraph
    from train import DetSet, collate, evaluate, CLASSES, H as TH, W as TW
    t41_dir = os.path.join(out, 't41')
    frames, src = calib_frames(a, data_root)
    rep = export_t41(net, TH, TW, t41_dir, calib_frames=frames, check_frames=val_frames(data_root, 4),
                     feature_method=t41_calib(a), clip=clip)
    shutil.copy(os.path.join(t41_dir, 'model_t41.onnx'), os.path.join(out, 'model_t41.onnx'))
    d = rep.get('onnx_vs_torch_max_diff')
    print('  model_t41.onnx: %.1f MB, opset %d, ONNX == PyTorch float twin: %s' % (
        rep['onnx_bytes'] / 2 ** 20, rep['opset'], 'max diff %.1g' % d if d is not None else 'not checked (no onnxruntime)'))
    print('  calibration set: %d frames from %s, %s activation calibration' % (len(frames), src, rep['calib_method']))
    va = DataLoader(DetSet(data_root, 'val', False, (limit // 5) if limit else 3000), 32, num_workers=2, collate_fn=collate)
    aps = evaluate((FloatGraph(net, clip=bool(clip)) if hasattr(net, 'spec') else FloatDetector(net, clip=bool(clip))).to(dev), va, dev)
    rep['float_ap50'] = dict(zip(CLASSES, aps))
    print('  float AP50 (what the NNA approximates): ' + '  '.join('%s %.3f' % (c, v) for c, v in zip(CLASSES, aps)))
    b, msg = convert_t41(t41_dir, '--t41-convert' in a)
    print('  T41 .bin: ' + (msg if not b else '%s (%d KB)' % (b, os.path.getsize(b) // 1024)))
    rep['convert'] = msg
    if b:
        shutil.copy(b, os.path.join(out, 'model_t41.bin'))
        rep['bin'] = dict(bytes=os.path.getsize(b), md5=hashlib.md5(open(b, 'rb').read()).hexdigest())
        if os.path.exists(os.path.join(t41_dir, 'model_t41_quant.mgk')) and arg(a, '--t41-eval', 600) > 0:
            rep['int8_eval'] = eval_t41_int8(t41_dir, net, data_root, arg(a, '--t41-eval', 600), limit,
                                             clip=clip, t31_net=t31_net)
    rep['calib_source'] = 'custom' if arg(a, '--calib', None) else 'validation images'
    rep['source'] = 'float' if t31_net is not None else 'qat'
    return rep


def _eval_ogx_int8(ogx_path, net, data_root, n, limit):
    """Score model.ogx (via tools/ogx/ogx -e cpu if built, else tools/onnx2ogx/ogx.py) vs float PyTorch."""
    import subprocess, tempfile, numpy as np, torch, yolov9
    from concurrent.futures import ThreadPoolExecutor
    from train import DetSet, ap50, CLASSES
    ogx_tools = os.path.join(HERE, '..', 'tools', 'onnx2ogx')
    if ogx_tools not in sys.path:
        sys.path.insert(0, ogx_tools)
    import ogx as ogx_mod

    ds = DetSet(data_root, 'val', False, (limit // 5) if limit else 3000)
    n = min(n, len(ds))
    frames, gts = [], []
    for i in np.linspace(0, len(ds) - 1, n).astype(int):
        x, t = ds[i]
        frames.append(np.ascontiguousarray(x.permute(1, 2, 0).numpy().astype(np.uint8)))
        gts.append(t[:, 1:])

    m = ogx_mod.read(ogx_path)
    out_names = ['box8', 'cls8', 'box16', 'cls16', 'box32', 'cls32']
    out_idx = {t.name: i for i, t in enumerate(m.tensors) if t.flags & 2}
    out_shapes = {t.name: tuple(t.dims[1:]) for t in m.tensors if t.flags & 2}  # (H, W, C)
    ogx_bin = os.path.join(HERE, '..', 'tools', 'ogx', 'ogx')
    use_c = os.access(ogx_bin, os.X_OK)
    t0 = time.time()
    print('  OGX int8 evaluation on %d validation frames (%s)' % (n, 'tools/ogx/ogx -e cpu' if use_c else 'NumPy golden'))

    if use_c:
        with tempfile.TemporaryDirectory() as td:
            def run_one(k):
                inp = os.path.join(td, 'in_%d.rgb' % k)
                pre = os.path.join(td, 'out_%d' % k)
                frames[k].tofile(inp)
                r = subprocess.run([ogx_bin, '-e', 'cpu', ogx_path, inp, pre], capture_output=True, text=True)
                if r.returncode:
                    raise RuntimeError('ogx -e cpu failed: ' + r.stderr[-300:])
                res = [np.fromfile('%s.%d' % (pre, out_idx[nm]), '<f4').reshape(out_shapes[nm]).transpose(2, 0, 1) for nm in out_names]
                os.remove(inp)
                for nm in out_names:
                    os.remove('%s.%d' % (pre, out_idx[nm]))
                return res
            jobs = max(1, min(8, (os.cpu_count() or 2) - 1, n))
            with ThreadPoolExecutor(jobs) as ex:
                per_frame = list(ex.map(run_one, range(n)))
        qs = [torch.from_numpy(np.stack([pf[j] for pf in per_frame])) for j in range(len(out_names))]
    else:
        per_frame = []
        for f in frames:
            v = ogx_mod.run(m, {0: f})
            per_frame.append([v[out_idx[nm]].astype(np.float32).transpose(2, 0, 1) for nm in out_names])
        qs = [torch.from_numpy(np.stack([pf[j] for pf in per_frame])) for j in range(len(out_names))]

    net = net.eval().cpu()
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float()
    with torch.no_grad():
        batches = [net(x[k:k + 32]) for k in range(0, n, 32)]
    fs = [torch.cat([b[j] for b in batches]) for j in range(len(out_names))]

    cos = {nm: float(torch.nn.functional.cosine_similarity(a.flatten(1), b.flatten(1)).mean())
           for nm, a, b in zip(out_names, qs, fs)}

    def score(outs):
        dets = []
        for k in range(0, n, 64):
            dets += yolov9.decode_dfl([o[k:k + 64] for o in outs], nc=len(CLASSES),
                                      reg_max=net.reg_max, strides=net.strides)
        return dict(zip(CLASSES, ap50(dets, gts)))

    rep = dict(frames=n, seconds=round(time.time() - t0), runner='ogx_cpu' if use_c else 'numpy_golden',
               cosine_int8_vs_float=cos, ap50=dict(float=score(fs), ogx_int8=score(qs)))
    print('  int8 vs float outputs: cosine ' + ', '.join('%s %.4f' % kv for kv in cos.items()))
    for k, lab in (('float', 'Float ONNX/PT'), ('ogx_int8', 'OGX int8')):
        print('  %-15s AP50 %s   (%d frames)' % (lab, aps_str(rep['ap50'][k]), n))
    return rep


def export_ogx_stage(a, net, onnx_path, data_root, out, dev, limit):
    """Calibrate and convert float ONNX -> model.ogx via tools/onnx2ogx/convert.py."""
    import subprocess
    from PIL import Image
    from torch.utils.data import DataLoader
    from train import DetSet, collate, evaluate, CLASSES
    ogx_dir = os.path.join(out, 'ogx')
    shutil.rmtree(ogx_dir, ignore_errors=True)
    cal_dir = os.path.join(ogx_dir, 'calib')
    eval_dir = os.path.join(ogx_dir, 'eval')
    os.makedirs(cal_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    frames, src = calib_frames(a, data_root, n=100)
    for i, f in enumerate(frames):
        Image.fromarray(f).save(os.path.join(cal_dir, '%04d.jpg' % i), quality=95)
    ev_frames = val_frames(data_root, 8)
    for i, f in enumerate(ev_frames):
        Image.fromarray(f).save(os.path.join(eval_dir, '%04d.jpg' % i), quality=95)

    ogx_act = arg(a, '--ogx-act', 'lut').lower()
    ogx_out = os.path.join(out, 'model.ogx')
    scales_path = os.path.join(ogx_dir, 'scales.json')
    conv_py = os.path.join(HERE, '..', 'tools', 'onnx2ogx', 'convert.py')
    base_cmd = [sys.executable, conv_py, onnx_path, ogx_out + '.tmp',
                '--cal', cal_dir, '--eval', eval_dir, '--scales', scales_path,
                '--kmax', '5', '--zp', 'fit', '--act', ogx_act, '--check', '3']
    if getattr(net, 'act', 'silu') == 'relu':      # ReLU net: the T31 6-bit / QSUM path (docs/ogx-results.md)
        base_cmd += ['--target', 't31']
    env = dict(os.environ)
    if arg(a, '--calib', None):
        env['OGX_NOGRAY'] = '1'
    print('  converting ONNX -> OGX (%d calibration frames from %s, act=%s)' % (len(frames), src, ogx_act))
    strict_ok = True
    r = subprocess.run(base_cmd + ['--strict'], env=env, capture_output=True, text=True)
    relu_t31 = getattr(net, 'act', 'silu') == 'relu'
    if r.returncode and (ogx_act == 'pwl' or relu_t31) and 'per-layer assertions failed' in (r.stderr or ''):
        print('  note: %s exceeded convert.py --strict 1.05 LSB bound; retrying without --strict%s'
              % ('--target t31' if relu_t31 else '--act pwl', '' if relu_t31 else ' (try --ogx-act lut for exact SiLU LUTs)'))
        strict_ok = False
        r = subprocess.run(base_cmd, env=env, capture_output=True, text=True)
    if r.stdout:
        for line in r.stdout.strip().splitlines():
            print('   ', line)
    if r.returncode:
        if r.stderr:
            print(r.stderr, file=sys.stderr)
        raise SystemExit('OGX conversion failed (exit %d)' % r.returncode)
    os.replace(ogx_out + '.tmp', ogx_out)

    va = DataLoader(DetSet(data_root, 'val', False, (limit // 5) if limit else 3000), 32, num_workers=2, collate_fn=collate)
    aps = evaluate(net.to(dev), va, dev)
    net.to('cpu')
    rep = dict(
        ogx_bytes=os.path.getsize(ogx_out),
        ogx_md5=hashlib.md5(open(ogx_out, 'rb').read()).hexdigest(),
        act=ogx_act,
        strict=strict_ok,
        calib_images=len(frames),
        calib_source='custom' if arg(a, '--calib', None) else 'validation images',
        float_ap50=dict(zip(CLASSES, aps)),
    )
    print('  float AP50: ' + '  '.join('%s %.3f' % (c, v) for c, v in zip(CLASSES, aps)))
    n_eval = arg(a, '--ogx-eval', 600)
    if n_eval > 0:
        rep['int8_eval'] = _eval_ogx_int8(ogx_out, net, data_root, n_eval, limit)
    return rep


# ------------------------------------------------------------------ main
def main(a):
    quick = '--quick' in a
    work = os.path.abspath(arg(a, '--work', os.path.join(HERE, 'work')))
    os.makedirs(work, exist_ok=True)
    global COCO_ROOT
    coco_root = arg(a, '--coco-root', os.environ.get('COCO_ROOT'))
    if not coco_root and os.path.isdir('/mnt/models/datasets/coco2017'):
        coco_root = '/mnt/models/datasets/coco2017'
    if coco_root and not os.path.isdir(coco_root):
        raise SystemExit('--coco-root %s is not a directory' % coco_root)
    COCO_ROOT = coco_root
    init = arg(a, '--init', 'persondet')
    arch = arg(a, '--arch', 'persondet')
    distill = arg(a, '--distill', 'none')
    kd_w = arg(a, '--kd', 1.0)
    if '--classes' in a:                        # read by qat/train.py at import: set it before that
        os.environ['THINGINO_AI_CLASSES'] = arg(a, '--classes', None)
    if '--input' in a:
        if arch not in ('yoloxn', 'yoloxt', 'mnv4n', 'yolov9t', 'yolov9n'):
            raise SystemExit('--input needs --arch yoloxn, yoloxt, mnv4n, yolov9t or yolov9n (persondet and yolon are fixed 416x320 graphs)')
        os.environ['THINGINO_AI_INPUT'] = arg(a, '--input', None)
    from train import ARCHS, needs_float_stage, is_ogx_arch, CLASSES as selected
    CLASSES[:] = selected
    if arch not in ARCHS:
        raise SystemExit('--arch must be one of %s' % ', '.join(ARCHS))
    if arch in ('yoloxn', 'yoloxt', 'mnv4n', 'yolov9t', 'yolov9n') and '--init' not in a:
        init = {'yoloxn': 'yolox', 'yoloxt': 'yolox', 'mnv4n': 'mnv4', 'yolov9t': 'yolov9', 'yolov9n': 'scratch'}[arch]
    if init not in ARCHS[arch]:
        raise SystemExit('--arch %s takes --init %s' % (arch, ' or '.join(ARCHS[arch])))
    ogx_only = is_ogx_arch(arch)
    ogx_act = arg(a, '--ogx-act', 'lut').lower()
    if ogx_act not in ('pwl', 'lut'):
        raise SystemExit('--ogx-act must be pwl or lut, not %r' % ogx_act)
    ogx_eval = arg(a, '--ogx-eval', 600)
    if ogx_eval < 0:
        raise SystemExit('--ogx-eval must be >= 0')
    from teacher import SIZES as TEACHERS
    from yolov9 import TEACHERS as V9_TEACHERS
    all_teachers = TEACHERS + V9_TEACHERS
    if distill not in ('none', 'float') + all_teachers:
        raise SystemExit('--distill must be none, float or one of %s' % ', '.join(all_teachers))
    if ogx_only:
        if distill != 'none' and distill not in V9_TEACHERS:
            raise SystemExit('--distill %s is not supported with --arch %s (use none or %s)' % (
                distill, arch, ', '.join(V9_TEACHERS)))
        if '--t41-from' in a:
            raise SystemExit('--t41-from is not used with --arch %s (float -> OGX only)' % arch)
    if '--qat' in a and not ogx_only:
        raise SystemExit('--qat is only supported for OGX-only archs (yolov9n: float -> fake-quant QAT -> OGX)')
    if '--qat-from' in a and ('--qat' not in a or not ogx_only):
        raise SystemExit('--qat-from needs --qat and an OGX-only arch (yolov9n)')
    if not ogx_only:
        if distill in V9_TEACHERS and arch not in ('yoloxn', 'yoloxt', 'mnv4n'):
            raise SystemExit('--distill %s needs --arch yolov9t, yoloxn, yoloxt or mnv4n' % distill)
        if t41_from(a) == 'float' and not needs_float_stage(arch, init):
            raise SystemExit('--t41-from float needs a float stage (--init yolox, mnv4 or scratch)')
        if distill == 'float' and not needs_float_stage(arch, init):
            raise SystemExit('--distill float needs a float stage (--init yolox, mnv4 or scratch)')
        if distill in TEACHERS and arch not in ('yoloxn', 'yoloxt', 'mnv4n'):
            raise SystemExit('--distill %s needs --arch yoloxn, yoloxt or mnv4n (3 heads, strides 8/16/32)' % distill)
    name = arg(a, '--name', None) or (('quick' if quick else 'full') + ('-' + init if init != 'persondet' else '')
                                      + ('-' + arch if arch != 'persondet' else '')
                                      + ('-' + '-'.join(CLASSES) if CLASSES != LABEL_CLASSES else '')
                                      + ('-' + os.environ['THINGINO_AI_INPUT'] if '--input' in a else '')
                                      + ('-kd-' + distill if distill != 'none' else ''))
    run_dir = os.path.join(work, 'runs', name)
    os.makedirs(run_dir, exist_ok=True)
    status = Status(os.path.join(run_dir, 'status.json'))
    t0 = time.time()
    total = 7
    target_desc = 'float ONNX -> OGX (T31 + T41)' if ogx_only else 'one model for T31 (JZDL) + T41 (NNA)'
    print('thingino-ai model build: ' + ' / '.join(CLASSES) + ', %s%s' % (target_desc, '  [QUICK smoke test]' if quick else ''))
    print('run %s, work dir %s, arch %s, start: %s' % (name, work, arch, {
        'scratch': 'from scratch (float training -> OGX)' if ogx_only else 'from scratch (float pre-training, then QAT)',
        'yolov9': "WongKinYiu / MultimediaTechLab v9-t COCO weights (MIT; float fine-tune -> OGX)",
        'yolox': "Megvii's %s COCO weights (Apache-2.0; float fine-tune, then QAT)" % ('YOLOX-Tiny' if arch == 'yoloxt' else 'YOLOX-Nano'),
        'mnv4': "timm's MobileNetV4 + Megvii's YOLOX-Nano neck/heads (Apache-2.0; float fine-tune, then QAT)"}.get(init, "Ingenic's %s weights" % arch)))

    step(1, total, 'checking the machine')
    dev, gpu = check_env(a, work, need_ort=ogx_only)
    accel = dev.startswith('cuda') or dev.startswith('xpu')
    if ogx_only:
        default_epochs = 1 if quick else (arg(a, '--float-epochs', 120 if init == 'scratch' else 80) if '--float-epochs' in a else (120 if init == 'scratch' else 80))
        epochs = arg(a, '--epochs', default_epochs)
    else:
        epochs = arg(a, '--epochs', 1 if quick else 30)
    bs = arg(a, '--bs', 64 if accel else 16)
    lr = arg(a, '--lr', 1e-3 if accel else 5e-4)
    workers = arg(a, '--workers', max(2, min(16, (os.cpu_count() or 4) - 2)))
    limit = arg(a, '--limit', 2000 if quick else 0) or None
    status.update(force=True, stage='check', device=dev, gpu=gpu, epochs=epochs, bs=bs, lr=lr)

    if init == 'yolov9':
        step(2, total, 'starting weights: YOLOv9-T (MultimediaTechLab/YOLO, MIT)')
        sys.path.insert(0, os.path.join(HERE, 'data'))
        import fetch_pretrained
        pre = os.environ.setdefault('THINGINO_PRETRAINED', os.path.join(HERE, 'cache', 'pretrained'))
        fetch_pretrained.main([pre, '--only', 'yolov9_t'])
    elif init in ('yolox', 'mnv4'):
        yolox_name = 'YOLOX-Tiny' if arch == 'yoloxt' else 'YOLOX-Nano'
        yolox_key = 'yolox_tiny' if arch == 'yoloxt' else 'yolox_nano'
        step(2, total, 'starting weights: %s (Apache-2.0)' % {'yolox': '%s (Megvii)' % yolox_name,
                                                            'mnv4': 'MobileNetV4 (timm) + YOLOX-Nano neck/heads (Megvii)'}[init])
        sys.path.insert(0, os.path.join(HERE, 'data'))
        import fetch_pretrained
        pre = os.environ.setdefault('THINGINO_PRETRAINED', os.path.join(HERE, 'cache', 'pretrained'))
        fetch_pretrained.main([pre, '--only', yolox_key if init == 'yolox' else 'mnv4_small_050,yolox_nano'])
    elif init == 'scratch':
        step(2, total, 'starting weights: none (training from scratch)')
        print('  not needed: the model is trained from random weights on open data only')
    elif arch == 'yolon':
        step(2, total, 'YOLO-N starting weights (Ingenic YOLOv5 JZDL sample)')
        get_template('template_yolon', 'magik_model_yolov5.bin', 'JZDL_YOLON_TEMPLATE', 'YOLOv5 sample')
    else:
        step(2, total, 'persondet starting weights')
        get_template()

    if distill in TEACHERS or distill in V9_TEACHERS:
        print('  teacher for distillation: %s (%s)' % (distill, 'MultimediaTechLab, MIT' if distill in V9_TEACHERS else 'Megvii, Apache-2.0'))
        sys.path.insert(0, os.path.join(HERE, 'data'))
        import fetch_pretrained
        pre = os.environ.setdefault('THINGINO_PRETRAINED', os.path.join(HERE, 'cache', 'pretrained'))
        fetch_pretrained.main([pre, '--only', distill])

    step(3, total, 'dataset (COCO + Open Images, %d classes, ~4.5 GB)' % len(CLASSES))
    data_root = os.path.join(work, 'dataset')
    counts = get_dataset(data_root, arg(a, '--jobs', 32), limit, status)

    if ogx_only:
        step(4, total, 'self-test: float ONNX export & OGX op coverage')
        status.update(force=True, stage='selftest')
        st = selftest_ogx(data_root, dev, '--force' in a, init, arch)

        use_ema = '--no-ema' not in a
        te = arg(a, '--teacher-epochs', 1 if quick else 30)
        step(5, total, 'training: %d epochs (float, ema=%s), batch %d, lr %g on %s (%s)' % (epochs, use_ema, bs, lr, dev, gpu or dev))
        print('  live status: %s' % status.path)
        import torch, yolov9
        import train as train_mod
        train_mod.MIN_BOX_TRAIN[0] = arg(a, '--min-box', train_mod.MIN_BOX)
        from train import train_float_ogx, float_start_net, model_conf
        tnet = None
        if distill in V9_TEACHERS:
            tnet = yolov9.build_teacher(distill, CLASSES, train_mod.H, train_mod.W)
            ck_arg = arg(a, '--teacher-ckpt', None)
            if ck_arg:                          # a teacher already fine-tuned on our classes: skip phase 0
                print('  phase 0: teacher %s loaded from %s (no teacher training)' % (distill, ck_arg))
                tck = torch.load(ck_arg, map_location='cpu', weights_only=True)
                tnet.load_state_dict(tck['net'] if 'best' in os.path.basename(ck_arg) else tck.get('ema', tck['net']))
            else:
                print('  phase 0: teacher %s, float fine-tune on our classes, %d epochs' % (distill, te))
                train_float_ogx(data_root, run_dir, epochs=te, bs=arg(a, '--teacher-bs', bs),
                                lr=arg(a, '--teacher-lr', 1e-3), limit=limit, workers=workers, dev=dev,
                                progress=make_progress(status, te), arch=arch, init='yolov9',
                                start_net=tnet, tag='teacher', use_ema=use_ema)
                status.done()
                tb_path = os.path.join(run_dir, 'teacher_best.pt')
                tl_path = os.path.join(run_dir, 'teacher_last.pt')
                tck = torch.load(tb_path if os.path.exists(tb_path) else tl_path, map_location='cpu', weights_only=True)
                tnet.load_state_dict(tck['net'] if os.path.exists(tb_path) else tck.get('ema', tck['net']))
            tnet.source = distill
        qat = '--qat' in a
        qat_from = os.path.abspath(arg(a, '--qat-from', None)) if qat else None
        if qat_from:
            if not os.path.exists(qat_from):
                raise SystemExit('--qat-from: %s does not exist' % qat_from)
            dst = os.path.join(run_dir, 'best.pt')
            if not os.path.exists(dst):
                shutil.copy(qat_from, dst)
            fck = torch.load(dst, map_location='cpu', weights_only=True)
            history, best = [], float(fck.get('mean', fck.get('best', -1.0)))
            print('  phase 1: skipped (--qat-from %s, float mean AP50 %.3f); QAT fine-tunes from it'
                  % (qat_from, best))
        else:
            if tnet is not None:
                print('  phase 1: student %s, %d epochs, distilled from %s (kd=%g)' % (arch, epochs, distill, kd_w))
            history, best = train_float_ogx(data_root, run_dir, epochs=epochs, bs=bs, lr=lr, limit=limit,
                                            workers=workers, dev=dev, progress=make_progress(status, epochs),
                                            arch=arch, init=init, teacher=tnet, kd_w=kd_w, use_ema=use_ema)

        if qat:
            from train import train_qat_ogx
            qa_epochs = arg(a, '--qat-epochs', 1 if quick else 30)
            qa_lr = arg(a, '--qat-lr', 5e-4)
            qa_bs = arg(a, '--qat-bs', bs)
            print('  phase 1b: fake-quant QAT, %d epochs, lr %g, bs %d (T31 6-bit semantics, qat/qsum.py)'
                  % (qa_epochs, qa_lr, qa_bs))
            qhist, qbest, _ = train_qat_ogx(data_root, run_dir, epochs=qa_epochs, bs=qa_bs, lr=qa_lr,
                                            limit=limit, workers=workers, dev=dev,
                                            progress=make_progress(status, qa_epochs),
                                            teacher=tnet, kd_w=kd_w,
                                            float_ck=os.path.join(run_dir, 'best.pt'),
                                            arch=arch, init=init,
                                            calib_batches=arg(a, '--qat-calib-batches', 16),
                                            use_ema=use_ema)
            status.done()
            print('  QAT best mean AP50 %.3f (float stage: %.3f)' % (qbest, best))

        step(6, total, 'ONNX export: float ONNX from best checkpoint')
        status.update(force=True, stage='export_onnx')
        ck = torch.load(os.path.join(run_dir, 'qat_best.pt' if qat else 'best.pt'),
                        map_location='cpu', weights_only=True)
        if qat:
            import qsum
            net = float_start_net(arch, 'scratch')          # float form (BN on) to fold from
            net.load_state_dict(torch.load(os.path.join(run_dir, 'best.pt'),
                                           map_location='cpu', weights_only=True)['net'])
            net, fq = qsum.make_qat_net(net, qmax=63)
            net.load_state_dict(ck['net'])                   # QAT-trained weights + calibrated scales
            qsum.disable_qat(net, fq)
        else:
            net = float_start_net(arch, 'scratch')
            net.load_state_dict(ck['net'])
        net.eval()
        out = os.path.join(HERE, 'out', name)
        os.makedirs(out, exist_ok=True)
        onnx_out = os.path.join(out, 'model.onnx')
        onnx_rep = yolov9.export_yolov9_onnx(net, train_mod.H, train_mod.W, onnx_out + '.tmp',
                                             check_frames=val_frames(data_root, 4))
        os.replace(onnx_out + '.tmp', onnx_out)
        d = onnx_rep.get('onnx_vs_torch_max_diff')
        dr = onnx_rep.get('onnx_vs_torch_rel_diff')
        print('  model.onnx (epoch %d): %.1f MB, ONNX == PyTorch: max diff %s, relative %s' % (
            ck['epoch'] + 1, onnx_rep['onnx_bytes'] / 2 ** 20, '%.2e' % d if d is not None else 'n/a',
            '%.2e' % dr if dr is not None else 'n/a'))
        if (dr is None or dr >= yolov9.ONNX_REL_TOL) and '--force' not in a:
            raise SystemExit('ONNX export verification failed (relative diff %s, limit %g); pass --force to ignore'
                             % (dr, yolov9.ONNX_REL_TOL))
        with open(os.path.join(out, 'model.conf'), 'w') as f:
            f.write(model_conf(net))
        shutil.copy(os.path.join(run_dir, 'log.txt'), os.path.join(out, 'log.txt'))
        shutil.copy(os.path.join(run_dir, 'qat_best.pt' if qat else 'best.pt'),
                    os.path.join(out, 'checkpoint.pt'))

        step(7, total, 'OGX export: int8 conversion via tools/onnx2ogx/convert.py')
        status.update(force=True, stage='export_ogx')
        ogx_rep = export_ogx_stage(a, net, onnx_out, data_root, out, dev, limit)

        import numpy, torchvision
        report = dict(
            name=name, quick=quick, finished=time.strftime('%Y-%m-%d %H:%M:%S'), total_time=fmt_t(time.time() - t0),
            machine=dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__,
                         torchvision=torchvision.__version__, numpy=numpy.__version__, device=dev, gpu=gpu,
                         cpus=os.cpu_count()),
            settings=dict(epochs=epochs, bs=bs, lr=lr, workers=workers, limit=limit, init=init, arch=arch,
                          input='%dx%d' % (train_mod.W, train_mod.H), min_box=arg(a, '--min-box', 12),
                          distill=distill, kd=kd_w if distill != 'none' else 0,
                          teacher_epochs=te if (distill in V9_TEACHERS and not arg(a, '--teacher-ckpt', None)) else 0, ema=use_ema,
                          ogx_act=ogx_act, ogx_eval=ogx_eval,
                          qat=qat, qat_epochs=arg(a, '--qat-epochs', 30) if qat else 0,
                          qat_lr=arg(a, '--qat-lr', 5e-4) if qat else 0,
                          qat_calib_batches=arg(a, '--qat-calib-batches', 16) if qat else 0),
            classes=CLASSES,
            dataset=counts, selftest=st,
            best=dict(epoch=ck['epoch'], mean_ap50=round(qbest if qat else best, 4),
                      float_mean_ap50=round(best, 4),
                      onnx_bytes=onnx_rep['onnx_bytes'],
                      onnx_md5=hashlib.md5(open(onnx_out, 'rb').read()).hexdigest(),
                      onnx_vs_torch_max_diff=d,
                      ogx_bytes=ogx_rep['ogx_bytes'], ogx_md5=ogx_rep['ogx_md5']),
            ogx=ogx_rep, history=(qhist if qat else history))
        rep_path = os.path.join(out, 'report.json')
        with open(rep_path + '.tmp', 'w') as f:
            json.dump(clean(report), f, indent=1)
        os.replace(rep_path + '.tmp', rep_path)
        status.update(force=True, stage='done', out=out)
        hist = qhist if qat else history
        b = hist[[h['epoch'] for h in hist].index(ck['epoch'])]['ap']
        print('\nDone in %s. Best epoch %d, AP50:' % (fmt_t(time.time() - t0), ck['epoch'] + 1))
        print('  %s PyTorch      %s' % ('QAT (fake-quant)' if qat else 'Float', aps_str(b)))
        bs_ = hist[[h['epoch'] for h in hist].index(ck['epoch'])].get('ap_sized', {}).get('medium_large')
        if bs_:
            print('    objects >= 32 px %s   (what a camera alert usually cares about)' % aps_str(bs_))
        q = (ogx_rep.get('int8_eval') or {}).get('ap50', {}).get('ogx_int8')
        if q:
            print('  OGX int8           %s   (%d-frame subset, see report.json)' % (aps_str(q), ogx_rep['int8_eval']['frames']))
        if not ogx_rep.get('strict', True):
            print('  WARNING: model.ogx did NOT pass convert.py --strict (act=%s past the 1.05 LSB per-layer bound);'
                  ' re-run with --ogx-act lut for exact SiLU LUTs' % ogx_rep.get('act'))
        send = ['model.onnx', 'model.ogx', 'model.conf', 'report.json', 'log.txt', 'checkpoint.pt']
        print('Please send us these files from\n  %s\n  %s' % (out, ', '.join(send)))
        if init == 'scratch':
            print('This model was trained from scratch on open data only (no Ingenic weights).')
        else:
            print('This model starts from MIT-licensed weights (WongKinYiu / MultimediaTechLab YOLO v9-t) and open data (no Ingenic weights).')
        return

    step(4, total, 'self-test: exact integer arithmetic')
    status.update(force=True, stage='selftest')
    st = selftest(data_root, dev, '--force' in a, init, arch)

    step(5, total, 'training: %d epochs, batch %d, lr %g on %s (%s)' % (epochs, bs, lr, dev, gpu or dev))
    print('  live status: %s' % status.path)
    import train as train_mod
    train_mod.MIN_BOX_TRAIN[0] = arg(a, '--min-box', train_mod.MIN_BOX)
    from train import train
    fe = arg(a, '--float-epochs', 1 if quick else (120 if init == 'scratch' else 80))
    te = arg(a, '--teacher-epochs', 1 if quick else 30)
    tnet = qteacher = None
    if distill in V9_TEACHERS:                  # phase 0: a YOLOv9 teacher (DFL heads) for the anchor-head student
        import torch, yolov9
        import train as train_mod
        from graphnet import STOCK_ANCHORS
        from train import train_float_ogx
        v9 = yolov9.build_teacher(distill, CLASSES, train_mod.H, train_mod.W)
        ck_arg = arg(a, '--teacher-ckpt', None)
        if ck_arg:                              # reuse a teacher already fine-tuned on our classes (skips phase 0)
            print('  phase 0: teacher %s loaded from %s (no teacher training)' % (distill, ck_arg))
            tck = torch.load(ck_arg, map_location='cpu', weights_only=True)
            v9.load_state_dict(tck['net'] if 'best' in os.path.basename(ck_arg) else tck.get('ema', tck['net']))
        else:
            print('  phase 0: teacher %s, float fine-tune on our classes, %d epochs' % (distill, te))
            train_float_ogx(data_root, run_dir, epochs=te, bs=arg(a, '--teacher-bs', bs),
                            lr=arg(a, '--teacher-lr', 1e-3), limit=limit, workers=workers, dev=dev,
                            progress=make_progress(status, te), arch='yolov9t', init='yolov9',
                            start_net=v9, tag='teacher', use_ema=True)
            status.done()
            tb_path = os.path.join(run_dir, 'teacher_best.pt')
            tl_path = os.path.join(run_dir, 'teacher_last.pt')
            tck = torch.load(tb_path if os.path.exists(tb_path) else tl_path, map_location='cpu', weights_only=True)
            v9.load_state_dict(tck['net'] if os.path.exists(tb_path) else tck.get('ema', tck['net']))
        v9.source = distill
        tnet = yolov9.AnchorTeacher(v9, STOCK_ANCHORS, len(CLASSES))
        qteacher = tnet
    if distill in TEACHERS:                     # phase 0: the teacher learns our classes (float), then is frozen
        import teacher as teacher_mod
        from graphnet import STOCK_ANCHORS
        from train import pretrain_float
        print('  phase 0: teacher %s, float fine-tune on our classes, %d epochs' % (distill, te))
        tnet, _ = pretrain_float(data_root, run_dir, epochs=te, bs=arg(a, '--teacher-bs', bs),
                                 lr=arg(a, '--teacher-lr', 1e-3), limit=limit, workers=workers, dev=dev,
                                 progress=make_progress(status, te), arch=arch, init='yolox', tag='teacher',
                                 start_net=teacher_mod.build(distill, CLASSES, STOCK_ANCHORS))
        tnet.source = distill
        status.done()
        qteacher = tnet
    if needs_float_stage(arch, init):
        from train import pretrain_float, make_qat_init, float_start_net
        if not os.path.exists(os.path.join(run_dir, 'qat_init.pt')):
            print('  phase 1: float %s, %d epochs (then BatchNorm folding + activation calibration)%s'
                  % ('pre-training' if init == 'scratch' else 'fine-tune', fe,
                     ', distilled from %s' % distill if tnet is not None else ''))
            fnet, _ = pretrain_float(data_root, run_dir, epochs=fe, bs=bs, lr=arg(a, '--float-lr', 2e-3 if accel else 1e-3),
                                     limit=limit, workers=workers, dev=dev, progress=make_progress(status, fe),
                                     arch=arch, init=init, teacher=tnet, kd_w=kd_w)
            status.done()
            make_qat_init(fnet, data_root, run_dir, limit)
        if distill == 'float':                  # the float twin (make_qat_init folded fnet in place: reload it)
            import torch
            qteacher = float_start_net(arch, init, data_root)
            qteacher.load_state_dict(torch.load(os.path.join(run_dir, 'float_last.pt'), map_location='cpu',
                                                weights_only=True)['net'])
            qteacher.source = 'float twin'
        print('  phase 2: quantisation-aware training, %d epochs%s'
              % (epochs, ', distilled from %s' % qteacher.source if qteacher is not None else ''))
    history, best = train(data_root, run_dir, epochs=epochs, bs=bs, lr=lr, limit=limit, workers=workers, dev=dev,
                          progress=make_progress(status, epochs), init=init, arch=arch, teacher=qteacher, kd_w=kd_w)

    step(6, total, 'T31 export: verify the JZDL model bit for bit')
    import torch, jzdl
    from train import build_net
    status.update(force=True, stage='export_t31')
    ck = torch.load(os.path.join(run_dir, 'best.pt'), map_location='cpu', weights_only=True)
    net = build_net(arch, 'persondet' if arch == 'yolon' else 'scratch')     # QAT form (yolon: from its template)
    net.load_state_dict(ck['net']); net.eval()
    with open(os.path.join(run_dir, 'model_best.bin'), 'rb') as f:
        data = f.read()
    exact, worst = bitwise_check(net, jzdl.Model.parse(data), val_frames(data_root, 4))
    print('  model_t31.bin (epoch %d) == trained PyTorch model, bit for bit: %s' % (ck['epoch'] + 1, exact))
    if not exact and '--force' not in a:
        raise SystemExit('T31 export verification failed (max diff %.2e); pass --force to ignore' % worst)
    out = os.path.join(HERE, 'out', name)
    os.makedirs(out, exist_ok=True)
    t31_out = os.path.join(out, 'model_t31.bin')
    with open(t31_out + '.tmp', 'wb') as f:
        f.write(data)
    os.replace(t31_out + '.tmp', t31_out)
    from train import model_conf
    with open(os.path.join(out, 'model.conf'), 'w') as f:    # rvd [motion] defaults (classes, anchors)
        f.write(model_conf(net))
    shutil.copy(os.path.join(run_dir, 'log.txt'), os.path.join(out, 'log.txt'))
    shutil.copy(os.path.join(run_dir, 'best.pt'), os.path.join(out, 'checkpoint.pt'))   # re-export source (T41, later fixes)

    status.update(force=True, stage='export_t41')
    if t41_from(a) == 'float':
        step(7, total, 'T41 export: float ONNX for the NNA converter, from the float stage (plain ReLU)')
        from train import float_start_net
        fnet = float_start_net(arch, init)          # architecture only: the float stage's weights go in
        fnet.load_state_dict(torch.load(os.path.join(run_dir, 'float_last.pt'), map_location='cpu',
                                        weights_only=True)['net'])
        t41 = export_t41_stage(a, fnet.eval(), data_root, out, dev, limit, clip=False, t31_net=net)
    else:
        step(7, total, 'T41 export: float ONNX for the NNA converter')
        t41 = export_t41_stage(a, net, data_root, out, dev, limit)

    import numpy, torchvision
    report = dict(
        name=name, quick=quick, finished=time.strftime('%Y-%m-%d %H:%M:%S'), total_time=fmt_t(time.time() - t0),
        machine=dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__,
                     torchvision=torchvision.__version__, numpy=numpy.__version__, device=dev, gpu=gpu,
                     cpus=os.cpu_count()),
        settings=dict(epochs=epochs, bs=bs, lr=lr, workers=workers, limit=limit, init=init, arch=arch,
                      input='%dx%d' % (train_mod.W, train_mod.H), min_box=arg(a, '--min-box', 12),
                      float_epochs=fe if needs_float_stage(arch, init) else 0,
                      distill=distill, kd=kd_w if distill != 'none' else 0, t41_from=t41_from(a),
                      teacher_epochs=te if (distill in TEACHERS or (distill in V9_TEACHERS and not arg(a, '--teacher-ckpt', None))) else 0),
        classes=CLASSES,
        dataset=counts, selftest=st,
        best=dict(epoch=ck['epoch'], mean_ap50=round(best, 4), model_md5=hashlib.md5(data).hexdigest(),
                  bytes=len(data), bit_exact=exact, max_diff=worst),
        t41=t41, history=history)
    rep_path = os.path.join(out, 'report.json')
    with open(rep_path + '.tmp', 'w') as f:
        json.dump(clean(report), f, indent=1)
    os.replace(rep_path + '.tmp', rep_path)
    status.update(force=True, stage='done', out=out)
    b = history[[h['epoch'] for h in history].index(ck['epoch'])]['ap']
    print('\nDone in %s. Best epoch %d, AP50:' % (fmt_t(time.time() - t0), ck['epoch'] + 1))
    print('  T31 (exact)        %s' % aps_str(b))
    bs_ = history[[h['epoch'] for h in history].index(ck['epoch'])].get('ap_sized', {}).get('medium_large')
    if bs_:
        print('    objects >= 32 px %s   (what a camera alert usually cares about)' % aps_str(bs_))
    print('  T41 float ONNX     %s   (before the NNA\'s int8 conversion)' % aps_str(t41['float_ap50']))
    q = (t41.get('int8_eval') or {}).get('ap50', {}).get('t41_int8')
    if q:
        print('  T41 int8 (NNA sim) %s   (%d-frame subset, see report.json)' % (aps_str(q), t41['int8_eval']['frames']))
    send = (['model_t31.bin', 'model_t41.onnx'] + (['model_t41.bin'] if t41.get('bin') else [])
            + ['model.conf', 'report.json', 'log.txt', 'checkpoint.pt'])
    print('Please send us these files from\n  %s\n  %s' % (out, ', '.join(send)))
    if init == 'scratch':
        print('This model was trained from scratch on open data only (no Ingenic weights).')
    elif init in ('yolox', 'mnv4'):
        print('This model starts from Apache-2.0 weights (%s) and open data (no Ingenic weights).'
              % (('Megvii YOLOX-Tiny' if arch == 'yoloxt' else 'Megvii YOLOX-Nano') if init == 'yolox'
                 else 'timm MobileNetV4, Megvii YOLOX-Nano'))
    else:
        print('Don\'t publish the models or the checkpoint: they are derived from Ingenic\'s %s weights.' % ('YOLOv5 sample' if arch == 'yolon' else 'persondet'))

if __name__ == '__main__':
    try:
        main(sys.argv)
    except KeyboardInterrupt:
        print('\nstopped. Run the same command again to resume.')
        sys.exit(130)
