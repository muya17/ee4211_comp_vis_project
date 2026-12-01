#!/usr/bin/env python
"""3-class maize model: train ResNet-18 + DeiT-Tiny on PlantVillage, evaluate
zero-shot on PlantDoc raw + Cropped-PlantDoc.

Auto-generated from maize_3class_train_eval.ipynb (code cells 4-14) for
non-interactive HPC execution. Cell 2 (pip install) is handled by the job
environment; cell 16 (google.colab download) is replaced by plain output
packaging.
"""
import os, shutil, json as _json, pathlib
print("CWD:", os.getcwd(), flush=True)
print("CUDA:", __import__("torch").cuda.is_available(), flush=True)
if __import__("torch").cuda.is_available():
    print("GPU:", __import__("torch").cuda.get_device_name(0), flush=True)

# ===== notebook cell 4 =====
import io, json, zipfile, urllib.request
from pathlib import Path

REPO = 'https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main'
OUT = Path('plantvillage_maize')

def fetch_text(url):
    with urllib.request.urlopen(url) as r:
        return r.read().decode('utf-8')

def map_maize_label(name):
    t = name.lower().replace('_', ' ').replace('-', ' ')
    if 'corn' not in t and 'maize' not in t:
        return None
    if 'common rust' in t: return 'Common rust'
    if 'gray leaf spot' in t or 'grey leaf spot' in t: return 'Gray leaf spot'
    if 'northern leaf blight' in t or 'northern corn leaf blight' in t: return 'Northern leaf blight'
    if 'healthy' in t: return 'Healthy'
    return None

train = [l.strip() for l in fetch_text(f'{REPO}/splits/color_train.txt').splitlines() if l.strip()]
test  = [l.strip() for l in fetch_text(f'{REPO}/splits/color_test.txt').splitlines() if l.strip()]
selected = {}
for line in train + test:
    p = line.split('/')
    if len(p) >= 4:
        m = map_maize_label(p[2])
        if m: selected[p[2]] = m

class CachedRangeZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, method='HEAD')
        with urllib.request.urlopen(req) as r:
            self.length = int(r.headers['Content-Length'])
        self.pos = 0
        self.chunks = []
    def seekable(self): return True
    def readable(self): return True
    def prefetch_range(self, a, b):
        a, b = max(0, a), min(self.length - 1, b)
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={a}-{b}'})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        self.chunks.append((a, a + len(data), data))
    def seek(self, off, whence=0):
        if whence == 0: self.pos = off
        elif whence == 1: self.pos += off
        elif whence == 2: self.pos = self.length + off
        return self.pos
    def tell(self): return self.pos
    def read(self, size=-1):
        if size == 0: return b''
        end = self.length if size < 0 else min(self.length, self.pos + size)
        for a, b, d in reversed(self.chunks):
            if a <= self.pos and end <= b:
                out = d[self.pos - a:end - a]
                self.pos = end
                return out
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{end - 1}'})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        self.pos += len(data)
        return data

crz = CachedRangeZip(f'{REPO}/data.zip')
crz.prefetch_range(crz.length - 16 * 1024 * 1024, crz.length - 1)
zf = zipfile.ZipFile(crz)
infos = [i for i in zf.infolist()
         if not i.filename.endswith('/') and len(i.filename.split('/')) >= 4
         and i.filename.split('/')[1] == 'color' and i.filename.split('/')[2] in selected]
infos.sort(key=lambda x: x.header_offset)
spans = []
for i in infos:
    lo, hi = i.header_offset, i.header_offset + i.compress_size + 512
    if spans and lo <= spans[-1][1] + 65536:
        spans[-1][1] = max(spans[-1][1], hi)
    else:
        spans.append([lo, hi])
for lo, hi in spans:
    crz.prefetch_range(lo, hi)
for i in infos:
    dest = OUT / i.filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(zf.read(i.filename))
print('downloaded', len(infos), 'maize images')

# ===== notebook cell 6 =====
import json, urllib.request
import numpy as np
from pathlib import Path

REPO = 'https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main'
CLASS4 = ['Healthy', 'Common rust', 'Gray leaf spot', 'Northern leaf blight']
CLASS3 = ['Common rust', 'Gray leaf spot', 'Northern leaf blight']
SEED = 4211
VALIDATION_FRACTION = 0.20

def fetch_text(url):
    with urllib.request.urlopen(url) as r:
        return r.read().decode('utf-8')

train = [l.strip() for l in fetch_text(f'{REPO}/splits/color_train.txt').splitlines() if l.strip()]
test  = [l.strip() for l in fetch_text(f'{REPO}/splits/color_test.txt').splitlines() if l.strip()]
leaf_map = json.loads(fetch_text(f'{REPO}/leaf_grouping/leaf-map.json'))

def map_maize_label(name):
    t = name.lower().replace('_', ' ').replace('-', ' ')
    if 'corn' not in t and 'maize' not in t: return None
    if 'common rust' in t: return 'Common rust'
    if 'gray leaf spot' in t or 'grey leaf spot' in t: return 'Gray leaf spot'
    if 'northern leaf blight' in t: return 'Northern leaf blight'
    if 'healthy' in t: return 'Healthy'
    return None

def extract_leaf_id(path):
    parts = path.split('/')
    cls, fn = parts[2], parts[3]
    ident = fn.replace('_final_masked', '')
    if '___' in ident: ident = ident.split('___')[-1]
    ident = ident.split('copy')[0]
    for e in ('.jpg', '.JPG', '.png', '.PNG'): ident = ident.replace(e, '')
    ident = ident.strip()
    key = ident.lower().strip()
    if key in leaf_map:
        sug = leaf_map[key]
        if len(sug) == 1: return sug[0]
        for s in sug:
            if cls in s: return s
    return f'{cls}:::{key}'

rows = []
for line in train + test:
    p = line.split('/')
    if len(p) < 4 or p[1] != 'color': continue
    label = map_maize_label(p[2])
    if label is None: continue
    rows.append({'path': line, 'label': label, 'leaf': extract_leaf_id(line)})

rng = np.random.default_rng(SEED)
tr, va, te = set(), set(), set()
for cls in CLASS4:
    leaves = sorted({r['leaf'] for r in rows if r['label'] == cls})
    rng.shuffle(leaves)
    nt = int(round(0.20 * len(leaves)))
    nv = int(round(VALIDATION_FRACTION * (len(leaves) - nt)))
    te.update(leaves[:nt]); va.update(leaves[nt:nt + nv]); tr.update(leaves[nt + nv:])

train_all = [r for r in rows if r['label'] in CLASS3 and (r['leaf'] in tr or r['leaf'] in va)]
test_ds   = [r for r in rows if r['label'] in CLASS3 and r['leaf'] in te]
train_idx = [i for i, r in enumerate(train_all) if r['leaf'] in tr]
val_idx   = [i for i, r in enumerate(train_all) if r['leaf'] in va]
print('train/val/test:', len(train_idx), len(val_idx), len(test_ds))
print('class counts train:', {c: sum(1 for i in train_idx if train_all[i]['label'] == c) for c in CLASS3})
print('class counts test :', {c: sum(1 for r in test_ds if r['label'] == c) for c in CLASS3})

# ===== notebook cell 8 =====
import random, torch, numpy as np
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

CLASS3 = ['Common rust', 'Gray leaf spot', 'Northern leaf blight']
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2

train_tf = transforms.Compose([
    transforms.Resize(256), transforms.RandomCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(), transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)])
eval_tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

class Subset(Dataset):
    def __init__(self, rows, indices, transform):
        self.rows = rows; self.indices = list(map(int, indices)); self.transform = transform
    def __len__(self): return len(self.indices)
    def __getitem__(self, i):
        r = self.rows[self.indices[i]]
        with Image.open('plantvillage_maize/' + r['path']) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
        return self.transform(im), CLASS3.index(r['label'])

def make_loaders():
    train_set = Subset(train_all, train_idx, train_tf)
    val_set   = Subset(train_all, val_idx, eval_tf)
    test_set  = Subset(test_ds, range(len(test_ds)), eval_tf)
    common = {'batch_size': BATCH_SIZE, 'num_workers': NUM_WORKERS,
              'pin_memory': torch.cuda.is_available(), 'persistent_workers': NUM_WORKERS > 0}
    gen = torch.Generator().manual_seed(4211)
    return (DataLoader(train_set, shuffle=True, generator=gen, **common),
            DataLoader(val_set, shuffle=False, **common),
            DataLoader(test_set, shuffle=False, **common))

def seed_everything(seed=4211):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

# ===== notebook cell 10 =====
import time, json
from pathlib import Path
import timm
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', DEVICE)
EPOCHS = 5
PATIENCE = 2
MODEL_NAMES = {'resnet18': 'resnet18.a1_in1k', 'deit_tiny': 'deit_tiny_patch16_224.fb_in1k'}

def build_model(key):
    kw = {'pretrained': True, 'num_classes': 3}
    if key == 'deit_tiny': kw['img_size'] = IMAGE_SIZE
    return timm.create_model(MODEL_NAMES[key], **kw).to(DEVICE)

def predict(model, loader):
    model.eval()
    y, p, probs = [], [], []
    with torch.inference_mode():
        for x, t in loader:
            x = x.to(DEVICE)
            with torch.autocast(device_type='cuda', enabled=DEVICE.type == 'cuda'):
                out = model(x)
            pr = torch.softmax(out.float(), dim=1).cpu().numpy()
            probs.append(pr); y.extend(t.tolist()); p.extend(pr.argmax(1).tolist())
    return np.asarray(y), np.asarray(p), np.concatenate(probs)

def macro_f1(y, p):
    return f1_score(y, p, average='macro', zero_division=0)

def train_one(key):
    seed_everything()
    train_loader, val_loader, test_loader = make_loaders()
    model = build_model(key)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE.type == 'cuda')
    ckpt = Path(f'3class_{key}_best.pt')
    best, stale = -1.0, 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train(); running = 0.0
        for x, t in train_loader:
            x, t = x.to(DEVICE), t.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', enabled=DEVICE.type == 'cuda'):
                loss = crit(model(x), t)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            running += loss.item() * len(t)
        vy, vp, _ = predict(model, val_loader)
        f1 = macro_f1(vy, vp)
        history.append({'epoch': epoch, 'train_loss': running / len(train_loader.dataset), 'val_macro_f1': float(f1)})
        print(f'{key} epoch {epoch}: val macro-F1 {f1:.4f}')
        if f1 > best:
            best, stale = float(f1), 0
            torch.save(model.state_dict(), ckpt)
        else:
            stale += 1
            if stale >= PATIENCE:
                print('early stop'); break
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    ty, tp, _ = predict(model, test_loader)
    res = {'model': key, 'best_val_macro_f1': best, 'history': history,
           'test_accuracy': float(accuracy_score(ty, tp)), 'test_macro_f1': float(macro_f1(ty, tp))}
    print(key, 'test acc', res['test_accuracy'], 'macro-F1', res['test_macro_f1'])
    del model, train_loader, val_loader, test_loader
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return res

results = []
for key in ['resnet18', 'deit_tiny']:
    results.append(train_one(key))
    with open('3class_results.json', 'w') as f:
        json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))

# ===== notebook cell 12 =====
from huggingface_hub import hf_hub_download
import zipfile
zip_path = hf_hub_download(repo_id='muya-codes/plantdoc-maize-eval',
                           filename='plantdoc_maize_eval.zip', repo_type='dataset')
with zipfile.ZipFile(zip_path) as z:
    z.extractall('plantdoc_maize_eval')
print('extracted plantdoc_maize_eval')

# ===== notebook cell 14 =====
import csv
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageOps
from sklearn.metrics import f1_score

CLASS3 = ['Common rust', 'Gray leaf spot', 'Northern leaf blight']
meta = {r['class']: int(r['index']) for r in csv.DictReader(open('plantdoc_maize_eval/meta.tsv'), delimiter='\t')}
raw = list(csv.DictReader(open('plantdoc_maize_eval/raw.tsv'), delimiter='\t'))
cpd = list(csv.DictReader(open('plantdoc_maize_eval/cpd.tsv'), delimiter='\t'))

class PD(Dataset):
    def __init__(self, items):
        self.items = items  # (path, label)
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
        return eval_tf(im), label

def eval_model(key):
    model = build_model(key)
    model.load_state_dict(torch.load(f'3class_{key}_best.pt', map_location=DEVICE, weights_only=True))
    model.eval()
    def run(items):
        dl = DataLoader(PD(items), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
        probs = []
        with torch.inference_mode():
            for x, _ in dl:
                with torch.autocast(device_type='cuda', enabled=DEVICE.type == 'cuda'):
                    probs.append(torch.softmax(model(x.to(DEVICE)).float(), dim=1).cpu().numpy())
        return np.concatenate(probs)
    def acc(y, p): return float((np.asarray(y) == np.asarray(p)).mean())
    def mf(y, p): return float(f1_score(y, p, average='macro', zero_division=0))

    out = {}
    for name, rows, unit in [('raw_test', [r for r in raw if r['split'] == 'test'], 'image'),
                             ('raw_probe', [r for r in raw if r['split'] == 'train'], 'image')]:
        items = [('plantdoc_maize_eval/' + r['image_path'], meta[r['class']]) for r in rows]
        pr = run(items); p = pr.argmax(1); y = [meta[r['class']] for r in rows]
        out[name] = {'acc': acc(y, p), 'macro_f1': mf(y, p), 'n': len(rows)}

    for split_name, split_val in [('cpd_test', 'test'), ('cpd_probe', 'train')]:
        rows = [r for r in cpd if r['parent_split'] == split_val]
        items = [('plantdoc_maize_eval/' + r['crop_path'], meta[r['class']]) for r in rows]
        pr = run(items); p = pr.argmax(1); y = [meta[r['class']] for r in rows]
        out[split_name + '_crop'] = {'acc': acc(y, p), 'macro_f1': mf(y, p), 'n': len(rows)}
        groups = defaultdict(list)
        for r in rows: groups[r['parent_image']].append(r)
        yp, pp = [], []
        for parent, gs in groups.items():
            gpr = run([('plantdoc_maize_eval/' + g['crop_path'], meta[g['class']]) for g in gs]).mean(0)
            yp.append(meta[gs[0]['class']]); pp.append(int(gpr.argmax()))
        out[split_name + '_parent'] = {'acc': acc(yp, pp), 'macro_f1': mf(yp, pp), 'n': len(groups)}
    return out

all_res = {}
for key in ['resnet18', 'deit_tiny']:
    all_res[key] = eval_model(key)
    print(key, {k: (round(v['acc'], 3), round(v['macro_f1'], 3), v['n']) for k, v in all_res[key].items()})
with open('plantdoc_3class_results.json', 'w') as f:
    import json as _json
    _json.dump(all_res, f, indent=2)

# ===== replace notebook cell 16 (colab download) =====
os.makedirs("out", exist_ok=True)
for f in ["3class_results.json", "plantdoc_3class_results.json",
          "3class_resnet18_best.pt", "3class_deit_tiny_best.pt"]:
    if os.path.exists(f):
        shutil.copy(f, "out/" + f)
shutil.make_archive("maize_3class_outputs", "zip", ".", "out")
print("outputs:", sorted(os.listdir("out")), flush=True)
print("DONE", flush=True)
