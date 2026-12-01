"""Zero-shot healthy-vs-damaged probe on Cameroon field images.

Treats the PlantVillage 4-class checkpoints as a binary detector:
  damaged probability = 1 - P(Healthy)
and tests it against the Cameroon healthy (S) vs FAW-related (M1) labels.
This is a first look only; the proper benchmark is field-disjoint training.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import roc_auc_score, accuracy_score
import timm

ROOT = Path(__file__).resolve().parents[1]
D1 = ROOT / "data/cameroon_maize/originals/Data/Directory 1"
TF = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

class Img(Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        path, y = self.items[i]
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        return TF(im), y

def build(key):
    if key == 'resnet18':
        return timm.create_model('resnet18.a1_in1k', pretrained=False, num_classes=4)
    return timm.create_model('deit_tiny_patch16_224.fb_in1k', pretrained=False, num_classes=4, img_size=224)

def run(model, items):
    dl = DataLoader(Img(items), batch_size=32, shuffle=False, num_workers=0)
    model.eval(); probs = []
    with torch.inference_mode():
        for x, _ in dl:
            probs.append(torch.softmax(model(x).float(), dim=1).cpu().numpy())
    return np.concatenate(probs)  # 4-class [Healthy, rust, GLS, NLB]

rows = [r for r in csv.DictReader(open(ROOT / 'data/cameroon_maize_manifest.tsv'), delimiter='\t')
        if r['cond'] in ('S', 'M1') and r['decode'] == 'ok']
items = [(D1 / r['name'], 0 if r['cond'] == 'S' else 1) for r in rows]
y = np.array([b for _, b in items])
print('S/M1 images:', len(items), '| S:', int((y == 0).sum()), 'M1:', int((y == 1).sum()))

for key, ckpt in [('resnet18', 'results/archive/resnet18_standard_best.pt'),
                  ('deit_tiny', 'results/archive/deit_tiny_standard_best.pt')]:
    model = build(key)
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    p = run(model, items)
    damaged = 1.0 - p[:, 0]
    pred = (damaged > 0.5).astype(int)
    auc = roc_auc_score(y, damaged)
    acc = accuracy_score(y, pred)
    # healthy recall / damaged recall
    hr = float(((pred == 0) & (y == 0)).sum() / (y == 0).sum())
    dr = float(((pred == 1) & (y == 1)).sum() / (y == 1).sum())
    print(f'\n{key}: AUC={auc:.3f}  acc@{0.5}={acc:.3f}  healthy_recall={hr:.3f}  damaged_recall={dr:.3f}')
    # per field
    by = defaultdict(list)
    for r, d in zip(rows, damaged):
        by[r['field']].append((0 if r['cond'] == 'S' else 1, d))
    both = defaultdict(list)
    for f in sorted(by, key=lambda x: int(x[1:])):
        fy = np.array([a for a, _ in by[f]]); fd = np.array([d for _, d in by[f]])
        if len(set(fy)) < 2:
            print(f'  {f}: n={len(fy)} single-class, mean damaged-prob={fd.mean():.3f}')
            continue
        fa = roc_auc_score(fy, fd)
        both[f] = (fy, fd)
        print(f'  {f}: n={len(fy)} (S={(fy==0).sum()},M1={(fy==1).sum()}) AUC={fa:.3f} mean damaged-prob={fd.mean():.3f}')
    fy6 = np.concatenate([v[0] for v in both.values()]); fd6 = np.concatenate([v[1] for v in both.values()])
    print(f'  six-field combined: n={len(fy6)} AUC={roc_auc_score(fy6, fd6):.3f}')
