"""Field-disjoint healthy (S) vs FAW-related (M1) benchmark on the Cameroon archive.

Leave-one-field-out: hold out one of C2/C4/C5/C7/C8/C9, train on the other five,
evaluate on the held-out field. Runs ResNet-18 and DeiT-Tiny (2 classes).
Downloads the S/M1 bundle and the Directory-2 foreground masks from
`muya-codes/cameroon-maize-field`.

--crop none    : whole image (baseline)
--crop rect    : crop to the leaf bounding box, keep the real pixels
--crop masked  : crop to the leaf box, set pixels outside the mask to black
"""
import argparse, csv, json, random, time, zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps, ImageFile
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from huggingface_hub import hf_hub_download
import timm

ImageFile.LOAD_TRUNCATED_IMAGES = True
ROOT = Path(__file__).resolve().parent
FIELDS = ['C2', 'C4', 'C5', 'C7', 'C8', 'C9']
MEAN = (0.485, 0.456, 0.406); STD = (0.229, 0.224, 0.225)
REPO = 'muya-codes/cameroon-maize-field'

train_tf = transforms.Compose([transforms.Resize(256), transforms.RandomCrop(224),
                               transforms.RandomHorizontalFlip(), transforms.ToTensor(),
                               transforms.Normalize(MEAN, STD)])
eval_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                              transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

class C(Dataset):
    def __init__(self, items, tf, masks=None, crop='none'):
        self.items, self.tf, self.masks, self.crop = items, tf, masks or {}, crop
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        path, y = self.items[i]
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
        if self.crop != 'none' and str(path) in self.masks:
            with Image.open(self.masks[str(path)]) as m:
                m = m.convert('L').resize(im.size, Image.NEAREST)
            a = np.asarray(m)
            ys, xs = np.where(a > 127)
            if len(xs):
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                im = im.crop((x0, y0, x1, y1))
                if self.crop == 'masked':
                    m2 = np.asarray(m.crop((x0, y0, x1, y1)))
                    arr = np.asarray(im).copy()
                    arr[m2 <= 127] = 0
                    im = Image.fromarray(arr)
        return self.tf(im), y

def seed_all(s=4211):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def build(key):
    if key == 'resnet18':
        return timm.create_model('resnet18.a1_in1k', pretrained=True, num_classes=2)
    return timm.create_model('deit_tiny_patch16_224.fb_in1k', pretrained=True, num_classes=2, img_size=224)

def predict(model, loader, dev):
    model.eval(); ps, ys = [], []
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(dev)
            with torch.autocast(device_type='cuda', enabled=dev.type == 'cuda'):
                out = model(x)
            ps.append(torch.softmax(out.float(), dim=1).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(ps), np.concatenate(ys)

def train_fold(key, train_items, val_items, epochs, batch, dev, masks, crop, seed):
    seed_all(seed)
    model = build(key).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    tl = DataLoader(C(train_items, train_tf, masks, crop), batch_size=batch, shuffle=True, num_workers=0)
    vl = DataLoader(C(val_items, eval_tf, masks, crop), batch_size=batch, shuffle=False, num_workers=0)
    best, stale, best_w = -1.0, 0, None
    for ep in range(1, epochs + 1):
        model.train(); run = 0.0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', enabled=dev.type == 'cuda'):
                loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item() * len(y)
        vp, vy = predict(model, vl, dev)
        f1 = f1_score(vy, vp.argmax(1), average='macro', zero_division=0)
        if f1 > best:
            best, stale, best_w = float(f1), 0, {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 2: break
    model.load_state_dict(best_w); return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['resnet18', 'deit_tiny'])
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--crop', default='none', choices=['none', 'rect', 'masked'])
    ap.add_argument('--seed', type=int, default=4211)
    ap.add_argument('--out', default='results/cameroon_field_results.json')
    args = ap.parse_args()
    dev = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                       else ('cuda' if args.device == 'cuda' else 'cpu'))
    print('device:', dev, '| crop:', args.crop)

    EVAL = ROOT / 'data/cameroon_field_eval'
    if not (EVAL / 'cameroon_field.tsv').exists():
        zp = hf_hub_download(repo_id=REPO, filename='cameroon_field_eval.zip', repo_type='dataset')
        with zipfile.ZipFile(zp) as z:
            z.extractall(EVAL)
    rows = [r for r in csv.DictReader(open(EVAL / 'cameroon_field.tsv'), delimiter='\t')]
    items = [(EVAL / r['image_path'], int(r['label'])) for r in rows]
    by_field = defaultdict(list)
    for (p, y), r in zip(items, rows):
        by_field[r['field']].append((p, y))
    print('images:', len(items), {f: len(by_field[f]) for f in FIELDS})

    masks = {}
    if args.crop != 'none':
        MDIR = ROOT / 'data/cameroon_field_masks'
        if not (MDIR / 'mask.tsv').exists():
            zm = hf_hub_download(repo_id=REPO, filename='cameroon_field_masks.zip', repo_type='dataset')
            with zipfile.ZipFile(zm) as z:
                z.extractall(MDIR)
        for r in csv.DictReader(open(MDIR / 'mask.tsv'), delimiter='\t'):
            masks[str(EVAL / r['image_path'])] = str(MDIR / r['mask_path'])
        print('masks:', len(masks))

    results = {}
    for key in args.models:
        folds = {}
        for held in FIELDS:
            t0 = time.time()
            train_items = [it for f in FIELDS if f != held for it in by_field[f]]
            rng = np.random.default_rng(args.seed)
            idx = np.arange(len(train_items)); rng.shuffle(idx)
            nv = int(0.2 * len(idx))
            val_idx, tr_idx = idx[:nv], idx[nv:]
            val_items = [train_items[i] for i in val_idx]
            tr_items = [train_items[i] for i in tr_idx]
            model = train_fold(key, tr_items, val_items, args.epochs, args.batch_size, dev, masks, args.crop, args.seed)
            tl = DataLoader(C(by_field[held], eval_tf, masks, args.crop), batch_size=args.batch_size, shuffle=False, num_workers=0)
            p, y = predict(model, tl, dev)
            damaged = p[:, 1]
            pred = damaged > 0.5
            fold = {
                'held_field': held, 'n': len(y),
                'n_S': int((y == 0).sum()), 'n_M1': int((y == 1).sum()),
                'accuracy': float(accuracy_score(y, pred)),
                'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
                'auc': float(roc_auc_score(y, damaged)),
                'healthy_recall': float(((pred == 0) & (y == 0)).sum() / (y == 0).sum()),
                'damaged_recall': float(((pred == 1) & (y == 1)).sum() / (y == 1).sum()),
            }
            folds[held] = fold
            print(f'  {key} {held}: acc={fold["accuracy"]:.3f} auc={fold["auc"]:.3f} '
                  f'macro_f1={fold["macro_f1"]:.3f} ({time.time()-t0:.0f}s)', flush=True)
            del model
            if dev.type == 'cuda': torch.cuda.empty_cache()
        allf = list(folds.values())
        conf = [f for f in allf if f['held_field'] not in ('C7', 'C9')]
        results[key] = {
            'crop': args.crop,
            'seed': args.seed,
            'folds': folds,
            'mean_auc': float(np.mean([f['auc'] for f in allf])),
            'mean_accuracy': float(np.mean([f['accuracy'] for f in allf])),
            'mean_macro_f1': float(np.mean([f['macro_f1'] for f in allf])),
            'mean_auc_excl_conflicted': float(np.mean([f['auc'] for f in conf])),
            'mean_accuracy_excl_conflicted': float(np.mean([f['accuracy'] for f in conf])),
        }
        print(f'{key}: mean_auc={results[key]["mean_auc"]:.3f} '
              f'mean_acc={results[key]["mean_accuracy"]:.3f} '
              f'excl C7/C9 auc={results[key]["mean_auc_excl_conflicted"]:.3f}', flush=True)

    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(ROOT / args.out, 'w'), indent=2)
    print('saved', args.out)

if __name__ == '__main__':
    main()
