"""Frozen DINOv2 / SigLIP2 probes on the Cameroon field-disjoint folds.

Downloads the S/M1 bundle, extracts frozen features once, then:
  --mode linear    : logistic-regression head, leave-one-field-out
  --mode zero_shot : SigLIP2 text prompts (healthy vs FAW), no training

Install: pip install transformers scikit-learn huggingface_hub
Run:
  python probe_foundation_features.py --mode linear --models dinov2 siglip2
  python probe_foundation_features.py --mode zero_shot --models siglip2
Saves results/foundation_{model}_{mode}.json and caches features in features/.
"""
import argparse, csv, json, zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, ImageFile
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import normalize
from huggingface_hub import hf_hub_download
from transformers import AutoImageProcessor, AutoModel, AutoProcessor

ImageFile.LOAD_TRUNCATED_IMAGES = True
ROOT = Path(__file__).resolve().parent
REPO = 'muya-codes/cameroon-maize-field'
FIELDS = ['C2', 'C4', 'C5', 'C7', 'C8', 'C9']
MODELS = {'dinov2': 'facebook/dinov2-base',
          'siglip2': 'google/siglip2-base-patch16-224'}
PROMPTS = ['a healthy maize plant', 'a maize leaf with fall armyworm damage']


def load_rows():
    ev = ROOT / 'data/cameroon_field_eval'
    if not (ev / 'cameroon_field.tsv').exists():
        zp = hf_hub_download(repo_id=REPO, filename='cameroon_field_eval.zip', repo_type='dataset')
        with zipfile.ZipFile(zp) as z:
            z.extractall(ev)
    rows = list(csv.DictReader(open(ev / 'cameroon_field.tsv'), delimiter='\t'))
    rows = [r for r in rows if r['field'] in FIELDS]
    return ev, rows


def load_image(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def extract_dinov2(ev, rows, device, batch=32):
    name = MODELS['dinov2']
    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    feats = []
    for i in range(0, len(rows), batch):
        imgs = [load_image(ev / r['image_path']) for r in rows[i:i + batch]]
        inputs = proc(images=imgs, return_tensors='pt').to(device)
        with torch.inference_mode():
            out = model(**inputs)
        feats.append(out.last_hidden_state[:, 0].float().cpu().numpy())  # CLS
        print('dinov2', min(i + batch, len(rows)), '/', len(rows), flush=True)
    return np.concatenate(feats)


def extract_siglip2(ev, rows, device, batch=32):
    name = MODELS['siglip2']
    proc = AutoProcessor.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    feats = []
    for i in range(0, len(rows), batch):
        imgs = [load_image(ev / r['image_path']) for r in rows[i:i + batch]]
        inputs = proc(images=imgs, return_tensors='pt').to(device)
        with torch.inference_mode():
            f = model.get_image_features(**inputs)
        feats.append(f.float().cpu().numpy())
        print('siglip2', min(i + batch, len(rows)), '/', len(rows), flush=True)
    return np.concatenate(feats)


def siglip_text_features(device):
    name = MODELS['siglip2']
    proc = AutoProcessor.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    inputs = proc(text=PROMPTS, padding='max_length', max_length=64, truncation=True, return_tensors='pt').to(device)
    with torch.inference_mode():
        f = model.get_text_features(**inputs)
    return f.float().cpu().numpy()


def linear_probe(X, y, fields):
    X = normalize(X, norm='l2')
    out = {}
    for held in FIELDS:
        tr = np.array([i for i, f in enumerate(fields) if f != held])
        te = np.array([i for i, f in enumerate(fields) if f == held])
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        out[held] = {'n': int(len(te)), 'auc': float(roc_auc_score(y[te], p)),
                     'accuracy': float(accuracy_score(y[te], (p > 0.5).astype(int)))}
    out['mean_auc'] = float(np.mean([v['auc'] for k, v in out.items() if k in FIELDS]))
    out['mean_accuracy'] = float(np.mean([v['accuracy'] for k, v in out.items() if k in FIELDS]))
    return out


def zero_shot(X, y, fields):
    X = normalize(X, norm='l2')
    T = normalize(siglip_text_features(torch.device('cuda' if torch.cuda.is_available() else 'cpu')), norm='l2')
    score = X @ T.T  # (n, 2)
    damaged = score[:, 1] - score[:, 0]
    out = {}
    for held in FIELDS:
        te = np.array([i for i, f in enumerate(fields) if f == held])
        out[held] = {'n': int(len(te)), 'auc': float(roc_auc_score(y[te], damaged[te]))}
    out['mean_auc'] = float(np.mean([v['auc'] for k, v in out.items() if k in FIELDS]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['dinov2', 'siglip2'], choices=list(MODELS))
    ap.add_argument('--mode', default='linear', choices=['linear', 'zero_shot'])
    ap.add_argument('--device', default='auto')
    args = ap.parse_args()
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else ('cuda' if args.device == 'cuda' else 'cpu'))
    print('device:', device, '| mode:', args.mode)

    ev, rows = load_rows()
    y = np.array([int(r['label']) for r in rows])
    fields = [r['field'] for r in rows]
    print('images:', len(rows), {f: fields.count(f) for f in FIELDS})

    cache = ROOT / 'features'
    cache.mkdir(exist_ok=True)
    results = {}
    for key in args.models:
        if args.mode == 'zero_shot' and key != 'siglip2':
            print('zero_shot only for siglip2; skip', key)
            continue
        fpath = cache / f'{key}.npz'
        if fpath.exists():
            X = np.load(fpath)['X']
            print('cache hit', fpath)
        else:
            X = extract_dinov2(ev, rows, device) if key == 'dinov2' else extract_siglip2(ev, rows, device)
            np.savez(fpath, X=X)
        res = linear_probe(X, y, fields) if args.mode == 'linear' else zero_shot(X, y, fields)
        results[key] = res
        print(key, {k: (round(v['auc'], 3) if isinstance(v, dict) else round(v, 3)) for k, v in res.items()})

    out = ROOT / f'results/foundation_{args.mode}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out, 'w'), indent=2)
    print('saved', out)


if __name__ == '__main__':
    main()
