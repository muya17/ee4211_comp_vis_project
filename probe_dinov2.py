"""DINOv2 frozen-feature probes on the Cameroon field-disjoint folds.

Variants: base, large, registers (facebook/dinov2-*).
Crop: none (whole image) or masked (D2 leaf box, background zeroed).

Run:
  python probe_dinov2.py --variant large     --out results/dinov2_large.json
  python probe_dinov2.py --variant registers --out results/dinov2_registers.json
  python probe_dinov2.py --variant base --crop masked --out results/dinov2_masked.json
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
from transformers import AutoImageProcessor, AutoModel

ImageFile.LOAD_TRUNCATED_IMAGES = True
ROOT = Path(__file__).resolve().parent
REPO = "muya-codes/cameroon-maize-field"
FIELDS = ["C2", "C4", "C5", "C7", "C8", "C9"]
VARIANTS = {
    "base": "facebook/dinov2-base",
    "large": "facebook/dinov2-large",
    "registers": "facebook/dinov2-with-registers-large",
}


def load_data():
    ev = ROOT / "data/cameroon_field_eval"
    if not (ev / "cameroon_field.tsv").exists():
        zp = hf_hub_download(repo_id=REPO, filename="cameroon_field_eval.zip", repo_type="dataset")
        with zipfile.ZipFile(zp) as z:
            z.extractall(ev)
    rows = list(csv.DictReader(open(ev / "cameroon_field.tsv"), delimiter="\t"))
    rows = [r for r in rows if r["field"] in FIELDS]
    return ev, rows


def load_masks():
    md = ROOT / "data/cameroon_field_masks"
    if not (md / "mask.tsv").exists():
        zp = hf_hub_download(repo_id=REPO, filename="cameroon_field_masks.zip", repo_type="dataset")
        with zipfile.ZipFile(zp) as z:
            z.extractall(md)
    return {r["image_path"]: str(md / r["mask_path"])
            for r in csv.DictReader(open(md / "mask.tsv"), delimiter="\t")}


def load_image(ev, r, masks, crop):
    with Image.open(ev / r["image_path"]) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    if crop == "masked" and r["image_path"] in masks:
        with Image.open(masks[r["image_path"]]) as m:
            m = m.convert("L").resize(im.size, Image.NEAREST)
        a = np.asarray(m)
        ys, xs = np.where(a > 127)
        if len(xs):
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            m2 = np.asarray(m.crop((x0, y0, x1, y1)))
            arr = np.asarray(im.crop((x0, y0, x1, y1))).copy()
            arr[m2 <= 127] = 0
            im = Image.fromarray(arr)
    return im


def extract(ev, rows, masks, crop, variant, device, batch=16):
    name = VARIANTS[variant]
    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    feats = []
    for i in range(0, len(rows), batch):
        imgs = [load_image(ev, r, masks, crop) for r in rows[i:i + batch]]
        inputs = proc(images=imgs, return_tensors="pt").to(device)
        with torch.inference_mode():
            out = model(**inputs)
        feats.append(out.last_hidden_state[:, 0].float().cpu().numpy())
        print(variant, crop, min(i + batch, len(rows)), "/", len(rows), flush=True)
    return np.concatenate(feats)


def probe(X, y, fields):
    X = normalize(X, norm="l2")
    out = {}
    for held in FIELDS:
        tr = np.array([i for i, f in enumerate(fields) if f != held])
        te = np.array([i for i, f in enumerate(fields) if f == held])
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        out[held] = {"n": int(len(te)), "auc": float(roc_auc_score(y[te], p)),
                     "accuracy": float(accuracy_score(y[te], (p > 0.5).astype(int)))}
    allf = [v for k, v in out.items()]
    conf = [v for k, v in out.items() if k not in ("C7", "C9")]
    out["mean_auc"] = float(np.mean([v["auc"] for v in allf]))
    out["mean_accuracy"] = float(np.mean([v["accuracy"] for v in allf]))
    out["mean_auc_excl_conflicted"] = float(np.mean([v["auc"] for v in conf]))
    out["mean_accuracy_excl_conflicted"] = float(np.mean([v["accuracy"] for v in conf]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="base", choices=list(VARIANTS))
    ap.add_argument("--crop", default="none", choices=["none", "masked"])
    ap.add_argument("--out", default="results/dinov2_probe.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "| variant:", args.variant, "| crop:", args.crop)

    ev, rows = load_data()
    y = np.array([int(r["label"]) for r in rows])
    fields = [r["field"] for r in rows]
    masks = load_masks() if args.crop == "masked" else {}
    print("images:", len(rows))

    cache = ROOT / "features"
    cache.mkdir(exist_ok=True)
    fpath = cache / f"dinov2_{args.variant}_{args.crop}.npz"
    if fpath.exists():
        X = np.load(fpath)["X"]
    else:
        X = extract(ev, rows, masks, args.crop, args.variant, device)
        np.savez(fpath, X=X)
    res = probe(X, y, fields)
    res["variant"] = args.variant
    res["crop"] = args.crop
    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(ROOT / args.out, "w"), indent=2)
    print({k: round(v, 3) for k, v in res.items() if isinstance(v, float)})
    print("saved", args.out)


if __name__ == "__main__":
    main()
