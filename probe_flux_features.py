"""Frozen FLUX.2 Klein / OVB feature probe on the Cameroon field-disjoint folds.

Representation options:
  --features transformer : forward hook on a FLUX transformer block during a 1-step
                           image-to-image pass (the generator's own features)
  --features vae         : mean-pooled VAE encoder latent (cheap fallback)

Backbones: --backbone flux (FLUX.2 Klein base 9B) or --backbone ovb (perception-tuned).

Run:
  python probe_flux_features.py --backbone flux --features transformer --out results/flux_transformer.json
  python probe_flux_features.py --backbone flux --features vae         --out results/flux_vae.json
  python probe_flux_features.py --backbone ovb  --features transformer --out results/ovb_transformer.json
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
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel

ImageFile.LOAD_TRUNCATED_IMAGES = True
ROOT = Path(__file__).resolve().parent
REPO = "muya-codes/cameroon-maize-field"
BASE = "black-forest-labs/FLUX.2-klein-base-9B"
OVB = "FunAILab/Open-Vision-Banana"
OVB_SUB = ("final_models/9B/nonzeroshot/"
           "checkpoint-avg82500-85000-87500-92500-97500_uniform/transformer")
FIELDS = ["C2", "C4", "C5", "C7", "C8", "C9"]


def load_data():
    ev = ROOT / "data/cameroon_field_eval"
    if not (ev / "cameroon_field.tsv").exists():
        zp = hf_hub_download(repo_id=REPO, filename="cameroon_field_eval.zip", repo_type="dataset")
        with zipfile.ZipFile(zp) as z:
            z.extractall(ev)
    rows = list(csv.DictReader(open(ev / "cameroon_field.tsv"), delimiter="\t"))
    return ev, [r for r in rows if r["field"] in FIELDS]


def load_pipe(backbone):
    if backbone == "ovb":
        tr = Flux2Transformer2DModel.from_pretrained(OVB, subfolder=OVB_SUB, torch_dtype=torch.bfloat16)
        pipe = Flux2KleinPipeline.from_pretrained(BASE, transformer=tr, torch_dtype=torch.bfloat16)
    else:
        pipe = Flux2KleinPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    return pipe


def extract_transformer(pipe, ev, rows, layer, size=512):
    feats = []
    for i, r in enumerate(rows, 1):
        with Image.open(ev / r["image_path"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        cap = {}
        def hook(m, inp, out):
            cap["h"] = out[0] if isinstance(out, tuple) else out
        handle = pipe.transformer.transformer_blocks[layer].register_forward_hook(hook)
        try:
            with torch.no_grad():
                pipe(prompt="", image=im, height=size, width=size, num_inference_steps=1,
                     guidance_scale=0.0, output_type="latent")
        finally:
            handle.remove()
        x = cap["h"]
        feats.append(x.float().mean(1).cpu().numpy())
        if i % 20 == 0 or i == len(rows):
            print("transformer", i, "/", len(rows), flush=True)
    return np.concatenate(feats)


def extract_vae(pipe, ev, rows, size=512):
    feats = []
    for i, r in enumerate(rows, 1):
        with Image.open(ev / r["image_path"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        px = pipe.image_processor.preprocess(im, height=size, width=size)
        px = px.to("cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            lat = pipe.vae.encode(px).latent_dist.mode()
        feats.append(lat.float().mean(dim=(2, 3)).cpu().numpy())
        if i % 50 == 0 or i == len(rows):
            print("vae", i, "/", len(rows), flush=True)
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
    allf = list(out.values())
    conf = [v for k, v in out.items() if k not in ("C7", "C9")]
    out["mean_auc"] = float(np.mean([v["auc"] for v in allf]))
    out["mean_accuracy"] = float(np.mean([v["accuracy"] for v in allf]))
    out["mean_auc_excl_conflicted"] = float(np.mean([v["auc"] for v in conf]))
    out["mean_accuracy_excl_conflicted"] = float(np.mean([v["accuracy"] for v in conf]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="flux", choices=["flux", "ovb"])
    ap.add_argument("--features", default="transformer", choices=["transformer", "vae"])
    ap.add_argument("--layer", type=int, default=-2)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", default="results/flux_features.json")
    args = ap.parse_args()
    ev, rows = load_data()
    y = np.array([int(r["label"]) for r in rows])
    fields = [r["field"] for r in rows]
    print("images:", len(rows), "| backbone:", args.backbone, "| features:", args.features)

    pipe = load_pipe(args.backbone)
    X = (extract_transformer(pipe, ev, rows, args.layer, args.size) if args.features == "transformer"
         else extract_vae(pipe, ev, rows, args.size))
    res = probe(X, y, fields)
    res.update({"backbone": args.backbone, "features": args.features, "layer": args.layer})
    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(ROOT / args.out, "w"), indent=2)
    print({k: round(v, 3) for k, v in res.items() if isinstance(v, float)})
    print("saved", args.out)


if __name__ == "__main__":
    main()
