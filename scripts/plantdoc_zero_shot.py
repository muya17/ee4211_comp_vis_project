"""Zero-shot PlantVillage -> PlantDoc maize evaluation (4-class checkpoints).

Loads the 4-class checkpoints trained by the notebook (maize_cv_project_outputs/
{model}_standard_best.pt), downloads the PlantDoc maize eval bundle from Hugging Face,
and reports per-class metrics on the 26-image test split, the 350-image probe, and all 376.
No PlantDoc image is used for training or model selection.
"""
import csv, json, zipfile
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download
import timm

ROOT = Path(__file__).resolve().parents[1]
REPO = "muya-codes/plantdoc-maize-eval"
EVAL_DIR = ROOT / "data/plantdoc_maize_eval"
CKPT_DIR = ROOT / "maize_cv_project_outputs"
OUT_PRED = ROOT / "results/plantdoc_zero_shot_predictions.csv"
OUT_SUMMARY = ROOT / "results/plantdoc_zero_shot_summary.csv"

CLASSES = ["Healthy", "Common rust", "Gray leaf spot", "Northern leaf blight"]
LABEL = {"Corn rust leaf": 1, "Corn Gray leaf spot": 2, "Corn leaf blight": 3}
TRUE = [1, 2, 3]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
EVAL_TF = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def ensure_data():
    if not (EVAL_DIR / "raw.tsv").exists():
        zp = hf_hub_download(repo_id=REPO, filename="plantdoc_maize_eval.zip", repo_type="dataset")
        with zipfile.ZipFile(zp) as z:
            z.extractall(EVAL_DIR)
    return list(csv.DictReader(open(EVAL_DIR / "raw.tsv"), delimiter="\t"))


class PlantDoc(Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(EVAL_DIR / r["image_path"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            x = EVAL_TF(im)
        return x, LABEL[r["class"]]


def build(model_key):
    if model_key == "resnet18":
        return timm.create_model("resnet18.a1_in1k", pretrained=False, num_classes=4)
    return timm.create_model("deit_tiny_patch16_224.fb_in1k", pretrained=False,
                             num_classes=4, img_size=224)


def predict(model, rows):
    dl = DataLoader(PlantDoc(rows), batch_size=32, shuffle=False, num_workers=0)
    model.eval(); probs = []
    with torch.inference_mode():
        for x, _ in dl:
            probs.append(torch.softmax(model(x).float(), dim=1))
    p = torch.cat(probs).numpy()
    return p, p.argmax(1)


def metrics(rows, pred):
    cm = [[0] * 4 for _ in range(3)]
    for r, q in zip(rows, pred):
        cm[TRUE.index(LABEL[r["class"]])][int(q)] += 1
    n = len(rows)
    correct = sum(cm[i][TRUE[i]] for i in range(3))
    out = {"n": n, "accuracy": correct / n if n else 0.0,
           "healthy_predictions": sum(cm[i][0] for i in range(3))}
    f1s = []
    for i, t in enumerate(TRUE):
        tp = cm[i][t]
        fp = sum(cm[j][t] for j in range(3) if j != i)
        fn = sum(cm[i]) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[CLASSES[t]] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
        f1s.append(f1)
    out["macro_f1"] = sum(f1s) / 3
    return out


def main():
    rows = [r for r in ensure_data() if r["class"] in LABEL]
    for r in rows:
        r["true"] = LABEL[r["class"]]
    test = [r for r in rows if r["split"] == "test"]
    subsets = {
        "official_test_26": test,
        "train_350_external_probe": [r for r in rows if r["split"] == "train"],
        "all_376": rows,
    }
    print(f"rows={len(rows)} test={len(test)}")

    runs = []
    for model_key in ["resnet18", "deit_tiny"]:
        ckpt = CKPT_DIR / f"{model_key}_standard_best.pt"
        if not ckpt.exists():
            print("missing", ckpt); continue
        model = build(model_key)
        missing, unexpected = model.load_state_dict(
            torch.load(ckpt, map_location="cpu", weights_only=True), strict=False)
        assert not missing and not unexpected, (model_key, missing[:3], unexpected[:3])
        probs, pred = predict(model, rows)
        runs.append({"name": f"{model_key}_standard", "model": model_key,
                     "condition": "standard", "probs": probs, "pred": pred})
        print("done", model_key)

    pred_fields = ["split", "class", "image_path", "true"]
    for r in runs:
        pred_fields += [f"{r['name']}_pred", f"{r['name']}_prob"]
        pred_fields += [f"{r['name']}_{c}" for c in CLASSES]
    with open(OUT_PRED, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=pred_fields); w.writeheader()
        for i, row in enumerate(rows):
            d = {k: row[k] for k in ["split", "class", "image_path", "true"]}
            for r in runs:
                p = r["probs"][i]; q = int(r["pred"][i])
                d[f"{r['name']}_pred"] = q
                d[f"{r['name']}_prob"] = round(float(p[q]), 6)
                for j, c in enumerate(CLASSES):
                    d[f"{r['name']}_{c}"] = round(float(p[j]), 6)
            w.writerow(d)

    summary_rows = []
    for subset, subset_rows in subsets.items():
        idx = [i for i, r in enumerate(rows) if any(r is s for s in subset_rows)]
        for r in runs:
            pred = [int(r["pred"][i]) for i in idx]
            m = metrics(subset_rows, pred)
            row = {"subset": subset, "model": r["name"], "n": m["n"],
                   "accuracy": round(m["accuracy"], 6), "macro_f1": round(m["macro_f1"], 6),
                   "healthy_predictions": m["healthy_predictions"]}
            for c in CLASSES[1:]:
                row[f"{c}_precision"] = round(m[c]["precision"], 6)
                row[f"{c}_recall"] = round(m[c]["recall"], 6)
                row[f"{c}_f1"] = round(m[c]["f1"], 6)
                row[f"{c}_support"] = m[c]["support"]
            summary_rows.append(row)
    if summary_rows:
        fields = list(summary_rows[0].keys())
        with open(OUT_SUMMARY, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(summary_rows)
        for row in summary_rows:
            print(f"{row['subset']:28s} {row['model']:20s} n={row['n']:3d} "
                  f"acc={row['accuracy']:.3f} mF1={row['macro_f1']:.3f} "
                  f"predHealthy={row['healthy_predictions']}")
    print("wrote", OUT_PRED, OUT_SUMMARY)


if __name__ == "__main__":
    main()
