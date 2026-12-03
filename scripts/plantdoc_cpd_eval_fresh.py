"""C-PD 4-class evaluation with the fresh Part-2 checkpoints.

Loads maize_cv_project_outputs/{model}_standard_best.pt (falls back to the public HF
checkpoint repo), evaluates the 576 PlantDoc C-PD crops from the eval bundle, and reports
crop-level and parent-level accuracy for the 4-class model and the post-hoc 3-class output.
"""
import csv, zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download
import timm

ROOT = Path(__file__).resolve().parents[1]
EVAL_REPO = "muya-codes/plantdoc-maize-eval"
CKPT_REPO = "muya-codes/var-checkpoints"
EVAL_DIR = ROOT / "data/plantdoc_maize_eval"
CKPT_LOCAL = ROOT / "maize_cv_project_outputs"
OUT = ROOT / "results/plantdoc_cpd_fresh_summary.csv"

CLASSES = ["Healthy", "Common rust", "Gray leaf spot", "Northern leaf blight"]
LABEL = {"Corn rust leaf": 1, "Corn Gray leaf spot": 2, "Corn leaf blight": 3}
MEAN = (0.485, 0.456, 0.406); STD = (0.229, 0.224, 0.225)
TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                         transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def ensure_data():
    if not (EVAL_DIR / "cpd.tsv").exists():
        zp = hf_hub_download(repo_id=EVAL_REPO, filename="plantdoc_maize_eval.zip", repo_type="dataset")
        with zipfile.ZipFile(zp) as z:
            z.extractall(EVAL_DIR)
    return list(csv.DictReader(open(EVAL_DIR / "cpd.tsv"), delimiter="\t"))


def ckpt(model):
    local = CKPT_LOCAL / f"{model}_standard_best.pt"
    if local.exists():
        return local
    return hf_hub_download(repo_id=CKPT_REPO, filename=f"{model}_standard_best.pt", repo_type="dataset")


class CPD(Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(EVAL_DIR / r["crop_path"]) as im:
            x = TF(ImageOps.exif_transpose(im).convert("RGB"))
        return x


def build(model):
    if model == "resnet18":
        return timm.create_model("resnet18.a1_in1k", pretrained=False, num_classes=4)
    return timm.create_model("deit_tiny_patch16_224.fb_in1k", pretrained=False,
                             num_classes=4, img_size=224)


def predict(model, rows):
    dl = DataLoader(CPD(rows), batch_size=32, shuffle=False, num_workers=0)
    model.eval(); ps = []
    with torch.inference_mode():
        for x in dl:
            ps.append(torch.softmax(model(x).float(), dim=1).numpy())
    return np.concatenate(ps)


def main():
    rows = [r for r in ensure_data() if r["class"] in LABEL]
    for r in rows:
        r["true"] = LABEL[r["class"]]
    print("crops:", len(rows))

    out = []
    for model_key in ["resnet18", "deit_tiny"]:
        model = build(model_key)
        missing, unexpected = model.load_state_dict(
            torch.load(ckpt(model_key), map_location="cpu", weights_only=True), strict=False)
        assert not missing and not unexpected, (model_key, missing[:3], unexpected[:3])
        probs = predict(model, rows)
        print("done", model_key)

        for split in ["test", "train"]:
            sr = [r for r in rows if r["parent_split"] == split]
            idx = [i for i, r in enumerate(rows) if r["parent_split"] == split]
            p = probs[idx]
            y4 = np.array([r["true"] for r in sr])
            p4 = p.argmax(1)
            acc4 = float((p4 == y4).mean())
            p3 = p[:, 1:].argmax(1) + 1
            acc3 = float((p3 == y4).mean())
            # parent level
            groups = defaultdict(list)
            for i, r in zip(idx, sr):
                groups[r["parent_image"]].append(i)
            py4, pp4, py3, pp3 = [], [], [], []
            for parent, g in groups.items():
                gp = probs[g].mean(0)
                y = rows[g[0]]["true"]
                py4.append(y); pp4.append(int(gp.argmax()))
                py3.append(y); pp3.append(int(gp[1:].argmax()) + 1)
            pacc4 = float((np.array(pp4) == np.array(py4)).mean())
            pacc3 = float((np.array(pp3) == np.array(py3)).mean())
            tag = "test" if split == "test" else "probe"
            out.append({"subset": f"cpd_{tag}_crop", "model": model_key, "n": len(sr),
                        "acc4": round(acc4, 4), "acc3": round(acc3, 4)})
            out.append({"subset": f"cpd_{tag}_parent", "model": model_key, "n": len(groups),
                        "acc4": round(pacc4, 4), "acc3": round(pacc3, 4)})
            print(f"  {model_key} {tag}: crop acc4={acc4:.3f} acc3={acc3:.3f} | parent acc4={pacc4:.3f} acc3={pacc3:.3f}")

    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
