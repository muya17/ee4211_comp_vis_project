"""Bundle the 844 Cameroon S/M1 images (downscaled to max 1024) for the HF field-disjoint run."""
import csv, shutil, zipfile
from pathlib import Path
from PIL import Image, ImageOps, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/cameroon_field_eval"
if OUT.exists(): shutil.rmtree(OUT)
OUT.mkdir(parents=True)

rows = [r for r in csv.DictReader(open(ROOT / "data/cameroon_field_manifest.tsv"), delimiter="\t")
        if r["decode"] == "ok" and r["condition"] in ("S", "M1")]
tsv = []
for r in rows:
    src = ROOT / r["image_path"]
    dst = OUT / r["field"] / r["condition"] / Path(src).name
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1024, 1024))
        im.save(dst, "JPEG", quality=90)
    tsv.append((r["field"], r["condition"], r["stage"],
                "0" if r["condition"] == "S" else "1", str(dst.relative_to(OUT))))

with open(OUT / "cameroon_field.tsv", "w", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["field", "condition", "stage", "label", "image_path"])
    w.writerows(tsv)

zp = ROOT / "data/cameroon_field_eval.zip"
if zp.exists(): zp.unlink()
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file(): z.write(p, p.relative_to(OUT))
print("images:", len(tsv), "->", zp)
print("size MB:", round(zp.stat().st_size / 1e6, 1))
