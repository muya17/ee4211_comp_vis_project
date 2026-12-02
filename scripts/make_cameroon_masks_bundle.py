"""Bundle the Cameroon Directory 2 foreground alphas for the 844 S/M1 field images,
so the field-disjoint script can crop to the leaf without shipping full-res images."""
import csv, hashlib, zipfile
from pathlib import Path
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/cameroon_field_masks"
if OUT.exists():
    import shutil; shutil.rmtree(OUT)
OUT.mkdir(parents=True)
D2 = ROOT / "data/cameroon_maize/originals/Data/Directory 2"

rows = [r for r in csv.DictReader(open(ROOT / "data/cameroon_field_manifest.tsv"), delimiter="\t")
        if r["decode"] == "ok" and r["condition"] in ("S", "M1")]
mask_rows = []
for r in rows:
    name = Path(r["image_path"]).stem
    src = D2 / (name + ".png")
    if not src.exists():
        print("missing D2:", src)
        continue
    key = hashlib.sha1(r["image_path"].encode()).hexdigest()[:12]
    dst = OUT / "masks" / (key + ".png")
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(src) as im:
            im.convert("RGBA").getchannel("A").save(dst)
    except Exception as e:
        print("bad D2, full-frame fallback:", src.name, type(e).__name__)
        Image.new("L", (1, 1), 255).save(dst)
    key_path = f"{r['field']}/{r['condition']}/{Path(r['image_path']).name}"
    mask_rows.append((key_path, str(dst.relative_to(OUT))))

with open(OUT / "mask.tsv", "w", newline="") as f:
    w = csv.writer(f, delimiter="\t"); w.writerow(["image_path", "mask_path"]); w.writerows(mask_rows)

zp = ROOT / "data/cameroon_field_masks.zip"
if zp.exists(): zp.unlink()
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file(): z.write(p, p.relative_to(OUT))
print("masks:", len(mask_rows), "->", zp, "MB", round(zp.stat().st_size/1e6, 1))
