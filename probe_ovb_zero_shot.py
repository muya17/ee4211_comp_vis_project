"""Zero-shot Open Vision Banana probe on maize images.

Requires a CUDA GPU. Install:
  pip install "diffusers>=0.37.0" transformers accelerate safetensors pillow
Run:
  python probe_ovb_zero_shot.py --image-dir probe_images --out-dir probe_outputs --task refseg

Loads the 9B weight-averaged OVB transformer into the FLUX.2 Klein base and paints a
segmentation mask for each image in probe_images/. Saves the mask and a side-by-side.
"""
import argparse
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
from diffusers.utils import load_image
from PIL import Image

REPO = "FunAILab/Open-Vision-Banana"
BASE = "black-forest-labs/FLUX.2-klein-base-9B"
DEFAULT_SUBFOLDER = (
    "final_models/9B/nonzeroshot/"
    "checkpoint-avg82500-85000-87500-92500-97500_uniform/transformer"
)

REFSEG_PROMPT = (
    '[TASK: REFERRING_SEGMENTATION] Segment the region that best matches this description: '
    '"the maize leaf (or leaves) in the image". Paint the matching region green [10, 255, 2] '
    'and leave everything else black [0, 0, 0]. Output only the segmentation mask image.'
)
SEMSEG_PROMPT = (
    '[TASK: SEMANTIC_SEGMENTATION] Generate a semantic segmentation visualization of the input '
    'image, using this color mapping: {"maize leaf": [10, 255, 2], "background": [0, 0, 0]}. '
    'Color each pixel of a listed class with its color and leave everything else black. '
    'Output only the segmentation visualization image.'
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-dir", default="probe_images")
    ap.add_argument("--out-dir", default="probe_outputs")
    ap.add_argument("--task", default="refseg", choices=["refseg", "semseg"])
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--checkpoint-subfolder", default=DEFAULT_SUBFOLDER)
    args = ap.parse_args()

    device = "cuda"
    dtype = torch.bfloat16
    transformer = Flux2Transformer2DModel.from_pretrained(
        REPO, subfolder=args.checkpoint_subfolder, torch_dtype=dtype
    )
    pipe = Flux2KleinPipeline.from_pretrained(
        BASE, transformer=transformer, torch_dtype=dtype
    )
    pipe.enable_model_cpu_offload()

    prompt = REFSEG_PROMPT if args.task == "refseg" else SEMSEG_PROMPT
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    images = sorted(Path(args.image_dir).glob("*.jpg")) + sorted(Path(args.image_dir).glob("*.png"))
    for img in images:
        image = load_image(str(img))
        result = pipe(
            prompt=prompt, image=image, guidance_scale=3.5,
            num_inference_steps=args.steps,
            generator=torch.Generator(device=device).manual_seed(0),
        ).images[0]
        mask = result.resize(image.size, Image.NEAREST)
        mask.save(out / f"{img.stem}_{args.task}_mask.png")
        w, h = image.size
        canvas = Image.new("RGB", (w * 2, h))
        canvas.paste(image, (0, 0))
        canvas.paste(mask.convert("RGB"), (w, 0))
        canvas.save(out / f"{img.stem}_{args.task}_sidebyside.png")
        print("done", img.name, flush=True)
    print("saved to", out)


if __name__ == "__main__":
    main()
