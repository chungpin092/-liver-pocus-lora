"""PubMedCLIP Score for a folder of images.

CLIP Score (Hessel et al. 2021) = 100 * max(cos(image_emb, text_emb), 0), embeddings L2-normalised.
Usage: python score_pubmedclip.py <image_dir> <out.csv> [--sample 500]
"""
import argparse
import csv
import glob
import os
import random

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from transformers import CLIPConfig, CLIPModel, CLIPProcessor

CLIP_MODEL = "flaviagiammarino/pubmed-clip-vit-base-patch32"
PROMPT = ("a photo of liver, normal healthy liver, uniform echogenicity, smooth homogenous texture, "
          "clear liver margins, high quality, highly detailed medical ultrasound image")


def load_clip():
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    model = CLIPModel(CLIPConfig.from_pretrained(CLIP_MODEL))
    # main branch only ships pytorch_model.bin, which transformers refuses to load with torch<2.6;
    # the Hub's auto-converted safetensors lives on refs/pr/2
    st = hf_hub_download(CLIP_MODEL, "model.safetensors", revision="refs/pr/2")
    missing, _ = model.load_state_dict(load_file(st), strict=False)
    assert not [k for k in missing if "position_ids" not in k], missing
    return processor, model.to("cuda").eval()


def features(out):
    # transformers>=5 returns a ModelOutput; older versions return the tensor directly
    return out if isinstance(out, torch.Tensor) else out.pooler_output


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image_dir")
    ap.add_argument("out_csv")
    ap.add_argument("--sample", type=int, default=0, help="randomly sample N images (seed 42); 0 = all")
    args = ap.parse_args()

    files = sorted(f for e in ("png", "jpg", "jpeg") for f in glob.glob(os.path.join(args.image_dir, f"*.{e}")))
    if args.sample:
        files = random.Random(42).sample(files, min(args.sample, len(files)))

    processor, model = load_clip()
    t = processor(text=[PROMPT], return_tensors="pt", padding=True, truncation=True, max_length=77).to("cuda")
    text_emb = torch.nn.functional.normalize(features(model.get_text_features(**t)), dim=-1)

    rows = []
    for i in range(0, len(files), 32):
        batch = files[i:i + 32]
        px = processor(images=[Image.open(f).convert("RGB") for f in batch], return_tensors="pt").to("cuda")
        img_emb = torch.nn.functional.normalize(features(model.get_image_features(**px)), dim=-1)
        for f, c in zip(batch, (img_emb @ text_emb.T).squeeze(-1).tolist()):
            rows.append((os.path.basename(f), c, 100 * max(c, 0.0)))

    with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "cosine", "clip_score"])
        w.writerows((f, f"{c:.6f}", f"{s:.4f}") for f, c, s in rows)
    s = torch.tensor([r[2] for r in rows])
    print(f"N={len(s)} mean={s.mean():.4f} std={s.std():.4f} min={s.min():.4f} max={s.max():.4f}")


if __name__ == "__main__":
    main()
