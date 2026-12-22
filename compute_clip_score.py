"""Average CLIP score (openai/clip-vit-base-patch32) of the PNG images in a folder.

Usage: python compute_clip_score.py <image_dir> [--prompt "..."]
"""
import argparse
import glob
import os
import sys

DEFAULT_PROMPT = (
    "a photo of liver, normal healthy liver, uniform echogenicity, smooth homogenous texture, "
    "clear liver margins, high quality, highly detailed medical ultrasound image"
)
MODEL_ID = "openai/clip-vit-base-patch32"


def find_images(image_dir):
    """Return the sorted PNG paths in image_dir, or exit with a clear message."""
    if not os.path.isdir(image_dir):
        sys.exit(f"Image folder not found: {os.path.abspath(image_dir)}")
    files = sorted(glob.glob(os.path.join(image_dir, "*.png")))
    if not files:
        sys.exit(f"No .png images found in {os.path.abspath(image_dir)}")
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image_dir", help="folder containing the generated .png images")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT,
                    help="text the images are scored against (default: generation prompt)")
    args = ap.parse_args()

    image_files = find_images(args.image_dir)

    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    print(f"Loading CLIP model ({MODEL_ID})...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_ID, use_safetensors=True).to(device)
    processor = CLIPProcessor.from_pretrained(MODEL_ID)

    print(f"Found {len(image_files)} images in {os.path.abspath(args.image_dir)}. Calculating CLIP score...")
    total_score = 0.0
    for img_path in image_files:
        image = Image.open(img_path).convert("RGB")
        inputs = processor(text=[args.prompt], images=image, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            # logits_per_image = cosine similarity x 100 (CLIP's logit scale)
            total_score += model(**inputs).logits_per_image.item()

    average_score = total_score / len(image_files)
    print("=========================================")
    print(f"Image folder: {os.path.abspath(args.image_dir)}")
    print(f"Total Images Evaluated: {len(image_files)}")
    print(f"Prompt: {args.prompt}")
    print(f"Average CLIP Score (Logit scale): {average_score:.4f}")
    print(f"Average Cosine Similarity: {average_score / 100.0:.4f}")
    print("=========================================")


if __name__ == "__main__":
    main()
