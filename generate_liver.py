"""
用肝臟 POCUS LoRA 批次生成正常肝臟超音波影像。

預設使用本 repo 的 V3 權重（Realistic Vision V5.1 + LoRA，512x512）：
  python generate_liver.py --output_dir generated_samples

重現 README 中 V1 的 CLIP 評分樣本（SD 1.5 + checkpoint-70500）：
  python generate_liver.py --base_model stable-diffusion-v1-5/stable-diffusion-v1-5 \
      --lora <liver_lora_output/checkpoint-70500 的路徑> --output_dir generated_70k_samples
"""
import argparse
import os

import torch
from diffusers import StableDiffusionPipeline
from tqdm import tqdm

# LoRA 必須載入到訓練時用的基礎模型上；V3 是 Realistic Vision V5.1
BASE_MODEL = "stablediffusionapi/realistic-vision-v51"
PROMPT = "a photo of liver, normal healthy liver, uniform echogenicity, smooth homogenous texture, clear liver margins, high quality, highly detailed medical ultrasound image"
NEGATIVE_PROMPT = "hemorrhage, bleeding, cysts, tumors, lesions, shadows, medical anomaly, blurry, text, artifacts, low resolution"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default=BASE_MODEL, help="LoRA 訓練時用的基礎模型（HuggingFace ID 或本機路徑）")
    p.add_argument("--lora", default="./pytorch_lora_weights.safetensors", help="LoRA 權重檔或 checkpoint 資料夾")
    p.add_argument("--output_dir", default="./generated_samples")
    p.add_argument("--num_images", type=int, default=50)
    p.add_argument("--steps", type=int, default=35)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading base model ({args.base_model})...")
    pipe = StableDiffusionPipeline.from_pretrained(args.base_model, torch_dtype=torch.float16)

    print(f"Loading LoRA weights ({args.lora})...")
    pipe.load_lora_weights(args.lora)
    pipe.to("cuda")

    print(f"Generating {args.num_images} images... (Prompt: {PROMPT})")

    for i in tqdm(range(args.num_images)):
        # Use a different seed for each image
        generator = torch.Generator(device="cuda").manual_seed(i)
        image = pipe(
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        ).images[0]

        image.save(os.path.join(args.output_dir, f"generated_liver_{i:02d}.png"))

    print(f"Success! {args.num_images} images saved to {args.output_dir}")


if __name__ == "__main__":
    main()
