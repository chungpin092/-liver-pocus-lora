import os
import sys

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
from tqdm import tqdm

# Normal liver LoRA: Realistic Vision V5.1 base, 512x512, checkpoint-120000
model_id = "stablediffusionapi/realistic-vision-v51"
lora_dir = os.path.dirname(os.path.abspath(__file__))  # pytorch_lora_weights.safetensors in this repo
output_dir = os.path.join(lora_dir, "generated")
num_images = int(sys.argv[1]) if len(sys.argv) > 1 else 50

os.makedirs(output_dir, exist_ok=True)

print("Loading base model...")
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16, safety_checker=None)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

print("Loading LoRA weights (checkpoint-120000)...")
pipe.load_lora_weights(lora_dir, weight_name="pytorch_lora_weights.safetensors")
pipe.to("cuda")

prompt = "a photo of liver, normal healthy liver, uniform echogenicity, smooth homogenous texture, clear liver margins, high quality, highly detailed medical ultrasound image"
negative_prompt = "blurry, low quality, text, watermark, color, cartoon, painting"

print(f"Generating {num_images} images... (Prompt: {prompt})")

for i in tqdm(range(num_images)):
    # Seed = image index, so results are reproducible
    generator = torch.Generator(device="cuda").manual_seed(i)
    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=512,
        height=512,
        num_inference_steps=30,
        guidance_scale=4.5,
        generator=generator
    ).images[0]

    image.save(os.path.join(output_dir, f"seed_{i:04d}_512x512.png"))

print(f"Success! {num_images} images saved to {output_dir}")
