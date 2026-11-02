# Liver POCUS LoRA Model

This repository contains a fine-tuned Stable Diffusion LoRA model specifically trained on Point-of-Care Ultrasound (POCUS) liver images.
It generates realistic **normal (non-hemorrhagic) liver** ultrasound images from a text prompt.

## 📊 Model Information
- **Base Model**: [`stablediffusionapi/realistic-vision-v51`](https://huggingface.co/stablediffusionapi/realistic-vision-v51) (Realistic Vision V5.1, SD 1.5 architecture)
- **Resolution**: 512 × 512
- **Dataset**: ~94k augmented normal liver ultrasound images
- **Training Steps**: 120,000 (`checkpoint-120000`)
- **LoRA**: rank 32, UNet + text encoder, lr 1e-4 (constant), batch 2 × gradient accumulation 4, fp16, seed 42
- **Model Size**: ~35 MB (`pytorch_lora_weights.safetensors`)

## 📏 Evaluation (500 generated images)

500 images were generated (seeds 0–499, CFG 4.5, DPM++ 30 steps) and scored with **PubMed-CLIP**
(`flaviagiammarino/pubmed-clip-vit-base-patch32`) against the prompt:
> *"a photo of liver, normal healthy liver, uniform echogenicity, smooth homogenous texture, clear liver margins, high quality, highly detailed medical ultrasound image"*

CLIP Score = 100 × max(cos(image, text), 0). As a reference, 500 randomly sampled real training images were scored with the same prompt.

| | N | Mean | 95% CI | Std | Min | Max |
|---|---|---|---|---|---|---|
| Real images | 500 | 27.51 | [27.43, 27.59] | 0.90 | 24.79 | 29.79 |
| **Generated (ckpt 120000)** | 500 | **26.77** | [26.62, 26.91] | 1.64 | 20.72 | 30.41 |

**Generated vs. real**
- Mean difference: **−0.74**, 95% CI [−0.91, −0.58] — Welch t-test p = 5.8×10⁻¹⁸, Mann-Whitney U p = 1.9×10⁻¹⁵, Cohen's d = −0.56
- Generated images reach ~97% of the real images' mean score, but the difference is statistically significant.
- **Yield**: 73.8% of generated images fall inside the real images' 95% range (2.5th–97.5th percentile = [25.64, 29.19]); 21.0% fall below, 5.2% above.
- Many low-scoring images are views dominated by large hepatic vessels, which mismatch the "uniform / homogenous" wording of the prompt — a low CLIP score is not always a low-quality image. Visual review is recommended alongside the score.

Raw per-image scores and figures are in [`evaluation/results/`](evaluation/results/):
- `pubmedclip_scores_generated500.csv`, `pubmedclip_scores_real500.csv` — per-image scores
- `pubmedclip_summary.txt` — summary statistics
- `grid_first16_512x512.jpg` — first 16 generated images
- `compare_lowest_highest_real.jpg` — 8 lowest / 8 highest scoring generated images vs. 8 real images
- `low_score_grid.jpg` — all 105 generated images below the real 95% range

To reproduce:
```bash
python generate_liver.py 500
python evaluation/score_pubmedclip.py generated evaluation/results/my_scores.csv
python evaluation/ci_stats.py evaluation/results/my_scores.csv evaluation/results/pubmedclip_scores_real500.csv
```

## 🚀 How to Use

### Prerequisites
```bash
pip install diffusers transformers accelerate torch safetensors scipy
```

### Inference Code
Run `python generate_liver.py [num_images]`, or:

```python
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

# 1. Load the base model
pipe = StableDiffusionPipeline.from_pretrained(
    "stablediffusionapi/realistic-vision-v51", torch_dtype=torch.float16, safety_checker=None
)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

# 2. Load the LoRA weights from this repository
pipe.load_lora_weights(".", weight_name="pytorch_lora_weights.safetensors")
pipe.to("cuda")

# 3. Generate
prompt = "a photo of liver, normal healthy liver, uniform echogenicity, smooth homogenous texture, clear liver margins, high quality, highly detailed medical ultrasound image"
negative_prompt = "blurry, low quality, text, watermark, color, cartoon, painting"
image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    width=512,
    height=512,
    num_inference_steps=30,
    guidance_scale=4.5,
    generator=torch.Generator(device="cuda").manual_seed(42),
).images[0]
image.save("generated_liver.png")
```

## 📁 Repository Structure
- `pytorch_lora_weights.safetensors`: The trained LoRA weights (checkpoint-120000).
- `generate_liver.py`: Generate images with the model.
- `evaluation/score_pubmedclip.py`: PubMed-CLIP score for a folder of images.
- `evaluation/ci_stats.py`: 95% confidence intervals, significance tests and yield vs. real images.
- `evaluation/results/`: Evaluation results for checkpoint-120000.
- `compute_clip_score.py`, `compute_medical_clip_score.py`: Earlier evaluation scripts (used for the previous SD 1.5 model's 50-image evaluation).

## 📝 Disclaimer
This model is intended for educational and research purposes only. It is not intended for clinical diagnosis, patient care, or real-world medical decision making.
