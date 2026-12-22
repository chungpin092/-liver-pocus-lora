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

## 🩸 Hemorrhage models: FID / KID and PubMedCLIP Score vs. real hemorrhage frames

Two hemorrhage (positive FAST, Morison's pouch fluid) LoRA models were compared with real hemorrhage frames
extracted from 17 ultrasound videos (619 frames, logo inpainted and non-scan area blacked out):
- **6000 steps**: hemorrhage v1, `checkpoint-6000`
- **10000 steps (final)**: hemorrhage v3, `checkpoint-10000` (cleaned data: no logo square, no UI text, hemothorax video removed)

Each model generated 1000 images (seeds 0–999, same prompt, CFG 4.5, DPM++ 30 steps, 512 × 512).
In each of **10,000 draws**, 500 of the model's 1000 images and 500 of the 619 real frames were drawn **without replacement**,
and FID / KID were computed between them. Both models used the same 500 real frames in each draw.
Features: Inception-v3 pool3 (2048-d, pytorch-fid weights). KID = unbiased MMD² with cubic polynomial kernel, × 1000.
**Lower = closer to real.**

![FID / KID distributions](evaluation/hemorrhage_fid_kid/fid_kid_subsample1000_hist.png)

| Model | FID mean | FID 95% range | KID×1000 mean | KID×1000 95% range |
|---|---|---|---|---|
| 6000 steps (v1) | 250.16 | [246.95, 253.36] | 289.10 | [283.01, 295.30] |
| 10000 steps (v3, final) | 264.15 | [261.03, 267.35] | 298.12 | [291.66, 304.74] |

Paired difference (10000 − 6000): FID +13.99 [10.85, 17.06] (10000-step model better in 0.0% of draws);
KID×1000 +9.01 [2.09, 16.11] (10000-step model better in 0.6% of draws).

An earlier run with only 500 generated images per model (all 500 used in every draw, so only the real side varied) gave
FID 249.76 [247.32, 252.25] vs. 265.76 [263.33, 268.24] and KID×1000 288.68 [284.46, 293.14] vs. 305.13 [301.28, 309.27]
(`fid_kid_subsample_*` files).

How to read this:
- The 95% ranges show how much the score moves when a different 500 generated images and a different 500 real frames are used. They do not include the randomness of retraining the model.
- On these Inception-based scores the 6000-step v1 model is closer to the real frames than the final v3 model. v1, however, reproduces a black logo square and was trained on a hemothorax video and on frames from v3's held-out videos, so v3 remains the cleaner model.
- Absolute FID values are high because only 619 real frames exist (FID is biased upward for small samples), so compare models with each other, not with published FID values. Inception features are trained on everyday photos. On them, the base model without LoRA reaches a lower KID (262.1) than either LoRA model, even though its images do not look like ultrasound. Treat these numbers as one signal alongside medical-feature scores and visual review.

### PubMedCLIP Score: generated vs. real hemorrhage frames

Every image was scored with **PubMed-CLIP** (`flaviagiammarino/pubmed-clip-vit-base-patch32`) against the hemorrhage generation prompt:
> *"a photo of liver, right upper quadrant FAST ultrasound, positive FAST, hemoperitoneum, anechoic free fluid in Morison's pouch between liver and kidney, highly detailed medical ultrasound image"*

CLIP Score = 100 × max(cos(image, text), 0). **The target is the real frames' score: closer to real is better, not higher.**
95% CI of each mean = bootstrap, 10,000 draws. The base model without LoRA (500 images) is included as a control.

![PubMedCLIP Score, generated vs. real](evaluation/hemorrhage_fid_kid/pubmedclip_hemorrhage_bars.png)

| Image set | N | Mean | 95% CI | Minus real (95% CI) | Inside real 95% range* |
|---|---|---|---|---|---|
| Real hemorrhage frames (17 videos) | 619 | 28.81 | [28.71, 28.91] | — | — |
| 6000 steps (v1) | 1000 | 28.00 | [27.96, 28.05] | −0.81 [−0.91, −0.70] | 97.2% |
| 10000 steps (v3, final) | 1000 | 26.66 | [26.60, 26.71] | −2.15 [−2.26, −2.04] | 73.5% |
| Base RV5.1, no LoRA | 500 | 17.31 | [17.16, 17.46] | −11.50 [−11.68, −11.32] | 0.0% |

\* Real frames' 2.5th–97.5th percentile = [26.32, 30.83]. Images outside it were all below it.

- Both LoRA models move the score from the base model's 17.3 to within about 2 points of the real frames, so the LoRA teaches the model what hemorrhage ultrasound looks like.
- Unlike Inception KID, PubMedCLIP ranks the base model clearly last, so it is the more useful measure for these images.
- As with FID / KID, the 6000-step v1 model is closer to the real frames than the final v3 model (10000 − 6000 = −1.35, 95% CI [−1.42, −1.28]).
- Frames from one video are very similar, so a frame-level CI is too narrow. With the real frames resampled by video (17 videos), the gap from real is still clearly below 0: v1 [−1.35, −0.23], v3 [−2.70, −1.58].
- Generated images vary less than real frames (SD 0.71 for v1 and 0.91 for v3, vs. 1.20 for real).
- The same caveat about v1's training data applies: v1's closer score does not make it the cleaner model.

Results are in [`evaluation/hemorrhage_fid_kid/`](evaluation/hemorrhage_fid_kid/):
- `fid_kid_subsample1000_summary.txt` / `.csv` — the table above (1000 generated per model)
- `fid_kid_subsample1000_draws.csv` — FID and KID of all 10,000 draws for both models
- `fid_kid_subsample1000_hist.png` — distributions of the 10,000 draws
- `fid_kid_subsample_summary.txt` / `.csv`, `fid_kid_subsample_draws.csv`, `fid_kid_subsample_hist.png` — the earlier 500-image run
- `fid_kid_bootstrap_with_replacement_summary.txt` — earlier analysis (500 generated vs. all 619 real, resampling with replacement, frame- and video-level)
- `pubmedclip_hemorrhage_summary.txt` / `.csv` — PubMedCLIP Score table (with Welch t-test and Cohen's d)
- `pubmedclip_hemorrhage_bars.png` — bar chart above; `pubmedclip_hemorrhage_hist.png` — per-image score distributions and bootstrap distributions of the mean
- `pubmedclip_scores/` — per-image PubMedCLIP Scores of the real frames, v1, v3 and the base model
- `samples_real_v3_v1_base.png` — real frames, 10000-step v3, 6000-step v1, and the base model without LoRA
- `generate_hemorrhage_500.py`, `fid_kid_subsample_1000.py`, `fid_kid_subsample_500.py`, `compute_fid_kid_hemorrhage.py`, `pubmedclip_score_hemorrhage.py`, `pubmedclip_hemorrhage_bars.py` — the scripts (paths point to the author's local data folders)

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
- `evaluation/hemorrhage_fid_kid/`: FID / KID and PubMedCLIP Score of the hemorrhage models (6000 vs. 10000 steps) against real hemorrhage frames.
- `compute_clip_score.py`, `compute_medical_clip_score.py`: Earlier evaluation scripts (used for the previous SD 1.5 model's 50-image evaluation). Pass the image folder as an argument, e.g. `python compute_clip_score.py generated/` (optional `--prompt "..."`).

## 📝 Disclaimer
This model is intended for educational and research purposes only. It is not intended for clinical diagnosis, patient care, or real-world medical decision making.
