# Liver POCUS LoRA Model

This repository contains a LoRA fine-tuned on Point-of-Care Ultrasound (POCUS) liver images.
It generates liver ultrasound images from text prompts, and the same weights are used by `anomaly_map.py` to localize suspected hemorrhage (see `HEMORRHAGE_DIFF_MAP.md`).

## 📊 Model Information
`pytorch_lora_weights.safetensors` is the final **V3** model. Details are taken from `training_report_dashboard.html`.

- **Base Model**: Realistic Vision V5.1 (`stablediffusionapi/realistic-vision-v51`, Stable Diffusion 1.5 architecture)
- **Fine-tuning**: DreamBooth + LoRA, rank 32, text encoder trained
- **Resolution**: 512 × 512
- **Training Steps**: 120,000 (checkpoint every 500 steps)
- **Dataset**: 94,320 training / 11,796 test images (augmented liver ultrasound)
- **Hyperparameters**: learning rate 1e-4 (constant), effective batch size 8 (2 × 4 gradient accumulation), FP16
- **Hardware**: NVIDIA RTX A4500 (20 GB), 48 h 26 min (2026-09-10 to 2026-09-12)
- **Model Size**: 33.38 MB

### Model Versions
| Version | Base model | Resolution | Steps | Text encoder |
| --- | --- | --- | --- | --- |
| V1 | Stable Diffusion 1.5 | 256 px | 94K | No |
| V2 | Realistic Vision V5.1 | 256 px | 120K | No |
| V3 (this file) | Realistic Vision V5.1 | 512 px | 120K | Yes |

## 📏 Evaluation Metrics

### CLIP Score (V1)
These scores were measured on **V1**, not on the V3 weights in this repository. Each was computed on 50 images generated with the prompt:
> *"a photo of liver, normal healthy liver, uniform echogenicity, smooth homogenous texture, clear liver margins, high quality, highly detailed medical ultrasound image"*

| Metric | Model | Image folder | Logit | Cosine similarity |
| --- | --- | --- | --- | --- |
| CLIP (`openai/clip-vit-base-patch32`) | V1, checkpoint-70500 | `generated_70k_samples` | 27.4660 | 0.2747 |
| PubMed-CLIP (`flaviagiammarino/pubmed-clip-vit-base-patch32`) | V1, epoch 8 | `generated_epoch8_samples` | 27.0446 | 0.2704 |

The two scores come from different image folders, so they are not a like-for-like comparison. CLIP score measures how well an image matches its text prompt; it does not measure realism or diversity.

### V3
The training dashboard reports a PubMed-CLIP similarity of 0.8336 for V3, against a real-vs-real baseline of 0.8938. This is a different measurement from the text–image scores above and should not be compared with them directly.

## 🚀 How to Use

### Prerequisites
Make sure you have `diffusers` and `torch` installed:
```bash
pip install diffusers transformers accelerate torch
```

### Generate images
```bash
python generate_liver.py --output_dir generated_samples --num_images 50
```
Run `python generate_liver.py --help` for all options. The LoRA must be loaded onto the base model it was trained with; `--base_model` overrides the default.

### Inference Code
```python
import torch
from diffusers import StableDiffusionPipeline

# 1. Load the base model the LoRA was trained on
model_id = "stablediffusionapi/realistic-vision-v51"
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)

# 2. Load the LoRA weights from this repository
pipe.load_lora_weights("./pytorch_lora_weights.safetensors")
pipe.to("cuda")

# 3. Define the prompt
prompt = "a photo of liver, normal healthy liver, uniform echogenicity, smooth homogenous texture, clear liver margins, high quality, highly detailed medical ultrasound image"
negative_prompt = "hemorrhage, bleeding, cysts, tumors, lesions, shadows, medical anomaly, blurry, text, artifacts, low resolution"

# 4. Generate the image
generator = torch.Generator(device="cuda").manual_seed(42)
image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=35,
    guidance_scale=7.5,
    generator=generator
).images[0]

# 5. Save the result
image.save("generated_liver.png")
```

## 📁 Repository Structure
- `pytorch_lora_weights.safetensors`: V3 LoRA weights.
- `generate_liver.py`: Batch image generation.
- `compute_clip_score.py`, `compute_medical_clip_score.py`: CLIP and PubMed-CLIP scoring.
- `anomaly_map.py`, `evaluate_anomaly.py`, `run_anomaly.bat`: Hemorrhage localization with anomaly maps and its evaluation (see `HEMORRHAGE_DIFF_MAP.md`).
- `training_report_dashboard.html`: Training report (metrics, loss curves, samples, version history).
- `launch_tensorboard.ps1`: Opens the V3 training logs in TensorBoard.

## 📝 Disclaimer
This model is intended for educational and research purposes only. It is not intended for clinical diagnosis, patient care, or real-world medical decision making.
