"""System tests (automated, GPU): text prompt -> generated ultrasound image -> PubMedCLIP score."""
import os
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import LIVER, REPO

pytestmark = [pytest.mark.gpu, pytest.mark.slow, pytest.mark.data]
PROMPT_NORMAL = ("a photo of liver, normal healthy liver, uniform echogenicity, smooth homogenous texture, "
                 "clear liver margins, high quality, highly detailed medical ultrasound image")
NEG = "blurry, low quality, text, watermark, color, cartoon, painting"


@pytest.fixture(scope="module")
def clip():
    import score_pubmedclip as sp
    processor, model = sp.load_clip()

    @torch.no_grad()
    def score(images, prompt):
        t = processor(text=[prompt], return_tensors="pt", padding=True, truncation=True, max_length=77).to("cuda")
        te = torch.nn.functional.normalize(sp.features(model.get_text_features(**t)), dim=-1)
        px = processor(images=images, return_tensors="pt").to("cuda")
        ie = torch.nn.functional.normalize(sp.features(model.get_image_features(**px)), dim=-1)
        return (100 * (ie @ te.T).squeeze(-1).clamp(min=0)).cpu().numpy()
    yield score
    del model
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def normal_pipe():
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained("stablediffusionapi/realistic-vision-v51",
                                                   torch_dtype=torch.float16, safety_checker=None)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(REPO, weight_name="pytorch_lora_weights.safetensors")
    pipe.to("cuda").set_progress_bar_config(disable=True)
    yield pipe
    del pipe
    torch.cuda.empty_cache()


def _gen(pipe, seed):
    return pipe(prompt=PROMPT_NORMAL, negative_prompt=NEG, width=512, height=512, num_inference_steps=30,
                guidance_scale=4.5, generator=torch.Generator("cuda").manual_seed(seed)).images[0]


def test_st01_normal_model_generates_512_grayscale(normal_pipe, tmp_path):
    im = _gen(normal_pipe, 0)
    im.save(tmp_path / "seed_0000.png")
    a = np.asarray(Image.open(tmp_path / "seed_0000.png").convert("RGB")).astype(int)
    assert im.size == (512, 512)
    assert np.abs(a[..., 0] - a[..., 1]).mean() < 8 and np.abs(a[..., 1] - a[..., 2]).mean() < 8  # ultrasound: grey
    assert 5 < a.mean() < 200  # not blank / not saturated


def test_st02_same_seed_is_reproducible(normal_pipe):
    a, b = np.asarray(_gen(normal_pipe, 7)).astype(int), np.asarray(_gen(normal_pipe, 7)).astype(int)
    assert np.abs(a - b).mean() < 1.0


def test_st03_different_seeds_differ(normal_pipe):
    a, b = np.asarray(_gen(normal_pipe, 1)).astype(int), np.asarray(_gen(normal_pipe, 2)).astype(int)
    assert np.abs(a - b).mean() > 5.0


def test_st04_normal_images_score_like_real(normal_pipe, clip):
    ims = [_gen(normal_pipe, s) for s in range(8)]
    s = clip(ims, PROMPT_NORMAL)
    # README: real images 95% range [25.64, 29.19]; require the batch mean inside it
    assert 25.64 <= s.mean() <= 29.19, s


def test_st05_lora_beats_base_model(normal_pipe, clip):
    lora = clip([_gen(normal_pipe, s) for s in range(4)], PROMPT_NORMAL).mean()
    normal_pipe.disable_lora()
    try:
        base = clip([_gen(normal_pipe, s) for s in range(4)], PROMPT_NORMAL).mean()
    finally:
        normal_pipe.enable_lora()
    assert lora > base + 2, (lora, base)


def test_st06_sd35_dit_hemorrhage_model(clip, tmp_path):
    sys.path.insert(0, os.path.join(LIVER, "dit_sd35"))
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        import eval_sd35
    finally:
        sys.argv = argv
    g = eval_sd35.Generator()
    g.set_lora(1000)
    g.run(str(tmp_path), range(4))
    ims = [Image.open(tmp_path / f"seed_{i:04d}.png").convert("RGB") for i in range(4)]
    assert all(im.size == (512, 512) for im in ims)
    s = clip(ims, eval_sd35.PROMPT)
    assert s.mean() > 26.17, s  # 2.5th percentile of the held-out real hemorrhage frames
    del g
    torch.cuda.empty_cache()
