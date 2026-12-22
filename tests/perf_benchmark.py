"""Performance test: inference latency, throughput and GPU memory on the RTX A4500.

python perf_benchmark.py  -> reports/performance.json
Each case: 2 warm-up runs, then N timed runs; torch.cuda.synchronize() around every timing.
"""
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from conftest import LIVER, REPO  # noqa: E402

N = 20
OUT = os.path.join(HERE, "..", "reports", "performance.json")
PROMPT = ("a photo of liver, normal healthy liver, uniform echogenicity, smooth homogenous texture, "
          "clear liver margins, high quality, highly detailed medical ultrasound image")
NEG = "blurry, low quality, text, watermark, color, cartoon, painting"


def timed(fn, n):
    for _ in range(2):
        fn()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return {"n": n, "mean_s": statistics.mean(ts), "p50_s": ts[len(ts) // 2], "p95_s": ts[int(0.95 * (n - 1))],
            "min_s": ts[0], "max_s": ts[-1]}


def sd15():
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pipe = StableDiffusionPipeline.from_pretrained("stablediffusionapi/realistic-vision-v51",
                                                   torch_dtype=torch.float16, safety_checker=None)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(REPO, weight_name="pytorch_lora_weights.safetensors")
    pipe.to("cuda").set_progress_bar_config(disable=True)
    load = time.perf_counter() - t0
    kw = dict(prompt=PROMPT, negative_prompt=NEG, width=512, height=512, num_inference_steps=30, guidance_scale=4.5)
    r = {"model": "SD1.5 Realistic Vision 5.1 + LoRA (normal liver)", "load_s": load,
         "batch1": timed(lambda: pipe(**kw, generator=torch.Generator("cuda").manual_seed(0)), N),
         "batch4": timed(lambda: pipe(**kw, num_images_per_prompt=4,
                                      generator=torch.Generator("cuda").manual_seed(0)), 5)}
    r["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    del pipe
    torch.cuda.empty_cache()
    return r


def sd35():
    sys.path.insert(0, os.path.join(LIVER, "dit_sd35"))
    argv, sys.argv = sys.argv, sys.argv[:1]
    import eval_sd35
    sys.argv = argv
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    g = eval_sd35.Generator()
    g.set_lora(1000)
    load = time.perf_counter() - t0
    p = g.pipe

    def run(b):
        emb = {k: v.repeat(b, *[1] * (v.dim() - 1)) for k, v in g.emb.items()}
        p(**emb, width=512, height=512, num_inference_steps=30, guidance_scale=4.5,
          generator=[torch.Generator("cuda").manual_seed(i) for i in range(b)])
    r = {"model": "SD3.5 Medium (MMDiT) + LoRA ckpt-1000 (hemorrhage)", "load_s": load,
         "batch1": timed(lambda: run(1), N), "batch4": timed(lambda: run(4), 5)}
    r["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    del g, p
    torch.cuda.empty_cache()
    return r


def clip_scoring():
    sys.path.insert(0, os.path.join(REPO, "evaluation"))
    import glob

    import score_pubmedclip as sp
    from PIL import Image
    processor, model = sp.load_clip()
    files = sorted(glob.glob(os.path.join(LIVER, "generated_sd35_hemorrhage_1000_512", "raw", "*.png")))[:32]
    ims = [Image.open(f).convert("RGB") for f in files]

    @torch.no_grad()
    def run():
        px = processor(images=ims, return_tensors="pt").to("cuda")
        sp.features(model.get_image_features(**px))
    r = timed(run, N)
    return {"model": "PubMedCLIP ViT-B/32 scoring, batch of 32 images", "batch32": r,
            "images_per_s": 32 / r["mean_s"]}


if __name__ == "__main__":
    info = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
            "settings": "512x512, 30 steps, CFG 4.5", "time": time.strftime("%Y-%m-%d %H:%M")}
    res = {"env": info, "results": [sd15(), sd35(), clip_scoring()]}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))
