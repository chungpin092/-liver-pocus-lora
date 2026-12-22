"""Integration tests: datasets, saved results and model artefacts fit together."""
import ast
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
import pytest
from safetensors import safe_open

from conftest import LIVER, REPO

DATA = pytest.mark.data


def _base(name):
    return re.sub(r"_(orig|hflip|vflip|rot180)\.png$", "", name)


@DATA
def test_normal_split_has_no_leakage():
    """The 4 flipped copies of one image must stay in the same split (split before augment)."""
    seen = {}
    for split in ("train", "val", "test"):
        for f in os.listdir(os.path.join(LIVER, "dataset_split", split)):
            b = _base(f)
            assert seen.setdefault(b, split) == split, f"{b} in {seen[b]} and {split}"


@DATA
def test_normal_split_counts():
    n = {s: len(os.listdir(os.path.join(LIVER, "dataset_split", s))) for s in ("train", "val", "test")}
    assert n == {"train": 94320, "val": 11788, "test": 11796}
    assert sum(v // 4 for v in n.values()) == 29476


@DATA
def test_every_train_image_has_four_versions():
    groups = defaultdict(set)
    for f in os.listdir(os.path.join(LIVER, "dataset_split", "train")):
        groups[_base(f)].add(f.rsplit("_", 1)[1])
    assert all(v == {"orig.png", "hflip.png", "vflip.png", "rot180.png"} for v in groups.values())


def _videos(split):
    return {re.sub(r"_\d+\.png$", "", f) for f in os.listdir(os.path.join(LIVER, "dataset_hemorrhage_v3", split))}


@DATA
def test_hemorrhage_split_by_video():
    tr, te = _videos("train"), _videos("test")
    assert len(tr) == 14 and len(te) == 3 and not tr & te


@DATA
def test_hemorrhage_frame_counts():
    assert len(os.listdir(os.path.join(LIVER, "dataset_hemorrhage_v3", "train"))) == 495
    assert len(os.listdir(os.path.join(LIVER, "dataset_hemorrhage_v3", "test"))) == 124


def test_repo_lora_weights_are_valid():
    path = os.path.join(REPO, "pytorch_lora_weights.safetensors")
    with safe_open(path, "np") as f:
        keys = list(f.keys())
        downs = [k for k in keys if "lora_A" in k or "lora.down" in k]
        assert downs, "no LoRA down-projection weights"
        for k in keys:
            t = f.get_tensor(k)
            assert np.isfinite(t.astype(np.float32)).all(), k
        ranks = {f.get_slice(k).get_shape()[0] for k in downs}
    assert ranks == {32}
    assert 30e6 < os.path.getsize(path) < 40e6


@DATA
@pytest.mark.parametrize("ckpt", [1000, 9000, 14000])
def test_sd35_checkpoints_complete(ckpt):
    d = os.path.join(LIVER, "sd35_hemorrhage_lora", f"checkpoint-{ckpt}")
    for f in ("pytorch_lora_weights.safetensors", "optimizer.bin", "scheduler.bin"):
        assert os.path.exists(os.path.join(d, f)), f


def test_generated500_scores_complete():
    rows = list(csv.DictReader(open(os.path.join(REPO, "evaluation", "results",
                                                  "pubmedclip_scores_generated500.csv"), encoding="utf-8")))
    assert sorted(int(r["seed"]) for r in rows) == list(range(500))
    assert all(0 <= float(r["clip_score"]) <= 100 for r in rows)


def test_readme_summary_matches_csv():
    rows = list(csv.DictReader(open(os.path.join(REPO, "evaluation", "results",
                                                  "pubmedclip_scores_generated500.csv"), encoding="utf-8")))
    mean = np.mean([float(r["clip_score"]) for r in rows])
    readme = open(os.path.join(REPO, "README.md"), encoding="utf-8").read()
    assert f"**{mean:.2f}**" in readme


def test_generation_settings_match_readme():
    tree = ast.parse(open(os.path.join(REPO, "generate_liver.py"), encoding="utf-8").read())
    kw = {k.arg: k.value.value for n in ast.walk(tree) if isinstance(n, ast.Call)
          for k in n.keywords if isinstance(k.value, ast.Constant)}
    assert kw["guidance_scale"] == 4.5 and kw["num_inference_steps"] == 30
    assert kw["width"] == kw["height"] == 512
    readme = open(os.path.join(REPO, "README.md"), encoding="utf-8").read()
    assert "CFG 4.5" in readme and "30 steps" in readme


@DATA
def test_sd35_eval_outputs_present():
    out = os.path.join(LIVER, "eval_sd35_hemorrhage")
    assert os.path.exists(os.path.join(out, "sweep_eval.csv"))
    assert len(glob.glob(os.path.join(LIVER, "generated_sd35_hemorrhage_1000_512", "raw", "*.png"))) == 1000
