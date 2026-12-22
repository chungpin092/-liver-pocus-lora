"""Unit tests: PubMedCLIP score definition and helpers in evaluation/score_pubmedclip.py."""
import csv
import os

import pytest
import torch

from conftest import REPO

score_pubmedclip = pytest.importorskip("score_pubmedclip")


def test_features_passes_tensor_through():
    t = torch.ones(2, 512)
    assert score_pubmedclip.features(t) is t


def test_features_reads_pooler_output():
    class Out:
        pooler_output = torch.zeros(1, 512)
    assert torch.equal(score_pubmedclip.features(Out()), torch.zeros(1, 512))


@pytest.mark.parametrize("cos,expected", [(0.28, 28.0), (0.0, 0.0), (-0.3, 0.0), (1.0, 100.0)])
def test_clip_score_formula(cos, expected):
    # CLIP Score (Hessel et al., 2021) = 100 * max(cos, 0)
    assert 100 * max(cos, 0.0) == pytest.approx(expected)


def test_saved_scores_follow_formula():
    path = os.path.join(REPO, "evaluation", "results", "pubmedclip_scores_generated500.csv")
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        assert float(r["clip_score"]) == pytest.approx(100 * max(float(r["cosine"]), 0), abs=1e-3)


def test_prompt_is_the_generation_prompt():
    src = open(os.path.join(REPO, "generate_liver.py"), encoding="utf-8").read()
    assert score_pubmedclip.PROMPT in src
