"""Unit tests: evaluation/ci_stats.py (confidence intervals, Welch t-test, yield)."""
import csv
import os
import re
import subprocess

import numpy as np
import pytest
from scipy import stats

from conftest import PY, REPO

SCRIPT = os.path.join(REPO, "evaluation", "ci_stats.py")


def _write(path, values):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_score"])
        w.writerows([[f"{v:.6f}"] for v in values])


def _run(tmp_path, gen, real):
    g, r = tmp_path / "gen.csv", tmp_path / "real.csv"
    _write(g, gen)
    _write(r, real)
    out = subprocess.run([PY, SCRIPT, str(g), str(r)], capture_output=True, text=True, check=True).stdout
    return out


def _nums(line):
    return [float(x) for x in re.findall(r"-?\d+\.\d+(?:e[-+]?\d+)?", line)]


@pytest.fixture
def samples():
    rng = np.random.default_rng(0)
    return rng.normal(26.8, 1.6, 500), rng.normal(27.5, 0.9, 500)


def test_mean_and_ci_match_scipy(tmp_path, samples):
    gen, real = samples
    out = _run(tmp_path, gen, real).splitlines()
    m, lo, hi = _nums(out[0])[0], *_nums(out[0])[1:3]
    exp_lo, exp_hi = stats.t.interval(0.95, len(gen) - 1, loc=gen.mean(), scale=stats.sem(gen))
    assert m == pytest.approx(gen.mean(), abs=1e-3)
    assert lo == pytest.approx(exp_lo, abs=1e-3) and hi == pytest.approx(exp_hi, abs=1e-3)


def test_welch_p_value_matches_scipy(tmp_path, samples):
    gen, real = samples
    out = _run(tmp_path, gen, real)
    p = float(re.search(r"p=([\d.e+-]+)", out.splitlines()[2]).group(1))
    assert p == pytest.approx(stats.ttest_ind(gen, real, equal_var=False).pvalue, rel=1e-2)


def test_yield_inside_real_range(tmp_path, samples):
    gen, real = samples
    out = _run(tmp_path, gen, real)
    lo, hi = np.percentile(real, [2.5, 97.5])
    inside = float(re.search(r"GEN inside=([\d.]+)%", out).group(1))
    assert inside == pytest.approx(((gen >= lo) & (gen <= hi)).mean() * 100, abs=0.1)


def test_identical_samples_no_difference(tmp_path):
    x = np.linspace(25, 30, 200)
    out = _run(tmp_path, x, x)
    assert "gen-real=0.0000" in out
    assert re.search(r"Cohen d=-?0\.000", out)


def test_missing_column_fails(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("score\n1.0\n", encoding="utf-8")
    r = subprocess.run([PY, SCRIPT, str(bad), str(bad)], capture_output=True, text=True)
    assert r.returncode != 0 and "KeyError" in r.stderr
