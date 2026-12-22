"""Shared paths and markers for the liver POCUS test suite."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
# In the GitHub repo the tests live in <repo>/tests; locally they can sit elsewhere (set LIVER_REPO)
REPO = os.environ.get("LIVER_REPO") or (
    os.path.dirname(_HERE) if os.path.exists(os.path.join(_HERE, "..", "generate_liver.py"))
    else r"C:\Users\AlanLab\Documents\GitHub\liver-pocus-lora")
LIVER = os.environ.get("LIVER_DATA", r"C:\Users\AlanLab\Downloads\liver")  # datasets + checkpoints (not in git)
HAS_DATA = os.path.isdir(os.path.join(LIVER, "dataset_split"))
PY = sys.executable
sys.path.insert(0, os.path.join(REPO, "evaluation"))


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs the CUDA GPU (RTX A4500)")
    config.addinivalue_line("markers", "slow: takes more than a few seconds")
    config.addinivalue_line("markers", "data: needs the local datasets and checkpoints (not in git)")


def pytest_collection_modifyitems(config, items):
    skip = pytest.mark.skip(reason="local datasets/checkpoints not available (CI runner)")
    for it in items:
        if "data" in it.keywords and not HAS_DATA:
            it.add_marker(skip)


@pytest.fixture(scope="session")
def repo():
    return REPO


@pytest.fixture(scope="session")
def liver():
    return LIVER
