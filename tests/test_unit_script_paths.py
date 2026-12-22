"""Regression tests for BUG-12: scoring scripts must not hardcode a local image folder."""
import glob
import os
import re
import subprocess

import pytest

from conftest import PY, REPO

SCRIPTS = ["compute_clip_score.py", "compute_medical_clip_score.py"]
DRIVE_PATH = re.compile(r"""["'][A-Za-z]:[\\/]""")  # a string literal starting with a drive letter, e.g. "C:\..."


def test_no_hardcoded_drive_paths_in_repo_scripts():
    """UT14: no Python file outside tests/ contains a Windows drive-letter path."""
    offenders = []
    for path in glob.glob(os.path.join(REPO, "**", "*.py"), recursive=True):
        if os.sep + "tests" + os.sep in path:
            continue
        with open(path, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if DRIVE_PATH.search(line):
                    offenders.append(f"{os.path.relpath(path, REPO)}:{n}")
    assert offenders == []


@pytest.mark.parametrize("script", SCRIPTS)
def test_missing_image_folder_is_reported(script, tmp_path):
    """UT15: a folder that does not exist fails with a clear message, before any model is loaded."""
    missing = tmp_path / "no_such_folder"
    r = subprocess.run([PY, os.path.join(REPO, script), str(missing)], capture_output=True, text=True, cwd=REPO)
    assert r.returncode != 0
    assert "Image folder not found" in r.stderr


@pytest.mark.parametrize("script", SCRIPTS)
def test_empty_image_folder_is_reported(script, tmp_path):
    """UT16: a folder with no .png images fails with a clear message, before any model is loaded."""
    (tmp_path / "notes.txt").write_text("not an image")
    r = subprocess.run([PY, os.path.join(REPO, script), str(tmp_path)], capture_output=True, text=True, cwd=REPO)
    assert r.returncode != 0
    assert "No .png images found" in r.stderr


@pytest.mark.parametrize("script", SCRIPTS)
def test_image_folder_argument_is_required(script):
    """UT17: running without a folder prints usage instead of silently scoring a default folder."""
    r = subprocess.run([PY, os.path.join(REPO, script)], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 2
    assert "image_dir" in r.stderr
