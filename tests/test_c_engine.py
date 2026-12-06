"""Builds the C engine with the host compiler and checks it against the Python reference."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VECTORS = ROOT / "results" / "vectors_small.bin"


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
def test_c_matches_python(tmp_path):
    exe = tmp_path / "vf_test"
    subprocess.run(
        [
            "gcc",
            "-O2",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{ROOT / 'c'}",
            str(ROOT / "c" / "vibfault.c"),
            str(ROOT / "c" / "test_host.c"),
            "-lm",
            "-o",
            str(exe),
        ],
        check=True,
    )
    out = subprocess.run([str(exe), str(VECTORS)], capture_output=True, text=True, check=True)
    r = json.loads(out.stdout)
    assert r["core_mismatches"] == 0  # integer path is bit-exact
    assert r["agreement_with_python"] == 1.0
    assert r["max_feature_diff"] < 5e-3
