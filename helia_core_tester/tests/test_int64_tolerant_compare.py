"""Signed-64 tolerant comparisons in the shipped C runtime, at the int64 boundaries.

The distance of two int64 values can exceed INT64_MAX, so the runtime is compiled
with UBSan trapping on signed overflow: a wrap would let an out-of-tolerance result pass.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from helia_core_tester.tests.library_stub import library_header_flags

PROJECT_ROOT = Path(__file__).resolve().parents[2]
C_HOST_DIR = Path(__file__).resolve().parent / "c_host"
UBSAN = ("-fsanitize=undefined", "-fno-sanitize-recover=all")


def _ubsan_works(cc: str, tmp_path: Path) -> bool:
    probe = tmp_path / "probe"
    done = subprocess.run([cc, *UBSAN, "-xc", "-o", str(probe), "-"], input="int main(void){return 0;}",
                          text=True, capture_output=True)
    return done.returncode == 0 and subprocess.run([str(probe)]).returncode == 0


def test_int64_boundaries_compare_without_overflow(tmp_path: Path) -> None:
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("host C compiler not available")
    if not _ubsan_works(cc, tmp_path):
        pytest.skip("host compiler cannot build and run with UBSan")
    binary = tmp_path / "helia_int64_compare_host_sanity"
    subprocess.run(
        [cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", *UBSAN, "-I", str(C_HOST_DIR),
         "-I", str(PROJECT_ROOT / "src"), *library_header_flags(),
         str(PROJECT_ROOT / "src" / "test_runtime" / "helia_test_runtime.c"),
         str(C_HOST_DIR / "helia_int64_compare_host_sanity.c"), "-o", str(binary)],
        check=True, cwd=PROJECT_ROOT,
    )
    done = subprocess.run([str(binary)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "HOST_SANITY_DONE" in done.stdout
    counts = dict(re.findall(r"^CASE (\w+) failures=(\d+)$", done.stdout, re.MULTILINE))
    assert counts == {"min_vs_zero": "1", "zero_vs_min": "1", "min_vs_max": "1", "max_vs_min": "1",
                      "max_within": "0", "min_within": "0", "max_past": "1", "equal_min": "0",
                      "negative_tolerance": "1"}
    assert "Invalid tolerance -1: must be non-negative" in done.stdout
    assert "diff=18446744073709551615" in done.stdout
    assert "diff=9223372036854775808" in done.stdout
