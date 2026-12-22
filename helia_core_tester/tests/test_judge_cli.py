from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from helia_core_tester.agent_loop import config
from helia_core_tester.hardware.boards import repo_root
from helia_core_tester.judge import spec as judge_spec
from helia_core_tester.judge.spec import SPEC_KEYS, ConfigError, JudgeSpec, load_spec, parse_spec

EXAMPLES = sorted((repo_root() / "assets" / "campaigns").glob("*.example.yaml"))
SPEC = {"name": "dw-s8", "board": "apollo330mP_evb", "target": {"op": "DepthwiseConv", "dtype": "S8"},
        "kernels": {"repo": "nn", "ref": "a" * 40}}


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_spec_matches_campaign(path: Path, tmp_path: Path, monkeypatch) -> None:
    # Some examples need an ATfE clang.
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "clang").touch(mode=0o755)
    monkeypatch.setenv("ATFE_ROOT", str(tmp_path))
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec = parse_spec({k: v for k, v in data.items() if k in SPEC_KEYS}, path.parent)
    campaign = config.load_campaign(path)
    assert campaign.spec() == spec and campaign.runs == spec.runs and campaign.leg_names == spec.leg_names
    # A saved spec compares equal.
    assert JudgeSpec.from_json(json.loads(json.dumps(spec.to_json()))) == spec


@pytest.mark.parametrize("key", ["evals", "cost_usd", "model", "start_patch", "start_notes", "secrets_dir",
                                 "submit_deadline_s", "max_infra_errors", "size_evals"])
def test_spec_rejects_driver_keys(key: str) -> None:
    with pytest.raises(ConfigError, match=f"^spec: unknown key '{key}'$"):
        parse_spec({**SPEC, key: 1}, Path("/cfg"))


def test_labels_name_the_file() -> None:
    bad = {**SPEC, "repeats": "x"}
    with pytest.raises(ConfigError, match="^spec.repeats: wrong type$"):
        parse_spec(bad, Path("/cfg"))
    with pytest.raises(ConfigError, match="^campaign.repeats: wrong type$"):
        config.parse_campaign({**bad, "secrets_dir": "/s"}, Path("/cfg"))


def test_saved_campaign_stays_put() -> None:
    campaign = config.parse_campaign({**SPEC, "secrets_dir": "/s"}, Path("/cfg"))
    # Key order reaches campaign.json.
    assert json.dumps(campaign.to_json()) == json.dumps({
        "name": "dw-s8", "board": "apollo330mP_evb", "op": "DepthwiseConv", "dtype": "S8", "kernels_repo": "/cfg/nn",
        "base_ref": "a" * 40, "secrets_dir": "/s", "legs": ["tcm", "mram"], "case_ids": [],
        "bench_id": "apollo330mP_evb", "evals": 12, "cost_usd": 25.0, "model": "claude-opus-5-5", "hidden_shapes": 12,
        "repeats": 3, "start_patch": None, "start_notes": "", "min_score": None, "lock_timeout_s": 600,
        "eval_timeout_s": 300, "submit_deadline_s": 540, "retries": 1, "max_infra_errors": 5})


@pytest.mark.parametrize("load", [load_spec, config.load_campaign])
@pytest.mark.parametrize("raw", [b"name: [oops", b"\xff\xfe\xfd", b"name: 2024-99-99", None])
def test_unreadable_file_names_itself(tmp_path: Path, load, raw: bytes | None) -> None:
    path = tmp_path / "file.yaml"
    if raw is not None:
        path.write_bytes(raw)
    with pytest.raises(ConfigError, match="file.yaml: "):
        load(path)


def test_spec_skips_agent_loop() -> None:
    code = f"import sys, {judge_spec.__name__}; print([m for m in sys.modules if 'agent_loop' in m])"
    done = subprocess.run([sys.executable, "-c", code], cwd=repo_root(), capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
