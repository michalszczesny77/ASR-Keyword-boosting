"""Tests for scripts/utils/sanity_check_asr_submit.py.

Each check function is exercised in isolation with mock inputs; a full CLI
end-to-end run is also performed via subprocess to cover argparse + exit codes.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts/utils/sanity_check_asr_submit.py"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.utils import sanity_check_asr_submit as sc  # noqa: E402

try:
    import pyarrow as _pa  # noqa: F401

    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False

needs_pyarrow = pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow not installed locally")


# ------------------------------ fixtures ------------------------------------


@pytest.fixture
def dummy_keywords(tmp_path: Path) -> Path:
    payload = {
        "keywords": [
            {"lemma": "climate", "surface_top": "climate", "score": 0.9},
            {"lemma": "carbon", "surface_top": "carbon", "score": 0.8},
            {"lemma": "patient", "surface_top": "patients", "score": 0.7},
        ]
    }
    p = tmp_path / "keywords.json"
    p.write_text(json.dumps(payload))
    return p


@pytest.fixture
def dummy_config(tmp_path: Path) -> Path:
    cfg = """
random_K: 20
asr:
  whisper:
    model_size: large-v3
    device: cuda
    beam_size: 5
prompt:
  whisper_max_tokens: 150
  separator: " "
dataset:
  min_audio_seconds: 0.5
  max_audio_seconds: 30
paths:
  output_dir: /tmp/out
"""
    p = tmp_path / "cfg.yaml"
    p.write_text(cfg)
    return p


@pytest.fixture
def dummy_parquet_dir(tmp_path: Path) -> Path:
    """Build a 1-shard parquet dir with 5 rows containing the climate transcripts."""
    if not HAS_PYARROW:
        pytest.skip("pyarrow not installed locally")
    import pyarrow as pa
    import pyarrow.parquet as pq

    d = tmp_path / "ds"
    d.mkdir()
    rows = [
        {"id": f"s{i}", "text": txt, "audio": None, "speaker_id": "spk0"}
        for i, txt in enumerate(
            [
                "we must act on climate now",
                "carbon emissions are rising",
                "the patient was treated",
                "hello world",
                "climate and carbon together",
            ]
        )
    ]
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, d / "shard-000.parquet")
    return d


# ------------------------------ check (a) -----------------------------------


def test_check_input_files_all_pass(dummy_config, dummy_keywords, dummy_parquet_dir):
    res = sc.check_input_files(
        config_path=dummy_config,
        dataset_dir=dummy_parquet_dir,
        keywords_path=dummy_keywords,
    )
    assert all(r.passed for r in res), [r.evidence for r in res if not r.passed]


def test_check_input_files_missing_config(tmp_path, dummy_keywords, dummy_parquet_dir):
    res = sc.check_input_files(
        config_path=tmp_path / "nope.yaml",
        dataset_dir=dummy_parquet_dir,
        keywords_path=dummy_keywords,
    )
    cfg_res = next(r for r in res if r.name == "input_files.config")
    assert not cfg_res.passed
    assert "missing" in cfg_res.evidence


def test_check_input_files_bad_keywords(tmp_path, dummy_config, dummy_parquet_dir):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"keywords": []}))
    res = sc.check_input_files(
        config_path=dummy_config,
        dataset_dir=dummy_parquet_dir,
        keywords_path=bad,
    )
    kw_res = next(r for r in res if r.name == "input_files.keywords")
    assert not kw_res.passed


def test_check_input_files_dataset_no_parquet(tmp_path, dummy_config, dummy_keywords):
    empty = tmp_path / "empty_ds"
    empty.mkdir()
    res = sc.check_input_files(
        config_path=dummy_config,
        dataset_dir=empty,
        keywords_path=dummy_keywords,
    )
    ds_res = next(r for r in res if r.name == "input_files.dataset")
    assert not ds_res.passed


# ------------------------------ check (b) -----------------------------------


def test_check_output_target_missing_is_pass(tmp_path):
    res = sc.check_output_target(tmp_path / "does_not_exist.jsonl")
    assert res.passed


def test_check_output_target_post_fix_is_pass(tmp_path):
    p = tmp_path / "out.jsonl"
    rows = [
        {"sample_id": "a", "hyp": "x", "hallucination_filtered": False},
        {"sample_id": "b", "hyp": "y", "hallucination_filtered": True},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    res = sc.check_output_target(p)
    assert res.passed, res.evidence


def test_check_output_target_pre_fix_is_fail(tmp_path):
    p = tmp_path / "out.jsonl"
    rows = [
        {"sample_id": "a", "hyp": "x"},
        {"sample_id": "b", "hyp": "y", "hallucination_filtered": True},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    res = sc.check_output_target(p)
    assert not res.passed
    assert "POLLUTED" in res.evidence


# ------------------------------ check (c) -----------------------------------


def test_check_prompt_pipeline_oracle_hits(dummy_keywords, dummy_parquet_dir):
    res = sc.check_prompt_pipeline(
        dataset_dir=dummy_parquet_dir,
        keywords_path=dummy_keywords,
        prompt_config="oracle",
        n_test_samples=5,
    )
    assert res.passed, res.evidence
    # Histogram message should include zero/one/2+ counts
    assert "zero/one/2+" in res.evidence


def test_check_prompt_pipeline_non_oracle_is_skipped(dummy_keywords, dummy_parquet_dir):
    res = sc.check_prompt_pipeline(
        dataset_dir=dummy_parquet_dir,
        keywords_path=dummy_keywords,
        prompt_config="no_prompt",
        n_test_samples=5,
    )
    assert res.passed
    assert "skipped" in res.evidence


def test_check_prompt_pipeline_zero_hits_is_fail(tmp_path, dummy_parquet_dir):
    # KL has only lemmas that NEVER appear in the dummy transcripts.
    kw = tmp_path / "no_match.json"
    kw.write_text(
        json.dumps(
            {
                "keywords": [
                    {"lemma": "molybdenum", "surface_top": "molybdenum"},
                    {"lemma": "thiamine", "surface_top": "thiamine"},
                ]
            }
        )
    )
    res = sc.check_prompt_pipeline(
        dataset_dir=dummy_parquet_dir,
        keywords_path=kw,
        prompt_config="oracle",
        n_test_samples=5,
    )
    assert not res.passed
    assert "KL or lemma bug" in res.evidence


# ------------------------------ check (d) -----------------------------------


def test_check_model_loadability():
    res = sc.check_model_loadability()
    assert res.passed, res.evidence


# ------------------------------ check (e) -----------------------------------


def test_check_config_alignment_pass(dummy_config):
    res = sc.check_config_alignment(config_path=dummy_config, prompt_config="oracle")
    assert all(r.passed for r in res), [r.evidence for r in res if not r.passed]


def test_check_config_alignment_bad_whisper(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text(
        """
random_K: 20
asr:
  whisper:
    model_size: nonsense-xl
"""
    )
    res = sc.check_config_alignment(config_path=p, prompt_config="oracle")
    bad = next(r for r in res if r.name == "config_alignment.whisper")
    assert not bad.passed


def test_check_config_alignment_glclap_missing_ckpt(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text(
        """
random_K: 20
asr:
  whisper:
    model_size: large-v3
glclap:
  checkpoint_path: /tmp/does_not_exist_xyz.pt
"""
    )
    res = sc.check_config_alignment(config_path=p, prompt_config="glclap")
    ckpt = next(r for r in res if r.name == "config_alignment.glclap_ckpt")
    assert not ckpt.passed


# ------------------------------ check (f) -----------------------------------


def test_check_critical_fixes_in_real_tree():
    """Run against the actual repo - all fixes must be present."""
    res = sc.check_critical_fixes()
    assert all(r.passed for r in res), [r.evidence for r in res if not r.passed]


# ------------------------------ end-to-end CLI ------------------------------


def _run_cli(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )


def test_cli_all_pass_exit_zero(dummy_config, dummy_keywords, dummy_parquet_dir, tmp_path):
    out_path = tmp_path / "out.jsonl"
    proc = _run_cli(
        [
            "--config",
            str(dummy_config),
            "--prompt-config",
            "oracle",
            "--tedlium-dir",
            str(dummy_parquet_dir),
            "--keywords",
            str(dummy_keywords),
            "--output-target",
            str(out_path),
            "--n-test-samples",
            "5",
        ]
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "OK:" in proc.stdout
    assert " 0 failed" in proc.stdout


def test_cli_strict_fail_exit_one(dummy_config, dummy_keywords, dummy_parquet_dir, tmp_path):
    # Pollute the output target -> strict failure.
    out_path = tmp_path / "out.jsonl"
    out_path.write_text(json.dumps({"sample_id": "a", "hyp": "x"}) + "\n")
    proc = _run_cli(
        [
            "--config",
            str(dummy_config),
            "--prompt-config",
            "oracle",
            "--tedlium-dir",
            str(dummy_parquet_dir),
            "--keywords",
            str(dummy_keywords),
            "--output-target",
            str(out_path),
            "--n-test-samples",
            "5",
        ]
    )
    assert proc.returncode == 1, f"stdout:\n{proc.stdout}"
    assert "POLLUTED" in proc.stdout


def test_cli_no_strict_returns_zero_on_fail(
    dummy_config, dummy_keywords, dummy_parquet_dir, tmp_path
):
    out_path = tmp_path / "out.jsonl"
    out_path.write_text(json.dumps({"sample_id": "a", "hyp": "x"}) + "\n")
    proc = _run_cli(
        [
            "--config",
            str(dummy_config),
            "--prompt-config",
            "oracle",
            "--tedlium-dir",
            str(dummy_parquet_dir),
            "--keywords",
            str(dummy_keywords),
            "--output-target",
            str(out_path),
            "--n-test-samples",
            "5",
            "--no-strict",
        ]
    )
    assert proc.returncode == 0
