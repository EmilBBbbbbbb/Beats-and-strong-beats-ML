"""Tests for scripts/kaggle_push.py (metadata, notebook patching, username & status parsing)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import kaggle_push  # noqa: E402


def test_resolve_kaggle_username_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))

    assert kaggle_push.resolve_kaggle_username("explicit_user") == "explicit_user"

    monkeypatch.setenv("KAGGLE_USERNAME", "env_user")
    assert kaggle_push.resolve_kaggle_username(None) == "env_user"

    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    (tmp_path / "kaggle.json").write_text(
        json.dumps({"username": "json_user", "key": "secret"}),
        encoding="utf-8",
    )
    assert kaggle_push.resolve_kaggle_username(None) == "json_user"

    (tmp_path / "kaggle.json").unlink()
    monkeypatch.setattr(kaggle_push, "_resolve_username_from_kaggle_cli", lambda: "emili123")
    assert kaggle_push.resolve_kaggle_username(None) == "emili123"

    monkeypatch.setattr(kaggle_push, "_resolve_username_from_kaggle_cli", lambda: None)
    with pytest.raises(ValueError):
        kaggle_push.resolve_kaggle_username(None)


def test_build_kernel_metadata_and_status_parser() -> None:
    meta = kaggle_push.build_kernel_metadata(
        username="emil",
        slug="qildo-beat-tracking-train",
        is_private=True,
        enable_gpu=True,
        enable_internet=True,
    )
    assert meta["id"] == "emil/qildo-beat-tracking-train"
    assert meta["title"] == "qildo-beat-tracking-train"
    assert meta["code_file"] == "run_kaggle.ipynb"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True

    assert kaggle_push.parse_status_state('emil/qildo has status "running"') == "running"
    assert kaggle_push.parse_status_state('emil/qildo has status "KernelWorkerStatus.COMPLETE"') == "complete"
    assert kaggle_push.parse_status_state('emil/qildo has status "error"') == "error"
    assert kaggle_push.parse_status_state('emil/qildo has status "queued"') == "queued"


def test_patch_notebook_config_preserves_original() -> None:
    nb_path = _REPO_ROOT / "run_kaggle.ipynb"
    original_text = nb_path.read_text(encoding="utf-8")
    nb_data = json.loads(original_text)

    patched = kaggle_push.patch_notebook_config(
        nb_data,
        branch="dev",
        datasets=["guitarset", "groove"],
        subset=True,
        epochs=5,
        batch_size=8,
    )
    joined = "\n".join("".join(c.get("source", [])) for c in patched["cells"])
    assert 'BRANCH = "dev"' in joined
    assert 'DATASETS = ["guitarset", "groove"]' in joined
    assert "SUBSET = True" in joined
    assert "EPOCHS = 5" in joined
    assert "BATCH_SIZE = 8" in joined
    assert nb_path.read_text(encoding="utf-8") == original_text


def test_kaggle_push_dry_run_stages_files(tmp_path: Path) -> None:
    stage_dir = tmp_path / "stage"
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "kaggle_push.py"),
            "push",
            "--username",
            "demo_user",
            "--subset",
            "--epochs",
            "5",
            "--stage-dir",
            str(stage_dir),
            "--dry-run",
            "--skip-git-check",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    report = json.loads(proc.stdout)
    assert report["dry_run"] is True
    assert report["metadata"]["id"] == "demo_user/qildo-beat-tracking-train"
    assert (stage_dir / "kernel-metadata.json").exists()
    staged_nb = json.loads((stage_dir / "run_kaggle.ipynb").read_text(encoding="utf-8"))
    staged_src = "\n".join("".join(c.get("source", [])) for c in staged_nb["cells"])
    assert "SUBSET = True" in staged_src
    assert "EPOCHS = 5" in staged_src
