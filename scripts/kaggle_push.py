"""Stdlib-only Kaggle CLI wrapper to stage, push, monitor, and pull run_kaggle.ipynb."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SLUG = "qildo-beat-tracking-train"
DEFAULT_NOTEBOOK = _REPO_ROOT / "run_kaggle.ipynb"
TERMINAL_STATES = {"complete", "error", "cancelacknowledged"}


def _resolve_username_from_kaggle_cli() -> str | None:
    """Resolve Kaggle username from `kaggle config view` (e.g. ACCESS_TOKEN auth)."""
    try:
        cli = find_kaggle_cli()
        proc = subprocess.run(
            [*cli, "config", "view"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            match = re.search(
                r"^\s*-\s*username:\s*(\S+)\s*$",
                proc.stdout,
                flags=re.MULTILINE,
            )
            if match:
                username = match.group(1).strip()
                if username and username.lower() != "none":
                    return username
    except Exception:
        pass
    return None


def resolve_kaggle_username(explicit: str | None = None) -> str:
    """Resolve Kaggle username from CLI arg, env var, kaggle.json, or `kaggle config view`."""
    if explicit and explicit.strip():
        return explicit.strip()

    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if env_user:
        return env_user

    config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR") or (Path.home() / ".kaggle"))
    kaggle_json = config_dir / "kaggle.json"
    if kaggle_json.exists():
        try:
            data = json.loads(kaggle_json.read_text(encoding="utf-8"))
            username = str(data.get("username", "")).strip()
            if username:
                return username
        except Exception as exc:
            raise ValueError(f"Failed to read Kaggle username from {kaggle_json}: {exc}") from exc

    cli_user = _resolve_username_from_kaggle_cli()
    if cli_user:
        return cli_user

    raise ValueError(
        "Kaggle username not found. Pass --username, set KAGGLE_USERNAME, or place "
        f"kaggle.json in {config_dir}."
    )


def find_kaggle_cli() -> list[str]:
    """Locate the Kaggle CLI executable or python -m kaggle.cli."""
    exe = shutil.which("kaggle")
    if exe:
        return [exe]

    scripts_dir = Path(sys.executable).parent
    for candidate_name in ("kaggle.exe", "kaggle"):
        candidate = scripts_dir / candidate_name
        if candidate.exists():
            return [str(candidate)]

    if importlib.util.find_spec("kaggle") is not None:
        return [sys.executable, "-m", "kaggle.cli"]

    raise RuntimeError(
        "Kaggle CLI not found. Install it with: pip install kaggle"
    )


def build_kernel_metadata(
    username: str,
    slug: str,
    code_file: str = "run_kaggle.ipynb",
    is_private: bool = True,
    enable_gpu: bool = True,
    enable_internet: bool = True,
) -> dict[str, Any]:
    """Construct Kaggle kernel-metadata.json payload."""
    return {
        "id": f"{username}/{slug}",
        "title": slug,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": bool(is_private),
        "enable_gpu": bool(enable_gpu),
        "enable_tpu": False,
        "enable_internet": bool(enable_internet),
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def _replace_assignment(source_text: str, var_name: str, value_repr: str) -> str:
    pattern = re.compile(rf"^({re.escape(var_name)}\s*=\s*)([^\r\n#]+)(.*)$", re.MULTILINE)
    return pattern.sub(lambda m: f"{m.group(1)}{value_repr}{m.group(3)}", source_text, count=1)


def patch_notebook_config(
    nb_data: dict[str, Any],
    *,
    branch: str | None = None,
    datasets: list[str] | None = None,
    subset: bool | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Return a deep-copied notebook with top-of-cell runner config values overridden."""
    patched = copy.deepcopy(nb_data)
    replacements: list[tuple[str, str]] = []
    if branch is not None:
        replacements.append(("BRANCH", json.dumps(branch)))
    if datasets is not None:
        replacements.append(("DATASETS", json.dumps(list(datasets))))
    if subset is not None:
        replacements.append(("SUBSET", "True" if subset else "False"))
    if epochs is not None:
        replacements.append(("EPOCHS", str(int(epochs))))
    if batch_size is not None:
        replacements.append(("BATCH_SIZE", str(int(batch_size))))

    if not replacements:
        return patched

    for cell in patched.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        raw_source = cell.get("source", [])
        was_list = isinstance(raw_source, list)
        text = "".join(raw_source) if was_list else str(raw_source)
        updated = text
        for var_name, val_repr in replacements:
            updated = _replace_assignment(updated, var_name, val_repr)
        if updated != text:
            cell["source"] = updated.splitlines(keepends=True) if was_list else updated

    return patched


def check_git_sync(repo_dir: Path = _REPO_ROOT) -> list[str]:
    """Return non-fatal warnings if local repo has uncommitted or unpushed changes."""
    warnings: list[str] = []
    try:
        st = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if st.returncode == 0 and st.stdout.strip():
            warnings.append(
                "Local git working tree has uncommitted changes; Kaggle clones from GitHub."
            )
    except Exception:
        pass

    try:
        ahead = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-list", "--count", "@{u}..HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if ahead.returncode == 0 and ahead.stdout.strip().isdigit():
            n_ahead = int(ahead.stdout.strip())
            if n_ahead > 0:
                warnings.append(
                    f"Local branch is {n_ahead} commit(s) ahead of upstream; push to GitHub before running on Kaggle."
                )
    except Exception:
        pass

    return warnings


def parse_status_state(status_output: str) -> str:
    """Normalize `kaggle kernels status` output into lowercase state keyword."""
    text = status_output.strip()
    match = re.search(r'has status\s+"([^"]+)"', text, flags=re.IGNORECASE)
    raw = match.group(1) if match else text
    norm = raw.strip().lower()
    if "." in norm:
        norm = norm.rsplit(".", 1)[-1]
    for state in ("queued", "running", "complete", "error", "cancelacknowledged"):
        if state in norm:
            return state
    return norm or "unknown"


def _run_kaggle(cli: list[str], args: list[str], capture: bool = False) -> subprocess.CompletedProcess[str]:
    cmd = [*cli, *args]
    return subprocess.run(cmd, capture_output=capture, text=True, check=False)


def _pull_and_summarize(
    cli: list[str],
    kernel_id: str,
    out_dir: Path,
    copy_weights: bool = False,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading outputs for {kernel_id} -> {out_dir}")
    proc = _run_kaggle(cli, ["kernels", "output", kernel_id, "-p", str(out_dir)])
    if proc.returncode != 0:
        print(f"kaggle kernels output exited with code {proc.returncode}", file=sys.stderr)
        return proc.returncode

    files = sorted(p for p in out_dir.rglob("*") if p.is_file())
    print(f"Downloaded {len(files)} file(s):")
    for f in files:
        print(f"  {f.relative_to(out_dir)} ({f.stat().st_size / 1e6:.2f} MB)")

    for rel in ("logs/eval_test.json", "logs/benchmark.json"):
        target = out_dir / rel
        if target.exists():
            print(f"\n--- {rel} ---")
            print(target.read_text(encoding="utf-8").strip())

    train_log = out_dir / "logs" / "train.log"
    if train_log.exists():
        lines = train_log.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = lines[-25:]
        print(f"\n--- logs/train.log (last {len(tail)} lines) ---")
        for line in tail:
            print(line)

    if copy_weights:
        src_weights = out_dir / "weights" / "tcn_baseline.pt"
        if src_weights.exists():
            dst_weights = _REPO_ROOT / "weights" / "tcn_baseline.pt"
            dst_weights.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_weights, dst_weights)
            print(f"\nCopied weights -> {dst_weights}")
        else:
            print("\nWarning: weights/tcn_baseline.pt not found in pulled outputs.", file=sys.stderr)

    return 0


def _handle_push(args: argparse.Namespace) -> int:
    username = resolve_kaggle_username(args.username)
    kernel_id = f"{username}/{args.slug}"

    if not args.skip_git_check:
        for warn in check_git_sync(_REPO_ROOT):
            print(f"WARNING: {warn}", file=sys.stderr)

    nb_path = Path(args.notebook)
    if not nb_path.exists():
        raise FileNotFoundError(f"Notebook not found: {nb_path}")
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))

    subset_override: bool | None = True if args.subset else None
    patched_nb = patch_notebook_config(
        nb_data,
        branch=args.branch,
        datasets=args.datasets,
        subset=subset_override,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    metadata = build_kernel_metadata(
        username=username,
        slug=args.slug,
        code_file=nb_path.name,
        is_private=not args.public,
        enable_gpu=not args.no_gpu,
        enable_internet=True,
    )

    def _stage_and_run(stage_path: Path) -> int:
        stage_path.mkdir(parents=True, exist_ok=True)
        staged_nb = stage_path / nb_path.name
        staged_meta = stage_path / "kernel-metadata.json"
        staged_nb.write_text(json.dumps(patched_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        staged_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        if args.dry_run:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "stage_dir": str(stage_path),
                        "metadata": metadata,
                        "overrides": {
                            "branch": args.branch,
                            "datasets": args.datasets,
                            "subset": subset_override,
                            "epochs": args.epochs,
                            "batch_size": args.batch_size,
                        },
                    },
                    indent=2,
                )
            )
            return 0

        cli = find_kaggle_cli()
        print(f"Pushing {kernel_id} from {stage_path} ...")
        push_proc = _run_kaggle(cli, ["kernels", "push", "-p", str(stage_path)])
        if push_proc.returncode != 0:
            return push_proc.returncode

        if not args.wait:
            print(f"\nCheck status: python scripts/kaggle_push.py status --username {username} --slug {args.slug}")
            print(f"Pull outputs: python scripts/kaggle_push.py pull --username {username} --slug {args.slug}")
            return 0

        poll_s = max(5, int(args.poll_interval))
        last_state: str | None = None
        final_state = "unknown"
        while True:
            st_proc = _run_kaggle(cli, ["kernels", "status", kernel_id], capture=True)
            combined = (st_proc.stdout or "") + (st_proc.stderr or "")
            state = parse_status_state(combined)
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if state != last_state:
                print(f"[{ts}] {kernel_id}: {combined.strip() or state}", flush=True)
                last_state = state
            if state in TERMINAL_STATES:
                final_state = state
                break
            time.sleep(poll_s)

        if args.pull_out is not None:
            _pull_and_summarize(cli, kernel_id, Path(args.pull_out), copy_weights=args.copy_weights)

        return 0 if final_state == "complete" else 1

    if args.stage_dir is not None:
        return _stage_and_run(Path(args.stage_dir))

    with tempfile.TemporaryDirectory(prefix="qildo_kaggle_stage_") as tmpdir:
        return _stage_and_run(Path(tmpdir))


def _handle_status(args: argparse.Namespace) -> int:
    username = resolve_kaggle_username(args.username)
    kernel_id = f"{username}/{args.slug}"
    cli = find_kaggle_cli()
    proc = _run_kaggle(cli, ["kernels", "status", kernel_id])
    return proc.returncode


def _handle_pull(args: argparse.Namespace) -> int:
    username = resolve_kaggle_username(args.username)
    kernel_id = f"{username}/{args.slug}"
    cli = find_kaggle_cli()
    return _pull_and_summarize(cli, kernel_id, Path(args.out_dir), copy_weights=args.copy_weights)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage, push, monitor, and pull Kaggle runs of run_kaggle.ipynb."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_push = sub.add_parser("push", help="Stage kernel-metadata.json + run_kaggle.ipynb and push to Kaggle.")
    p_push.add_argument("--username", type=str, default=None)
    p_push.add_argument("--slug", type=str, default=DEFAULT_SLUG)
    p_push.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    p_push.add_argument("--branch", type=str, default=None)
    p_push.add_argument("--datasets", nargs="+", default=None)
    p_push.add_argument("--subset", action="store_true", help="Override SUBSET = True in staged notebook.")
    p_push.add_argument("--epochs", type=int, default=None)
    p_push.add_argument("--batch-size", type=int, default=None)
    p_push.add_argument("--public", action="store_true", help="Publish kernel publicly (default: private).")
    p_push.add_argument("--no-gpu", action="store_true", help="Disable GPU accelerator.")
    p_push.add_argument("--stage-dir", type=Path, default=None, help="Optional persistent staging folder.")
    p_push.add_argument("--wait", action="store_true", help="Poll kernel status until completion.")
    p_push.add_argument("--poll-interval", type=int, default=30, help="Polling interval in seconds when --wait is set.")
    p_push.add_argument("--pull-out", type=Path, default=None, help="Download outputs here after --wait finishes.")
    p_push.add_argument("--copy-weights", action="store_true", help="Copy pulled weights/tcn_baseline.pt to repo weights/.")
    p_push.add_argument("--skip-git-check", action="store_true")
    p_push.add_argument("--dry-run", action="store_true", help="Write staged files and print metadata without pushing.")

    p_status = sub.add_parser("status", help="Check Kaggle kernel status.")
    p_status.add_argument("--username", type=str, default=None)
    p_status.add_argument("--slug", type=str, default=DEFAULT_SLUG)

    p_pull = sub.add_parser("pull", help="Download kernel outputs (weights + logs) from Kaggle.")
    p_pull.add_argument("--username", type=str, default=None)
    p_pull.add_argument("--slug", type=str, default=DEFAULT_SLUG)
    p_pull.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "kaggle_output")
    p_pull.add_argument("--copy-weights", action="store_true", help="Copy pulled weights/tcn_baseline.pt to repo weights/.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "push":
        return _handle_push(args)
    if args.command == "status":
        return _handle_status(args)
    if args.command == "pull":
        return _handle_pull(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
