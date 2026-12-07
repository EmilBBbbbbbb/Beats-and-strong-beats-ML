"""Prepare commercial-licensed datasets into float16 50 fps log-Mel cache."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qildo_beats.config import AudioConfig  # noqa: E402
from qildo_beats.data.cache import (  # noqa: E402
    ManifestEntry,
    assert_disk_budget,
    write_manifest,
)
from qildo_beats.data.groove import prepare_groove  # noqa: E402
from qildo_beats.data.guitarset import prepare_guitarset  # noqa: E402
from qildo_beats.logging_utils import log_environment, setup_logging  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stream-prepare commercial CC BY 4.0 datasets (<=15 GB disk)."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["guitarset"],
        choices=["guitarset", "groove"],
        help="Commercial datasets to prepare.",
    )
    parser.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "data_cache")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--keep-zips", action="store_true")
    parser.add_argument("--max-disk-gb", type=float, default=15.0)
    parser.add_argument("--max-tracks", type=int, default=None)
    parser.add_argument(
        "--subset",
        action="store_true",
        help="Prepare a fast stratified subset (30 tracks per dataset) for quick verification.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Optional log file path.",
    )
    args = parser.parse_args(argv)

    logger = setup_logging(log_file=args.log_file, stream=sys.stdout)
    log_environment(logger, work_dir=args.output_dir)

    max_tracks = args.max_tracks
    if args.subset and max_tracks is None:
        max_tracks = 30

    logger.info(
        "Starting dataset preparation: datasets=%s | subset=%s | max_tracks=%s | output_dir=%s | max_disk_gb=%.2f",
        args.datasets,
        args.subset,
        max_tracks,
        args.output_dir,
        args.max_disk_gb,
    )

    audio_cfg = AudioConfig()
    all_entries: list[ManifestEntry] = []

    if "guitarset" in args.datasets:
        all_entries.extend(
            prepare_guitarset(
                output_dir=args.output_dir,
                audio_cfg=audio_cfg,
                download=not args.no_download,
                raw_dir=args.raw_dir,
                cleanup_zips=not args.keep_zips,
                max_disk_gb=args.max_disk_gb,
                max_tracks=max_tracks,
            )
        )

    if "groove" in args.datasets:
        all_entries.extend(
            prepare_groove(
                output_dir=args.output_dir,
                audio_cfg=audio_cfg,
                download=not args.no_download,
                raw_dir=args.raw_dir,
                cleanup_zips=not args.keep_zips,
                max_disk_gb=args.max_disk_gb,
                max_tracks=max_tracks,
            )
        )

    manifest_path = write_manifest(all_entries, args.output_dir / "manifest.json")
    used_gb = assert_disk_budget(args.output_dir, limit_gb=args.max_disk_gb)
    split_counts = {
        s: sum(1 for e in all_entries if e.split == s)
        for s in ("train", "val", "test")
    }
    logger.info(
        "Manifest written to %s: total=%d | splits=%s | disk_used=%.4f/%.2f GB",
        manifest_path,
        len(all_entries),
        split_counts,
        used_gb,
        args.max_disk_gb,
    )
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "total_tracks": len(all_entries),
                "splits": split_counts,
                "disk_used_gb": round(used_gb, 4),
                "max_disk_gb": args.max_disk_gb,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
