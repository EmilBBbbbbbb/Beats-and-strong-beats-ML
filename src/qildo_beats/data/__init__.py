"""Commercial-licensed dataset preparation, caching, and PyTorch Dataset utilities."""

from qildo_beats.data.cache import (
    ALLOWED_LICENSES,
    ManifestEntry,
    assert_commercial_license,
    assert_disk_budget,
    get_dir_size_gb,
    load_track_cache,
    read_manifest,
    save_track_cache,
    write_manifest,
)
from qildo_beats.data.dataset import BeatTrackDataset, build_frame_targets
from qildo_beats.data.groove import GROOVE_LICENSE, parse_midi_beats, prepare_groove
from qildo_beats.data.guitarset import GUITARSET_LICENSE, parse_guitarset_jams, prepare_guitarset

__all__ = [
    "ALLOWED_LICENSES",
    "GROOVE_LICENSE",
    "GUITARSET_LICENSE",
    "BeatTrackDataset",
    "ManifestEntry",
    "assert_commercial_license",
    "assert_disk_budget",
    "build_frame_targets",
    "get_dir_size_gb",
    "load_track_cache",
    "parse_guitarset_jams",
    "parse_midi_beats",
    "prepare_groove",
    "prepare_guitarset",
    "read_manifest",
    "save_track_cache",
    "write_manifest",
]
