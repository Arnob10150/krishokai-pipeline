from __future__ import annotations

from pathlib import Path


def resolve_hf_snapshot(cache_root: Path, repo_dir_name: str) -> Path:
    model_root = cache_root / repo_dir_name
    ref_path = model_root / "refs" / "main"
    if not ref_path.exists():
        raise FileNotFoundError(f"Missing Hugging Face ref file: {ref_path}")
    ref_name = ref_path.read_text(encoding="utf-8").strip()
    snapshot_path = model_root / "snapshots" / ref_name
    if not snapshot_path.exists():
        raise FileNotFoundError(f"Missing Hugging Face snapshot: {snapshot_path}")
    return snapshot_path
