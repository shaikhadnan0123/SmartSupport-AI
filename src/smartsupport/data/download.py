"""Download and verify raw ticket datasets locally without committing raw files to Git."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from smartsupport.config import DatasetConfig


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest for a local file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_hf_dataset_repo(repo_id: str) -> dict[str, Any]:
    """Fetch dataset metadata and file listing from Hugging Face Hub."""
    api = HfApi()
    info = api.dataset_info(repo_id=repo_id)
    siblings = [s.rfilename for s in (info.siblings or []) if getattr(s, "rfilename", None)]
    card_data = info.card_data.to_dict() if info.card_data is not None else {}
    return {
        "repo_id": repo_id,
        "repo_sha": getattr(info, "sha", None),
        "last_modified": str(getattr(info, "last_modified", None)),
        "card_license": card_data.get("license"),
        "tags": list(getattr(info, "tags", []) or []),
        "repo_files": siblings,
    }


def download_dataset(
    cfg: DatasetConfig,
    *,
    filename: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Download the configured CSV file from Hugging Face Hub into data/raw and save a manifest."""
    target_filename = filename or cfg.filename
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    local_csv_path = cfg.raw_dir / target_filename

    repo_meta: dict[str, Any] = {}
    try:
        repo_meta = _inspect_hf_dataset_repo(cfg.repo_id)
    except Exception as exc:  # pragma: no cover - network edge guard
        repo_meta = {"repo_id": cfg.repo_id, "metadata_error": str(exc)}

    if force or not local_csv_path.exists():
        downloaded_path = hf_hub_download(
            repo_id=cfg.repo_id,
            filename=target_filename,
            repo_type="dataset",
            local_dir=str(cfg.raw_dir),
            force_download=force,
        )
        local_csv_path = Path(downloaded_path)

    if not local_csv_path.exists():
        raise FileNotFoundError(f"Expected downloaded dataset at {local_csv_path}, but not found.")

    sha256 = compute_sha256(local_csv_path)
    size_bytes = local_csv_path.stat().st_size

    # Quick schema/row sanity check without retaining full frame in memory unnecessarily.
    df_preview = pd.read_csv(local_csv_path, low_memory=False)
    manifest: dict[str, Any] = {
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "repo_id": cfg.repo_id,
        "filename": target_filename,
        "local_path": str(local_csv_path),
        "license": cfg.license,
        "attribution": cfg.attribution,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "row_count": int(len(df_preview)),
        "column_count": int(len(df_preview.columns)),
        "columns": [str(col) for col in df_preview.columns],
        "hf_repo_metadata": repo_meta,
    }

    manifest_path = cfg.raw_dir / "download_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    manifest["manifest_path"] = str(manifest_path)
    return manifest
