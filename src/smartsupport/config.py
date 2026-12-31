"""Configuration and path helpers for SmartSupport AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv
except ImportError:

    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        """No-op fallback when python-dotenv is unavailable."""
        return False


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def load_project_env(env_path: Path | None = None, *, override: bool = False) -> Path | None:
    """Load environment variables from .env without overriding explicit shell variables."""
    target = env_path or (get_project_root() / ".env")
    if target.exists():
        load_dotenv(dotenv_path=target, override=override)
        return target
    return None


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for dataset source, attribution, and local paths."""

    repo_id: str
    filename: str
    license: str
    attribution: str
    raw_dir: Path
    processed_dir: Path


@dataclass(frozen=True)
class AuditConfig:
    """Configuration for dataset auditing thresholds and column groups."""

    output_dir: Path
    near_duplicate_threshold: float = 0.90
    near_duplicate_secondary_threshold: float = 0.85
    near_duplicate_max_features: int = 50000
    token_approximation_factor: float = 1.35
    candidate_input_columns: tuple[str, ...] = ("subject", "body")
    candidate_target_columns: tuple[str, ...] = ("queue", "priority")
    suspected_leakage_columns: tuple[str, ...] = ("answer",)
    metadata_columns_to_audit: tuple[str, ...] = (
        "type",
        "language",
        "version",
        "tag_1",
        "tag_2",
        "tag_3",
        "tag_4",
        "tag_5",
        "tag_6",
        "tag_7",
        "tag_8",
    )


@dataclass(frozen=True)
class ProjectDataConfig:
    """Top-level data and audit settings."""

    dataset: DatasetConfig
    audit: AuditConfig
    config_path: Path = field(repr=False)


def _resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


def load_data_config(config_path: Path | None = None) -> ProjectDataConfig:
    """Load data and audit configuration from YAML."""
    root = get_project_root()
    resolved_config = config_path or (root / "configs" / "data.yaml")
    with resolved_config.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    ds_raw = raw.get("dataset", {})
    audit_raw = raw.get("audit", {})

    dataset_cfg = DatasetConfig(
        repo_id=str(ds_raw["repo_id"]),
        filename=str(ds_raw["filename"]),
        license=str(ds_raw["license"]),
        attribution=str(ds_raw["attribution"]),
        raw_dir=_resolve_path(root, ds_raw.get("raw_dir", "data/raw")),
        processed_dir=_resolve_path(root, ds_raw.get("processed_dir", "data/processed")),
    )

    audit_cfg = AuditConfig(
        output_dir=_resolve_path(root, audit_raw.get("output_dir", "reports/audit")),
        near_duplicate_threshold=float(audit_raw.get("near_duplicate_threshold", 0.90)),
        near_duplicate_secondary_threshold=float(
            audit_raw.get("near_duplicate_secondary_threshold", 0.85)
        ),
        near_duplicate_max_features=int(audit_raw.get("near_duplicate_max_features", 50000)),
        token_approximation_factor=float(audit_raw.get("token_approximation_factor", 1.35)),
        candidate_input_columns=tuple(
            audit_raw.get("candidate_input_columns", ["subject", "body"])
        ),
        candidate_target_columns=tuple(
            audit_raw.get("candidate_target_columns", ["queue", "priority"])
        ),
        suspected_leakage_columns=tuple(audit_raw.get("suspected_leakage_columns", ["answer"])),
        metadata_columns_to_audit=tuple(
            audit_raw.get(
                "metadata_columns_to_audit",
                [
                    "type",
                    "language",
                    "version",
                    "tag_1",
                    "tag_2",
                    "tag_3",
                    "tag_4",
                    "tag_5",
                    "tag_6",
                    "tag_7",
                    "tag_8",
                ],
            )
        ),
    )

    return ProjectDataConfig(
        dataset=dataset_cfg,
        audit=audit_cfg,
        config_path=resolved_config,
    )
