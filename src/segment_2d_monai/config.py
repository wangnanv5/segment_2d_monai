from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import (
    AliasChoices,
    AliasGenerator,
    BaseModel,
    ConfigDict,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    field_validator,
)


class Config(BaseModel):
    model_config = ConfigDict(
        alias_generator=AliasGenerator(
            validation_alias=lambda field: AliasChoices(field.upper(), field),
            serialization_alias=str.upper,
        ),
        extra="forbid",
        frozen=True,
    )

    # Spatial size (H, W) fed to the network; inputs are resized/padded to this.
    roi_size: tuple[int, int] = (512, 512)
    batch_size: PositiveInt = 10
    epochs: PositiveInt = 1000
    # Background + foreground for binary segmentation.
    num_classes: PositiveInt = 2

    # Model input channels (RGB images -> 3) and output channels (= num_classes).
    in_channels: PositiveInt = 3
    # AdamW hyper-parameters.
    lr: PositiveFloat = 1e-3
    weight_decay: NonNegativeFloat = 1e-5
    # DataLoader workers for the training and validation loaders.
    num_workers: NonNegativeInt = 16
    val_num_workers: NonNegativeInt = 4

    # Directory holding the new_image/ and new_mask/ subfolders.
    data_root: Path = Path("/home/neo/data/merge")
    # TensorBoard and checkpoint output directory.
    log_dir: Path = Path("runs/monai_seg_logs")

    @field_validator("roi_size")
    @classmethod
    def _check_roi_size(cls, value: tuple[int, int]) -> tuple[int, int]:
        if any(size <= 0 for size in value):
            raise ValueError(f"roi_size must be positive, got {value}")
        return value

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides: Any) -> "Config":
        """Load a YAML file, then apply keyword overrides on top of it."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"config file not found: {path}")

        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise TypeError(f"{path} must contain a YAML mapping, got {type(raw).__name__}")

        return cls.model_validate(_deep_merge(raw, _upper_keys(overrides)))

    def to_yaml(self, path: str | Path) -> Path:
        """Write the effective config back to YAML (uppercase keys, tuples as lists)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(
                self.model_dump(by_alias=True, mode="json"),
                sort_keys=False,
                allow_unicode=True,
                default_flow_style=None,
            ),
            encoding="utf-8",
        )
        return path


def _upper_keys(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize keys to the uppercase alias form so overrides replace, not duplicate, YAML keys."""
    return {
        (key.upper() if isinstance(key, str) else key): (
            _upper_keys(value) if isinstance(value, dict) else value
        )
        for key, value in data.items()
    }


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into `base` without mutating either input."""
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged
