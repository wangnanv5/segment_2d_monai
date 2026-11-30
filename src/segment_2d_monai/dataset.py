"""Data pipeline: file pairing, train/val split, transforms and DataLoaders."""

from __future__ import annotations

from pathlib import Path

from monai.data import DataLoader, Dataset
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    RandFlipd,
    RandGaussianNoised,
    RandRotated,
    RandZoomd,
    ScaleIntensityd,
)

from .config import Config

IMAGE_SUBDIR = "images"
MASK_SUBDIR = "masks"
TRAIN_RATIO = 0.9


def build_data_list(data_root: Path) -> list[dict[str, Path]]:
    """Pair every image with the mask of the same (sorted) position."""
    image_files = sorted((data_root / IMAGE_SUBDIR).glob("*.png"))
    mask_files = sorted((data_root / MASK_SUBDIR).glob("*.png"))
    return [{"image": image, "label": mask} for image, mask in zip(image_files, mask_files)]


def split_data(
    data_dicts: list[dict[str, Path]], train_ratio: float = TRAIN_RATIO
) -> tuple[list[dict[str, Path]], list[dict[str, Path]]]:
    train_size = int(train_ratio * len(data_dicts))
    return data_dicts[:train_size], data_dicts[train_size:]


def build_train_transforms() -> Compose:
    return Compose(
        [
            LoadImaged(keys=["image", "label"], reader="PILReader", reverse_indexing=False),
            EnsureChannelFirstd(keys=["image", "label"]),
            ScaleIntensityd(keys=["image"]),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=[0, 1]),
            RandZoomd(keys=["image", "label"], min_zoom=0.8, max_zoom=1.2, prob=0.5),
            RandRotated(keys=["image", "label"], range_x=15, prob=0.5, keep_size=True),
            RandGaussianNoised(keys=["image"], prob=0.2, mean=0.0, std=0.1),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def build_validate_transforms() -> Compose:
    return Compose(
        [
            LoadImaged(keys=["image", "label"], reader="PILReader", reverse_indexing=False),
            EnsureChannelFirstd(keys=["image", "label"]),
            ScaleIntensityd(keys=["image"]),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def build_validate_loader(cfg: Config, batch_size: int = 2) -> DataLoader:
    """Validation split with the deterministic transforms; also used for inference."""
    _, validate_files = split_data(build_data_list(cfg.data_root))
    validate_dataset = Dataset(data=validate_files, transform=build_validate_transforms())
    return DataLoader(
        validate_dataset,
        batch_size=batch_size,
        num_workers=cfg.val_num_workers,
        pin_memory=True,
    )


def build_loaders(cfg: Config) -> tuple[DataLoader, DataLoader]:
    """Build the shuffled training loader and the validation loader."""
    train_files, _ = split_data(build_data_list(cfg.data_root))

    train_dataset = Dataset(data=train_files, transform=build_train_transforms())
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    return train_loader, build_validate_loader(cfg)
