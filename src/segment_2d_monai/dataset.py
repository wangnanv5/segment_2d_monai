"""Data pipeline: file pairing, train/val split, transforms and DataLoaders."""

from __future__ import annotations

from pathlib import Path

import torch
from monai.data import DataLoader, Dataset
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    Lambdad,
    LoadImaged,
    NormalizeIntensityd,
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

# ImageNet statistics, the same constants smp.encoders.get_preprocessing_fn("resnet50", "imagenet") uses.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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


def to_binary_label(label: torch.Tensor) -> torch.Tensor:
    """Masks are stored as RGB (3 identical channels); keep one channel and binarize.

    Handles both 0/255 masks (with faint JPEG-style noise around 0) and already-binary 0/1 masks.
    """
    if label.shape[0] > 1:
        label = label[:1]
    if label.max() <= 1:
        return label.float()
    return (label > 127).float()


def build_train_transforms() -> Compose:
    return Compose(
        [
            LoadImaged(keys=["image", "label"], reader="PILReader", reverse_indexing=False),
            EnsureChannelFirstd(keys=["image", "label"]),
            ScaleIntensityd(keys=["image"]),
            Lambdad(keys=["label"], func=to_binary_label),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=[0, 1]),
            RandZoomd(
                keys=["image", "label"],
                min_zoom=0.8,
                max_zoom=1.2,
                prob=0.5,
                mode=("bilinear", "nearest"),
            ),
            RandRotated(
                keys=["image", "label"],
                range_x=15,
                prob=0.5,
                keep_size=True,
                mode=("bilinear", "nearest"),
            ),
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
            Lambdad(keys=["label"], func=to_binary_label),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def build_train_transforms_png() -> Compose:
    """Same augmentations as build_train_transforms, but normalized for an ImageNet-pretrained encoder.

    PNG pixels arrive as 0..255; they are divided by 255 first (so the Gaussian noise keeps its
    original 0..1 magnitude), then mean/std normalized per channel.
    """
    return Compose(
        [
            LoadImaged(keys=["image", "label"], reader="PILReader", reverse_indexing=False),
            EnsureChannelFirstd(keys=["image", "label"]),
            Lambdad(keys=["label"], func=to_binary_label),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=[0, 1]),
            # RandZoomd(
            #     keys=["image", "label"],
            #     min_zoom=0.8,
            #     max_zoom=1.2,
            #     prob=0.5,
            #     mode=("bilinear", "nearest"),
            # ),
            # RandRotated(
            #     keys=["image", "label"],
            #     range_x=15,
            #     prob=0.5,
            #     keep_size=True,
            #     mode=("bilinear", "nearest"),
            # ),
            ScaleIntensityd(keys=["image"], factor=1.0 / 255.0),
            RandGaussianNoised(keys=["image"], prob=0.2, mean=0.0, std=0.1),
            NormalizeIntensityd(
                keys=["image"],
                subtrahend=IMAGENET_MEAN,
                divisor=IMAGENET_STD,
                channel_wise=True,
            ),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def build_validate_transforms_png() -> Compose:
    """Deterministic PNG pipeline with ImageNet normalization, for validation and inference."""
    return Compose(
        [
            LoadImaged(keys=["image", "label"], reader="PILReader", reverse_indexing=False),
            EnsureChannelFirstd(keys=["image", "label"]),
            Lambdad(keys=["label"], func=to_binary_label),
            ScaleIntensityd(keys=["image"], factor=1.0 / 255.0),
            NormalizeIntensityd(
                keys=["image"],
                subtrahend=IMAGENET_MEAN,
                divisor=IMAGENET_STD,
                channel_wise=True,
            ),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def build_validate_loader(cfg: Config, batch_size: int = 2) -> DataLoader:
    """Validation split with the deterministic transforms; also used for inference."""
    _, validate_files = split_data(build_data_list(cfg.data_root))
    validate_dataset = Dataset(data=validate_files, transform=build_validate_transforms_png())
    return DataLoader(
        validate_dataset,
        batch_size=batch_size,
        num_workers=cfg.val_num_workers,
        pin_memory=True,
    )


def build_loaders(cfg: Config) -> tuple[DataLoader, DataLoader]:
    """Build the shuffled training loader and the validation loader."""
    train_files, _ = split_data(build_data_list(cfg.data_root))

    train_dataset = Dataset(data=train_files, transform=build_train_transforms_png())
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    return train_loader, build_validate_loader(cfg)
