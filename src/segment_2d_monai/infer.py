"""Inference: load a saved checkpoint and write predicted masks to disk."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from loguru import logger
from monai.data import DataLoader
from monai.networks.nets import DynUNet
from PIL import Image


def load_checkpoint(model: DynUNet, weights: str | Path) -> DynUNet:
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(f"checkpoint not found: {weights}")

    state_dict = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    logger.info(f"Loaded weights from {weights}")
    return model


def predict(
    model: DynUNet,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    output_dir: str | Path,
) -> list[Path]:
    """Write one class-index PNG per input image, scaled back to 0..255 for viewing."""
    model.eval()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    with torch.no_grad():
        for batch in loader:
            inputs = batch["image"].to(device)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                outputs = model(inputs)

            preds = torch.argmax(outputs, dim=1).cpu().numpy().astype(np.uint8)
            filenames = batch["image"].meta["filename_or_obj"]
            for i, pred in enumerate(preds):
                name = Path(filenames[i]).stem
                path = output_dir / f"{name}.png"
                Image.fromarray(pred * (255 // (num_classes - 1))).save(path)
                saved.append(path)

    logger.info(f"Wrote {len(saved)} predictions to {output_dir}")
    return saved
