"""Validation: inference pass, Dice metric, and TensorBoard sample images."""

from __future__ import annotations

import torch
from monai.data import DataLoader, decollate_batch
from monai.metrics import DiceMetric
from monai.networks.nets import DynUNet
from monai.transforms import Activations, AsDiscrete, Compose
from torch.utils.tensorboard import SummaryWriter

MAX_VISUAL_IMAGES = 2


def to_rgb(tensor: torch.Tensor) -> torch.Tensor:
    """Expand a single-channel mask to 3 channels so it can be concatenated with the RGB input."""
    if tensor.shape[0] == 1:
        return tensor.expand(3, -1, -1)
    return tensor


def build_post_transforms(num_classes: int) -> tuple[Compose, Compose]:
    """Post transforms for predictions (softmax + argmax) and labels (one-hot)."""
    post_pred = Compose([Activations(softmax=True), AsDiscrete(argmax=True, to_onehot=num_classes)])
    post_label = Compose([AsDiscrete(to_onehot=num_classes)])
    return post_pred, post_label


def validate(
    model: DynUNet,
    validate_loader: DataLoader,
    device: torch.device,
    writer: SummaryWriter,
    dice_metric: DiceMetric,
    post_pred: Compose,
    post_label: Compose,
    num_classes: int,
    epoch: int,
) -> float:
    model.eval()
    with torch.no_grad():
        for val_step, val_data in enumerate(validate_loader):
            val_inputs = val_data["image"].to(device)
            val_labels = val_data["label"].to(device)

            with torch.amp.autocast(device_type="cuda"):
                val_outputs = model(val_inputs)

            if val_step < MAX_VISUAL_IMAGES:
                img_tensor = val_inputs[0].cpu()
                label_tensor = val_labels[0].cpu().float() / (num_classes - 1)
                pred_tensor = (
                    torch.argmax(val_outputs[0], dim=0, keepdim=True).cpu().float()
                    / (num_classes - 1)
                )

                # One row per sample: [input | ground truth | prediction]
                row = torch.cat(
                    [
                        to_rgb(img_tensor),
                        to_rgb(label_tensor),
                        to_rgb(pred_tensor),
                    ],
                    dim=-1,
                )
                writer.add_image(f"Val_Samples/Sample_{val_step}", row, epoch)

            val_outputs_list = [post_pred(i) for i in decollate_batch(val_outputs)]
            val_labels_list = [post_label(i) for i in decollate_batch(val_labels)]

            dice_metric(y_pred=val_outputs_list, y=val_labels_list)

        metric = dice_metric.aggregate().item()
        dice_metric.reset()

        writer.add_scalar("Val/Dice_Metric", metric, epoch)
        return metric
