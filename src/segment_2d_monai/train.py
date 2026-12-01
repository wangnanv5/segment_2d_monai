"""Training: one epoch of forward pass, deep-supervision loss, backward and scheduler step."""

from __future__ import annotations

import torch
from loguru import logger
from monai.data import DataLoader
from monai.networks.nets import DynUNet
from torch.utils.tensorboard import SummaryWriter


def deep_supervision_loss(outputs: torch.Tensor, labels: torch.Tensor, loss_function) -> torch.Tensor:
    """Weight each deep-supervision head by 0.5**i, normalized to sum to 1.

    DynUNet with deep supervision returns stacked heads (B, heads, C, H, W); plain networks
    (e.g. smp.DeepLabV3Plus) return (B, C, H, W), in which case there is nothing to weight.
    """
    if outputs.dim() == 4:
        return loss_function(outputs, labels)

    preds_unbind = torch.unbind(outputs, dim=1)
    weights = [0.5**i for i in range(len(preds_unbind))]
    weights = [weight / sum(weights) for weight in weights]

    total_loss = torch.zeros((), device=outputs.device)
    for pred, weight in zip(preds_unbind, weights):
        total_loss = total_loss + weight * loss_function(pred, labels)
    return total_loss


def train_epoch(
    model: DynUNet,
    train_loader: DataLoader,
    device: torch.device,
    loss_function,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
    writer: SummaryWriter,
    epoch: int,
    epochs: int,
) -> float:
    model.train()
    epoch_loss = 0.0

    for batch_data in train_loader:
        inputs = batch_data["image"].to(device)
        labels = batch_data["label"].to(device)

        optimizer.zero_grad()

        with torch.amp.autocast(device_type="cuda"):
            outputs = model(inputs)
            total_loss = deep_supervision_loss(outputs, labels, loss_function)

        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        epoch_loss += total_loss.item()

    lr_scheduler.step()
    epoch_loss /= len(train_loader)
    logger.info(f"Epoch {epoch + 1}/{epochs}, Train Loss: {epoch_loss:.4f}")

    writer.add_scalar("Train/Loss", epoch_loss, epoch)
    return epoch_loss
