"""CLI entry point: `train` fits a model, `test` runs inference with a saved checkpoint."""

from __future__ import annotations

from pathlib import Path

import click
import torch
from loguru import logger
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import DynUNet
from monai.utils import set_determinism
from torch.utils.tensorboard import SummaryWriter

import segmentation_models_pytorch as smp

from segment_2d_monai.config import Config
from segment_2d_monai.dataset import build_loaders, build_validate_loader
from segment_2d_monai.infer import load_checkpoint, predict
from segment_2d_monai.train import train_epoch
from segment_2d_monai.val import build_post_transforms, validate

CHECKPOINT_NAME = "best_metric_model.pth"

CONFIG_OPTION = click.option(
    "-c",
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path("configs/default.yaml"),
    show_default=True,
    help="YAML config file.",
)


def get_device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def build_model(cfg: Config, device: torch.device) -> DynUNet:
    return DynUNet(
        spatial_dims=2,
        in_channels=cfg.in_channels,
        out_channels=cfg.num_classes,
        kernel_size=[3, 3, 3, 3, 3],
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2, 2, 2, 2],
        norm_name="batch",
        deep_supervision=True,
        res_block=True,
    ).to(device)

def build_other_model(cfg: Config, device: torch.device) -> smp.DeepLabV3Plus:
    """DeepLabV3+ with an ImageNet-pretrained encoder (the notebook's model).

    activation is None so the network returns logits: DiceCELoss applies softmax itself,
    and the post transforms in val.py expect logits as well.
    """
    return smp.DeepLabV3Plus(
        encoder_name="resnet50",
        encoder_weights="imagenet",
        classes=cfg.num_classes,
        activation=None,
    ).to(device)

@click.group()
def cli() -> None:
    """2D medical image segmentation with MONAI."""


@cli.command()
@CONFIG_OPTION
def train(config_path: Path) -> None:
    """Train 2D segmentation with MONAI."""
    cfg = Config.from_yaml(config_path)

    set_determinism(seed=42)
    device = get_device()

    train_loader, validate_loader = build_loaders(cfg)
    # model = build_model(cfg, device)
    model = build_other_model(cfg, device)

    loss_function = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler()
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    post_pred, post_label = build_post_transforms(cfg.num_classes)

    writer = SummaryWriter(cfg.log_dir)
    cfg.to_yaml(cfg.log_dir / "config.yaml")

    best_metric = -1.0
    best_metric_epoch = -1

    for epoch in range(cfg.epochs):
        train_epoch(
            model=model,
            train_loader=train_loader,
            device=device,
            loss_function=loss_function,
            optimizer=optimizer,
            scaler=scaler,
            lr_scheduler=lr_scheduler,
            writer=writer,
            epoch=epoch,
            epochs=cfg.epochs,
        )
        metric = validate(
            model=model,
            validate_loader=validate_loader,
            device=device,
            writer=writer,
            dice_metric=dice_metric,
            post_pred=post_pred,
            post_label=post_label,
            num_classes=cfg.num_classes,
            epoch=epoch,
        )

        if metric > best_metric:
            best_metric = metric
            best_metric_epoch = epoch + 1
            torch.save(model.state_dict(), CHECKPOINT_NAME)
            logger.info(f"--> Saved New Best Model with Dice: {best_metric:.4f}")

    logger.info(f"训练完成！最高 Dice 精度: {best_metric:.4f} 出现在第 {best_metric_epoch} 代。")
    writer.close()


@cli.command()
@CONFIG_OPTION
@click.option(
    "-w",
    "--weights",
    "weights_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path(CHECKPOINT_NAME),
    show_default=True,
    help="Checkpoint saved by the train command.",
)
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("runs/predictions"),
    show_default=True,
    help="Where the predicted masks are written.",
)
def test(config_path: Path, weights_path: Path, output_dir: Path) -> None:
    """Run inference on the validation split with a saved checkpoint."""
    cfg = Config.from_yaml(config_path)

    device = get_device()
    model = build_model(cfg, device)
    load_checkpoint(model, weights_path)

    loader = build_validate_loader(cfg, batch_size=1)
    predict(model, loader, device, cfg.num_classes, output_dir)


if __name__ == "__main__":
    cli()
