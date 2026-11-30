# segment_2d_monai

2D medical image segmentation with [MONAI](https://monai.io/) and PyTorch (CUDA 12.8).

## Environment

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

PyTorch wheels come from the `cu128` index configured in `pyproject.toml`; other packages default to a PyPI mirror. To use CPU-only PyTorch, switch the index to `https://download.pytorch.org/whl/cpu` and re-run `uv sync`.

## Usage

```bash
uv run python main.py train -c configs/default.yaml          # 训练，最优权重存为 best_metric_model.pth
uv run python main.py test -c configs/default.yaml \         # 推理：加载权重，掩码写到 runs/predictions
    -w best_metric_model.pth -o runs/predictions
```

```
main.py                     # 组装模型/优化器/数据，跑 epoch 循环，保存 best checkpoint
configs/default.yaml        # 实验配置
src/segment_2d_monai/
  config.py                 # Pydantic 校验 + YAML 读写
  dataset.py                # 文件配对、9:1 划分、transforms、DataLoader
  train.py                  # 单个 epoch 的训练与深监督加权 loss
  val.py                    # 验证、Dice 指标、TensorBoard 可视化
  infer.py                  # 加载 checkpoint，输出预测掩码 PNG
```

## Configuration

`configs/default.yaml` holds the settings; `segment_2d_monai.config.Config` validates them with Pydantic.

```python
from segment_2d_monai.config import Config

cfg = Config.from_yaml("configs/default.yaml", epochs=10)   # kwargs override the YAML
print(cfg.roi_size, cfg.batch_size, cfg.epochs, cfg.num_classes)   # (512, 512) 10 10 2

cfg.to_yaml("runs/exp1/config.yaml")                        # snapshot what a run actually used
```

All training hyper-parameters live in the YAML: `ROI_SIZE`, `BATCH_SIZE`, `EPOCHS`, `NUM_CLASSES`,
`IN_CHANNELS`, `LR`, `WEIGHT_DECAY`, `NUM_WORKERS`, `VAL_NUM_WORKERS`, plus `DATA_ROOT` and `LOG_DIR`.

Keys can be written as `ROI_SIZE` (canonical, emitted by `to_yaml`) or `roi_size`; unknown keys,
wrong types and out-of-range values fail at load time instead of mid-training.

## Stack

- torch / torchvision 2.11.0+cu128
- monai 1.6
- nibabel, scipy, scikit-image, matplotlib, pandas, einops, tqdm, tensorboard
- pydantic + pyyaml (config)
