# segment_2d_monai

2D medical image segmentation with [MONAI](https://monai.io/) and PyTorch (CUDA 12.8).

## Environment

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

PyTorch wheels come from the `cu128` index configured in `pyproject.toml`; other packages default to a PyPI mirror. To use CPU-only PyTorch, switch the index to `https://download.pytorch.org/whl/cpu` and re-run `uv sync`.

## Stack

- torch / torchvision 2.11.0+cu128
- monai 1.6
- nibabel, scipy, scikit-image, matplotlib, pandas, einops, tqdm, tensorboard
