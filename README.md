# 2D Gaussian Splatting Research Implementation

A CUDA/PyTorch implementation of 2D Gaussian Splatting.

This repository is an independent research implementation inspired by **2D Gaussian Splatting for Geometrically Accurate Radiance Fields (SIGGRAPH 2024)**. It is not the official 2DGS repository.

- Official 2DGS repository: https://github.com/hbb1/2d-gaussian-splatting
- 2DGS project page: https://surfsplatting.github.io/

## Features

- Custom CUDA rasterizer for 2D Gaussian Splatting
- CUDA implementations of forward and backward rasterization

## Requirements

- Linux
- NVIDIA GPU
- Docker Engine
- NVIDIA Container Toolkit
- Docker Compose v2

The provided Docker image uses CUDA 12.8 and PyTorch 2.11.0.

## Quick Start

Build and enter the Docker environment:

```bash
make up
make shell
```

Build the CUDA rasterizer:

```bash
./scripts/build.sh
```

After placing a dataset under `dataset/`, prepare its metadata once:

```bash
./scripts/prepare_dataset.sh scan24
```

Train:

```bash
./scripts/train.sh scan24
```

Test a checkpoint:

```bash
./scripts/test.sh outputs/2dgs/<run>/checkpoint_030000.pt
```

View a checkpoint:

```bash
./scripts/view.sh outputs/2dgs/<run>/checkpoint_030000.pt
```

## Installation

### Docker

```bash
make up
make shell
```

Useful commands:

```bash
make down
make rebuild
make logs
make ps
```

## Build

Build the CUDA rasterizer:

```bash
./scripts/build.sh
```

or:

```bash
make build
```

## Datasets

The current loader expects COLMAP-formatted scenes.

A typical dataset layout is:

```text
dataset/
├── 360_v2/
│   └── garden/
├── dtu/
│   └── DTU/
│       └── scan24/
└── south-building/
```

Each scene should contain either:

```text
images/
sparse/0/
```

or an undistorted COLMAP layout:

```text
undistorted/images/
undistorted/sparse/
```

### Mip-NeRF 360

- Project page: https://jonbarron.info/mipnerf360/
- Dataset part 1: https://storage.googleapis.com/gresearch/refraw360/360_v2.zip
- Dataset part 2: https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip

### DTU

- 2DGS preprocessed DTU + COLMAP data: https://drive.google.com/drive/folders/1SJFgt8qhQomHX55Q4xSvYE2C6-8tFll9
- Official DTU MVS dataset: https://roboimagedata.compute.dtu.dk/?page_id=36
- Official DTU SampleSet: https://roboimagedata2.compute.dtu.dk/data/MVS/SampleSet.zip

### South Building

- COLMAP datasets: https://demuc.de/colmap/datasets/
- South Building archive: https://github.com/colmap/colmap/releases/download/3.11.1/south-building.zip

## Dataset Configuration

Datasets are configured in:

```text
bee/2dgs/config/base.toml
```

Example:

```toml
[dataset]
dir_name = "dataset"
use = "scan24"

[dataset.scan24]
dir_name = "dtu/DTU/scan24"
metadata = "dtu_scan24.json"
```

The resolved dataset path is:

```text
<dataset.dir_name>/<dataset.<name>.dir_name>
```

For the example above:

```text
dataset/dtu/DTU/scan24
```

## Dataset Metadata

For a new dataset, generate the train/test metadata once:

```bash
./scripts/prepare_dataset.sh garden
```

The default split is configured in `base.toml`:

```toml
[dataset.split]
strategy = "llffhold"
ordering = "image_name"
hold = 8
remainder = 0
```

To generate a deterministic random split:

```bash
python -m bee.2dgs.prepare_dataset \
  --dataset scan24 \
  --strategy random \
  --train-ratio 0.8 \
  --seed 123
```

Existing metadata is not overwritten unless `--force` is provided.

```bash
python -m bee.2dgs.prepare_dataset \
  --dataset scan24 \
  --force
```

## Training

```bash
./scripts/train.sh scan24
```

Equivalent Make command:

```bash
make train DATASET=scan24
```

Training outputs are written to:

```text
outputs/2dgs/<run>/
```

Override configuration values directly from the command line when needed:

```bash
./scripts/train.sh scan24 \
  --base.iteration.steps 30000 \
  --base.iteration.save_every 1000
```

## Testing

```bash
./scripts/test.sh outputs/2dgs/<run>/checkpoint_030000.pt
```

Equivalent Make command:

```bash
make test CHECKPOINT=outputs/2dgs/<run>/checkpoint_030000.pt
```

The evaluator uses the fixed test split associated with the dataset metadata.

Reported metrics:

- PSNR
- SSIM
- LPIPS

Results are written to:

```text
outputs/2dgs/<run>/test/checkpoint_030000/
```

## Viewer

```bash
./scripts/view.sh outputs/2dgs/<run>/checkpoint_030000.pt
```

Equivalent Make command:

```bash
make view CHECKPOINT=outputs/2dgs/<run>/checkpoint_030000.pt
```

The default viewer port is `8080`.

## Configuration

The default configuration is:

```text
bee/2dgs/config/base.toml
```

Most scalar values can be overridden from the command line.

Example:

```bash
./scripts/train.sh scan24 \
  --base.iteration.steps 30000
```

## License

See `LICENSE.md` for licensing terms.

Dataset licenses and citation requirements are controlled by their respective authors.