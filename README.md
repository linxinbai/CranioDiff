# CranioDiff

CranioDiff is a PyTorch research implementation of a conditional diffusion model for 3D craniofacial structure segmentation in NIfTI volumes. It combines a 3D UNet image encoder with a diffusion denoiser and supports training, quantitative evaluation, and NIfTI-to-NIfTI inference.

> This repository contains research code only. Datasets, trained checkpoints, and clinical validation materials are not included.

## Highlights

- 3D NIfTI input and output (`.nii` and `.nii.gz`)
- Five foreground segmentation channels: `LR`, `MD`, `MX`, `RR`, and `SK`
- Conditional diffusion training with DDIM sampling
- Sliding-window inference based on MONAI
- Dice, HD95, recall, precision, and IoU evaluation
- Optional uncertainty-weighted fusion across diffusion steps
- Centralized experiment configuration in `config.py`

## Repository layout

```text
CranioDiff/
├── config.py                    # Data, runtime, training, and diffusion settings
├── train.py                     # Training entry point
├── test.py                      # Evaluation entry point
├── predict.py                   # NIfTI inference CLI
├── trainer.py                   # Training and validation infrastructure
├── launch.py                    # Single-node distributed launcher
├── data_processing/
│   ├── augmentation.py          # Voxel and medical-image augmentation
│   ├── dataset.py               # NIfTI dataset discovery and splitting
│   └── preprocessor.py          # Loading, normalization, and resizing
├── models/
│   ├── basic_unet.py            # Image encoder
│   ├── basic_unet_denose.py     # Conditional denoiser
│   ├── diffusion.py             # Gaussian diffusion implementation
│   ├── losses.py                # Segmentation losses
│   ├── resample.py              # Diffusion timestep samplers
│   ├── respace.py               # Respaced/DDIM diffusion
│   └── unet.py                  # UNet building blocks
└── utils/                       # Metrics, logging, LR, and checkpoint helpers
```

## Requirements

- Python 3.10 or newer
- PyTorch 2.2 or newer
- A CUDA-capable GPU is recommended for training and inference

Create an isolated environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA runtime when GPU support is required. See the official PyTorch installation instructions for the appropriate command.

## Dataset format

Set `PATHS['data_dir']` in `config.py` to a directory containing one subdirectory per case. Each case must include a paired image and label volume:

```text
dataset/
├── case_001/
│   ├── FULL.nii.gz
│   └── Seg.nii.gz
├── case_002/
│   ├── FULL.nii.gz
│   └── Seg.nii.gz
└── ...
```

The image is loaded as a single 3D modality. The label volume must contain integer values `0` through `5`, where `0` is background and values `1` through `5` follow the class order defined by `DATA['class_order']` in `config.py`.

Input volumes are intensity-normalized and resized to `DATA['target_shape']` when `PREPROCESSING['allow_resize']` is enabled. Labels use nearest-neighbor interpolation during resizing.

## Configuration

All experiment settings are defined in `config.py`. At minimum, review the following values before running the code:

| Section | Setting | Purpose |
| --- | --- | --- |
| `PATHS` | `data_dir` | Root directory of the NIfTI dataset |
| `PATHS` | `test_model_path` | Checkpoint used by `test.py` |
| `RUNTIME` | `device` | PyTorch device, such as `cuda:0` or `cpu` |
| `DATA` | `target_shape` | Model input volume size |
| `TRAINING` | `max_epoch`, `batch_size` | Main training controls |
| `DIFFUSION` | `diffusion_steps`, `sample_steps`, `eta` | Diffusion and DDIM sampling settings |
| `INFERENCE` | `sw_roi_size`, `sw_overlap` | Sliding-window inference settings |
| `ABLATON` | `USE_DIFFUSION_FUSION` | Enable uncertainty-weighted step fusion |

The default `data_dir` and `test_model_path` are intentionally unset so that local dataset and checkpoint paths are not committed to source control.

## Training

After configuring the dataset path and runtime device, start training with:

```bash
python train.py
```

Checkpoints are written below `checkpoints/model/` by default. Training logs, checkpoints, datasets, and generated predictions are ignored by Git.

For a single-node distributed run, configure `RUNTIME['num_gpus']` and the distributed settings in `config.py`; `train.py` invokes the bundled launcher when the selected runtime requires it.

## Evaluation

Set `PATHS['test_model_path']` in `config.py`, then run:

```bash
python test.py
```

The evaluation script uses the configured train/validation/test split and reports per-class and mean Dice, HD95, recall, precision, and IoU metrics.

## Inference

Run inference on a `FULL.nii`/`FULL.nii.gz` file or on a directory containing that file:

```bash
python predict.py \
  --input /path/to/case/FULL.nii.gz \
  --model /path/to/checkpoint.pt \
  --device cuda:0 \
  --output predictions
```

The prediction is saved as `Seg_pred.nii.gz`. The output is a single-channel integer label map in the original input shape and reuses the input affine when available.

Use CPU inference by passing `--device cpu`. Because this is a 3D diffusion model, CPU inference can be slow.

## Reproducibility notes

- The global random seed is controlled by `REPRODUCIBILITY['seed']`.
- Dataset splitting is controlled independently by `SPLIT['random_seed']`.
- `DIFFUSION['eta'] = 0.0` selects deterministic DDIM sampling; values greater than zero introduce sampling stochasticity.
- Exact reproducibility can still depend on the installed PyTorch/CUDA versions and hardware.

## Development checks

Run a syntax check without loading the model or dataset:

```bash
python -m compileall -q .
```

The included Makefile also provides `make smoke`, `make lint`, and `make format`. The smoke target imports the main modules and therefore requires the full runtime dependency set.

## License

This project is available under the [MIT License](LICENSE).

## Disclaimer

CranioDiff is intended for research and educational use. It is not a medical device and must not be used for diagnosis, treatment planning, or other clinical decisions without independent validation and appropriate regulatory approval.
