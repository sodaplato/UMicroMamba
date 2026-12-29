# U-MicroMamba for MEGC-2019

This repository trains U-MicroMamba for three-class micro-expression recognition using precomputed optical flow. It implements composite leave-one-subject-out (LOSO) training on CASME II, SAMM and SMIC-HS.

**Partitioned–Panoramic Forward Scan (PPS)** captures regional motion cues and holistic facial context. **Uncertainty–Relation Reverse Scan (URS)** aligns the resulting sequences and modulates the edges of a directional relation graph with stochastic masks. The MEGC trainer uses multiclass cross-entropy plus multi-stage facial-component-aware contrastive loss (FCAL), weighted by `validator.gamma`. FCAL uses emotion labels. The training objective uses uniform sample weights.

## Installation

The reference environment uses Linux, Python 3.10, PyTorch 2.1.2 with CUDA 12.1 and an NVIDIA GPU. Install the CUDA toolkit with a matching `nvcc` and a compatible C++ compiler if the extensions need to build from source.

```bash
conda create -n umm-megc python=3.10 -y
conda activate umm-megc
python -m pip install "setuptools<81" wheel
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation causal-conv1d==1.1.3
python -m pip install --no-build-isolation mamba-ssm==1.0.1
python -c "import torch, selective_scan_cuda; print(torch.__version__, torch.cuda.is_available())"
```

The final command should print a CUDA-enabled PyTorch version and `True`. The model uses the compiled selective scan from Mamba. It can also use a compatible `selective_scan_cuda_core` installation.

## Data preparation

Obtain the annotations and precomputed optical flow separately. Use the following layout under `data/`, or set `MEGC_DATA_ROOT` to the directory containing the three subdirectories.

```text
data/
├── CASME2/
│   ├── CASME2-coding-updated.xlsx
│   └── Casme2uv_frames_secrets_of_OF.npy
├── SAMM/
│   ├── SAMM_Micro_FACS_Codes_v2.xlsx
│   └── Sammuv_frames_secrets_of_OF.npy
└── SMIC_all_cropped/
    ├── smic.xlsx
    └── Smicuv_frames_secrets_of_OF.npy
```

Each array must follow the original spreadsheet row order **before** MEGC filtering. The reference arrays have shape `[N, 3, 224, 224]` and dtype `float64`. The loader uses the SAMM header at row 14 and expects the SMIC spreadsheet to contain `subject`, `material`, `emotion`, `onset` and `offset`. Preserve subject IDs and the original capitalization of emotion labels. The loader in [meb/datasets.py](meb/datasets.py) applies the MEGC exclusions and maps labels to negative, positive and surprise.

| Component | Array rows | Retained samples | Subjects |
| --- | ---: | ---: | ---: |
| CASME II | 255 | 145 | 24 |
| SAMM | 159 | 133 | 28 |
| SMIC-HS | 164 | 164 | 16 |
| Composite | 578 | 442 | 68 |

Run these checks from the repository root. The data check verifies dimensions, cohort sizes and class order. Verify row correspondence when preparing the arrays.

```bash
bash train.sh --check-config
bash train.sh --check-data
```

## Training

Run all 68 leave-one-subject-out folds sequentially on one GPU.

```bash
bash train.sh
```

The launcher uses [configs/submit.yaml](configs/submit.yaml). Each fold starts from a fresh model and trains on the remaining subjects across all three datasets. The defaults use seed 2024, up to 150 epochs per fold, a batch size of 16, and Adam with a learning rate of 0.0001.

Set `experiment.test_dataset` to `casme2`, `samm` or `smic` to evaluate a single group of subjects. Set `experiment.test_subject` to a subject ID to run one fold. Leave both values at `null` for the full protocol. To use a separate YAML file, pass its path with `bash train.sh --config path/to/config.yaml`.

**Checkpoint selection.** The trainer evaluates the held-out subject after each epoch, saves the first checkpoint with the highest macro F1 and stops that fold when the score reaches 1.0. Using held-out labels for checkpoint selection can bias performance estimates upwards.

## Outputs

Each run creates a directory under `runs_megc/` containing the effective YAML configuration, per-subject checkpoints, cumulative `oof_predictions.npz` and a final `metrics.txt` with ACC, UF1 and UAR. The total aggregates the evaluated samples. A complete run covers 442 samples. Allow about 35 GiB for 68 checkpoints with the default settings.

To save console output and progress logs, run `bash train.sh >train.out 2>train.err`. For groups trained separately, use `python merge_megc.py --help` to combine disjoint predictions.

## Acknowledgements

The model builds on [Mamba](https://github.com/state-spaces/mamba), [VMamba](https://github.com/MzeroMiko/VMamba) and [LocalMamba](https://github.com/hunto/LocalMamba). The data loading and training utilities are adapted from the Micro-Expression Benchmark (MEB) framework.
