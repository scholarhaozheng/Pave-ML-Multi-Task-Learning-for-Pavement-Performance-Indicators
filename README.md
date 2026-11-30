<h1 align="center">Pave-ML</h1>
<p align="center"><strong>Multi-task learning for pavement performance indicators</strong></p>
<h3 align="center"><a href="https://scholarhaozheng.github.io/Pave-ML-Multi-Task-Learning-for-Pavement-Performance-Indicators/">Project website</a></h3>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-377d6b?style=flat-square" alt="Python 3.11 or 3.12">
  <img src="https://img.shields.io/badge/TensorFlow-2.16-377d6b?style=flat-square" alt="TensorFlow 2.16">
  <img src="https://img.shields.io/badge/Targets-IRI%20%C2%B7%20RD%20%C2%B7%20PCI-286d78?style=flat-square" alt="Targets: IRI, RD and PCI">
</p>
<p align="center">
  <a href="#overview">Overview</a> · <a href="#quick-start">Quick start</a> · <a href="docs/DATA_FORMAT.md">Data format</a> · <a href="#evaluation-protocol">Evaluation</a> · <a href="#outputs">Outputs</a>
</p>

## Overview

Pave-ML learns from pavement histories to predict **International Roughness Index (IRI)**, **rut depth (RD)** and **Pavement Condition Index (PCI)**. A shared dense representation feeds task-specific convolutional and temporal branches, with LSTM, GRU or TCN configurations and optional residual connections selected during tuning.

<p align="center">
  <a href="docs/assets/banner.svg">
    <picture>
      <source media="(max-width: 640px)" srcset="docs/assets/banner-mobile.svg">
      <img src="docs/assets/banner.svg" alt="M1 trains shared and IRI layers; M2 transfers selected weights, freezes shared and IRI layers, and trains RD; M3 adds PCI and fine-tunes all layers. Solid blue modules are trainable; dashed gray modules are frozen." width="1200">
    </picture>
  </a>
</p>

1. **M1 · Pretrain:** learn the shared representation and IRI branch.
2. **M2 · Transfer:** train the RD branch while shared and IRI layers stay frozen.
3. **M3 · Fine-tune:** jointly update the shared representation and all three task branches.

## Quick start

Use **Python 3.11 or 3.12**. Create an environment from the repository root:

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` on Linux and macOS. Then install the CPU dependencies:

```bash
python -m pip install -r requirements_tensorflow_cpu.txt
```

For NVIDIA GPU execution on Linux or WSL2, use `requirements_tensorflow_gpu.txt` instead. See the [TensorFlow installation guide](https://www.tensorflow.org/install/pip) for supported hardware and system requirements.

Research datasets are not included in this repository. Place your own three **headerless, comma-separated** data files in `txt_csv/`:

```text
txt_csv/
├── cleaned_result_array_IRI.txt
├── cleaned_result_array_RD.txt
└── cleaned_result_array_IRI_RDI_with_PCI.txt
```

Prepare your datasets and a `group_map.csv` with columns `source,id,group`, covering every sequence ID. The mapping connects dataset-specific IDs to the same **physical road section**, including separate IDs used for discontinuous observation periods. See the [format guide](docs/DATA_FORMAT.md) and [example mapping with fictional IDs](examples/group_map.example.csv).

Use the [data preparation check](docs/DATA_FORMAT.md#check-prepared-inputs) to validate file schemas, group coverage and usable sequence windows before training.

Train the three stages in sequence:

```bash
python Multi-task-learning.py --data-dir txt_csv --group-map group_map.csv --output-dir runs
```

For a short execution check on your prepared data, reduce the search and training budgets:

```bash
python Multi-task-learning.py --data-dir txt_csv --group-map group_map.csv --output-dir runs --max-trials 1 --executions-per-trial 1 --tune-epochs 1 --train-epochs 1
```

<details>
<summary><strong>Training defaults and configuration</strong></summary>

| Option | Default | Meaning |
| :--- | ---: | :--- |
| `--seq-length` | `3` | Historical observations used to predict the next observation |
| `--seed` | `2022` | Group-split and training random seed |
| `--max-trials` | `40` | Maximum tuning trials per stage |
| `--executions-per-trial` | `3` | Training executions per trial |
| `--tune-epochs` | `30` | Maximum epochs per tuning execution |
| `--train-epochs` | `100` | Maximum epochs in the selected model's training run |
| `--patience` | `7` | Early-stopping patience |
| `--run-name` | timestamp | Name of the new directory inside `--output-dir` |

Run `python Multi-task-learning.py --help` for the full interface. Each invocation writes to a new run directory. Use a unique value for `--run-name`.

</details>

## Evaluation protocol

<p align="center">
  <a href="docs/assets/workflow.svg">
    <picture>
      <source media="(max-width: 640px)" srcset="docs/assets/workflow-mobile.svg">
      <img src="docs/assets/workflow.svg" alt="Map physical sections, split groups once, fit preprocessing on training rows, train and select M1–M3 using validation data, then evaluate selected models on held-out sections in the original target units." width="1200">
    </picture>
  </a>
</p>

**Data partition.** Physical road sections are assigned to approximately **70% training, 15% validation and 15% test**, with the same assignment used across all sources and stages. Sequence windows preserve chronological order within each ID. These fractions apply to section counts.

**Preprocessing.** Feature and IRI scalers are fitted on M1 training rows, the RD scaler on M2 training rows, and the PCI scaler on M3 training rows. All stages use these fitted transforms, including for validation and test data. Sequence IDs serve as grouping metadata.

**Model selection and metrics.** Tuning, early stopping and weight selection use validation data. The selected models are evaluated on the test set in the original target units. Reports include **RMSE, MAE, R² and MAPE**; MAPE uses nonzero observed targets and records their count.

Missing target labels are masked in training and evaluation. Missing historical target values use the fixed input sentinel `100` after scaling. The [data guide](docs/DATA_FORMAT.md) describes the input channels and validation rules.

## Outputs

Runs are stored under `runs/<timestamp>/`, or under the name supplied through `--run-name`:

- **Run record:** `config.json` stores arguments and settings; `run.log` captures console output.
- **Data preparation:** `split_manifest.json` records the physical-group partition; `preprocessing.joblib` stores the fitted transforms.
- **Stage configurations:** `M1_hyperparameters.json` through `M3_hyperparameters.json` contain the selected hyperparameters.
- **Training histories:** `M1_history.json` through `M3_history.json` record training and validation losses.
- **Models and search:** `checkpoints/` contains stage models and selected weights; `hyper_tuning/` stores tuning trials.
- **Evaluation:** `test_metrics.json` contains held-out metrics; `figures/` contains tuning summaries, loss curves, residuals and prediction plots.

Keep the fitted preprocessing state together with its models: transferred branches depend on the same feature and target scales.

## Tests

Run the data and training tests from the repository root:

```bash
python -m unittest discover -s tests -p test_data.py -v
python -m unittest discover -s tests -p test_training.py -v
```

The data tests check physical-section separation, sequence boundaries and preprocessing. The training tests check weight transfer, frozen layers, masking and evaluation, and use the TensorFlow environment above.

To exercise all three training stages using generated synthetic data:

```bash
python tests/smoke_training.py
```

The smoke test uses temporary files by default. Pass `--output-dir PATH` to retain its synthetic inputs and outputs.

## Repository map

```text
Multi-task-learning.py           Training, tuning and evaluation entry point
pave_ml/data.py                 Group-aware splitting and train-only preprocessing
requirements*.txt               Pinned direct dependencies and CPU/GPU entry points
docs/DATA_FORMAT.md              Input schema and section mapping
docs/index.html                 Project website
docs/assets/                    Model and evaluation diagrams
examples/group_map.example.csv  Fictional mapping example
tests/                          Data and training tests
```

**中文说明：** Pave-ML 通过 IRI 预训练、RD 迁移学习和三指标联合微调，预测路面 IRI、RD 与 PCI。运行时需提供三份观测数据及路段对应表；同一物理路段在各数据源中使用统一分组。数据格式见[说明文档](docs/DATA_FORMAT.md)。
