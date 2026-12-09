# Environments

Seen2Map uses two conda environments. The closed loop runs them as two processes: the simulator in `magician` starts
the planner in `seen2map` as a child process.

| Environment | Python / PyTorch | Used for | Setup |
|---|---|---|---|
| `seen2map` | 3.11 / 2.4.1, CUDA 12.0 (conda-forge) | the Seen2Map model, training, data building, the planner | `bash env/setup_seen2map.sh` |
| `magician` | 3.9 / 2.6.0+cu118 (pip), PyTorch3D 0.7.8 | the MAGICIAN / Macarons++ simulator, the Matterport3D simulator, official coverage evaluation, baselines | `bash env/setup_magician.sh` |

Both files pin the exact versions of the environments used for every run in the paper (`conda env export`, 2026-12-08).

## Requirements

- Linux x86-64 and conda ≥ 23.1. Tested on CentOS 7 (glibc 2.17), so newer distributions work as well.
- NVIDIA driver ≥ 525 (CUDA 12.0 for `seen2map`; the cu118 wheels of `magician` run on the same driver).
- A CUDA 11.8 toolkit (`nvcc`) is needed only while `setup_magician.sh` builds PyTorch3D.
- GPUs used in the paper: training on 4 × L40S (48 GB); closed-loop evaluation on P100, V100, A100 and L40S.

## Installation

```bash
bash env/setup_seen2map.sh          # creates "seen2map"; ENV_PREFIX=/path/to/env to install at a path
bash env/setup_magician.sh          # creates "magician"; load a CUDA 11.8 toolkit first
python env/check_env.py seen2map    # inside each environment: required imports + a small GPU test
python env/check_env.py magician
```

> Status (2026-12-09): `seen2map.yml` resolves with conda 23.1 (classic solver); a complete from-scratch run of the two
> setup scripts has not been tested yet. The paper results were produced in the environments these files were exported from.

### What to change for your GPU

| Setting | Where | Value |
|---|---|---|
| `TORCH_CUDA_ARCH_LIST` | `setup_magician.sh` (PyTorch3D build), `install_*.sh` | compute capability: P100 `6.0`, V100 `7.0`, A100 `8.0`, L40S `8.9`, H100 `9.0`. Defaults: `6.0;7.0;8.0;8.9` in `setup_magician.sh`, `7.0;7.5;8.0;8.6+PTX` in `install_*.sh` |
| `MAX_JOBS` | all builds | lower it (e.g. `4`) if compilation runs out of memory |
| Number of GPUs | `training/train_seen2map.sh` (`NGPU`) | the paper used 4 GPUs. The global batch (64 views) is fixed by the configuration and split across GPUs, so fewer GPUs need more memory per GPU |
| GPU memory | evaluation | the planner needs 2–7 GB per episode on most scenes; dunnottar peaks at ~40 GB |

## Optional: CUDA extensions of the upstream Seen2Scene code

`WITH_UPSTREAM=1 bash env/setup_seen2map.sh` additionally builds fVDB 0.2.1 (with the multi-GPU fix in
`patches/fvdb_v0.2.1_multi_gpu.patch`), TorchSparse 2.1.0, FlashAttention 2.7.4 and VDBFusion 0.1.6
(`install_*.sh`). Only the upstream code in `seen2map/{models,tools,data}` imports them. The Seen2Map model, trainer
and planner need only `torch`, `numpy`, `scipy` and `pyyaml`; this was checked by tracing the imports of the trainer,
the data loader and both planners.

## MAGICIAN code

The outdoor simulator imports the MAGICIAN code (`macarons`) and reads Macarons++ in MAGICIAN's layout. The locations
are configured in `experiments/exp3b_macaronspp_transfer/exp3b_paths.py` and can be overridden with environment
variables of the same name (`MAGICIAN_ROOT`, `MAGICIAN_CLEAN_ROOT`, `MACARONS_PLUSPLUS_ROOT`, `MAGICIAN_PYTHON`). The
paper runs used the MAGICIAN code at commit `9521d69`.

## Paths of the environments

The research code under `experiments/` still records the absolute locations of both environments, for example
`SEEN2SCENE_PYTHON` / `SEEN2SCENE_PREFIX` in `experiments/exp3b_macaronspp_transfer/m_t6_common.py`, which tells the
simulator where to find the planner's Python. When you install the environments elsewhere, adjust these constants.
Making them configurable is planned together with unifying the package name.

## Upstream files

`upstream/sg.yml` and `upstream/sg_centos7.yml` are the original environment files of the Seen2Scene code from which
`seen2map` was created; they are kept for reference.
