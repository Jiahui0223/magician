# Training

The Seen2Map model (paper model = "V3-T0") is trained from scratch with the shared V3 trainer
`seen2map/v3/trainer.py --arm t0`. Entry point: [`training/train_seen2map.sh`](../training/train_seen2map.sh).

## Setting used in the paper

| Item | Value |
|---|---|
| Data | `data/seen2map/train/views_d100/{mp3d,macaronspp}` + `data/seen2map/train/tsdf4` (indoor and outdoor, mixed) |
| Split | indoor: the train / selection jobs of `data/seen2map/source/mp3d/manifests/traj_jobs.json`; outdoor: the Train-6 Macarons++ scenes. No evaluation scene is used for training or model selection |
| Configuration | `experiments/exp6_v3/configs/train_v3.json` (frozen) + `model_v3.json` with `xattn.enabled = false` |
| Optimisation | 40,000 steps, AdamW (lr 1e-4, betas 0.9/0.99, weight decay 0.01), 1,000 warm-up steps then cosine, grad clip 1.0, bf16, EMA 0.999, seed 0 |
| Batch | 64 candidate views per step (32 indoor + 32 outdoor), 8 states per batch |
| Loss | `L = L_FM + L_recon + 0.02 · KL` (KL warm-up over 5,000 steps) |
| Hardware | 4 × NVIDIA L40S (48 GB), `torchrun --nproc_per_node 4`; about 16 h |
| Checkpoints | every 1,000 steps; evaluation every 5,000 steps on held-out selection states |
| Model selection | `experiments/exp6_v3/shared/select_final.py t0`: the EMA checkpoint with the lowest normalised energy score on the indoor selection set and the outdoor S-c trajectories (steps ≥ 5,000) is published as `checkpoints/final.pt`; in the paper run this is the EMA at step 40,000 |

The released weights are `work_dirs/checkpoints/seen2map.pt` (sha256 `7ed0ddd7…`); see [checkpoints.md](checkpoints.md).

## Running

```bash
# full run on 4 GPUs of one node
bash training/train_seen2map.sh

# pipeline check: a few steps, finite loss (any single GPU)
NGPU=1 SMOKE=short bash training/train_seen2map.sh
```

The trainer reads `CFG_DIR = experiments/exp6_v3/configs` (hard-coded); run it from the repository root with the
repository root on `PYTHONPATH`. GPU-dependent settings (number of GPUs, threads, memory) are commented in the script.

## Ablation models

| Model | How it was trained |
|---|---|
| Table 4 latent-only / ray-geometry-only | `experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/train_t4.sh` (same configuration, conditioning branch removed) |
| Table 5 deterministic (D0) | `experiments/exp6_v3/ablation_study/experiment_G_generative_vs_deterministic` (same configuration, regression head) |
| V3-T1 (cross-attention variant, supplementary) | `seen2map/v3/trainer.py --arm t1` |

## Training data

The training shards are provided under `data/seen2map/train/`. To rebuild them from the raw datasets, see
[`training/build_data.md`](../training/build_data.md).
