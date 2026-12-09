# seen2map (Python package)

> The package directory was renamed from `seen2scene/` to `seen2map/` on 2026-12-09. The code inside is unchanged and
> still imports itself as `seen2scene.*`; the repository root keeps a symbolic link `seen2scene -> seen2map`, so both
> names resolve to this directory. Use one name per process (the code uses `seen2scene`): importing both would load
> every module twice. Unifying the imports to `seen2map` is planned as a separate step.

## Map

| Sub-package | Origin | Content | Used by the paper |
|---|---|---|---|
| `v3/` | Seen2Map | **The Seen2Map model** (V3): `vae.py` (3D convolutional VAE over the 4× partial TSDF), `model.py` (VAE encoder → latent ray encoder → 2D rectified-flow U-Net), `flow_unet.py`, `cross_attention.py` (optional, V3-T1 only), `losses.py`, `partial_tsdf.py` (state-aware aggregation of the fused partial map), `data.py` (training shards), `trainer.py` (training loop, `--arm t0` = paper model), `predictor.py` (planner-side inference), `eval_dev.py` (selection metrics), `xa/` (attention ablations) | yes: model, training, inference |
| `futureview/` | Seen2Map | Candidate-view geometry shared by all model versions: `rays.py` (rays of the frozen sensor), `geometry.py` (projection of the partial map onto candidate rays, label encoding / decoding), `scoring.py` (coverage scores), `model.py` / `predictor.py` (the V2 predecessor, whose U-Net layers V3 reuses); `v5*` / `v52*` are later, unpublished variants | yes: rays, geometry, scoring, U-Net layers |
| `belief/` | Seen2Map (earlier experiment EXP4) | multi-world belief prototypes | no |
| `active/` | Seen2Map (earlier experiments EXP1–3) | first active-mapping prototypes (camera, fusion, frontier, ray casting) | no |
| `models/`, `tools/`, `configs/`, `dataset/`, `data/`, `eval/`, `main.py` | [Seen2Scene](https://github.com/quan-meng/seen2scene) (upstream) | sparse-transformer scene completion, its training / inference code, data export and evaluation | no |

The D1 planner, the simulator wrappers and the closed-loop evaluation are still in `experiments/` (most of those files
are frozen or checksum-protected); the entry points are in `evaluation/`.
