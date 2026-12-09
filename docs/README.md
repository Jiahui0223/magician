# docs

| Document | Content |
|---|---|
| [data.md](data.md) | Datasets, derived data under `data/seen2map/`, leakage rule |
| [training.md](training.md) | Training setting of the paper model and how to run it |
| [evaluation.md](evaluation.md) | Closed-loop evaluation (Macarons++ outdoor, Matterport3D indoor), tables and figures |
| [checkpoints.md](checkpoints.md) | Weights needed to reproduce every table |
| [model/SEEN2MAP_ARCHITECTURE.md](model/SEEN2MAP_ARCHITECTURE.md) | Seen2Map (V3-T0 + D1 planner): architecture and full pipeline, with the actual code |
| [model/V3_T1_D1_ARCHITECTURE.md](model/V3_T1_D1_ARCHITECTURE.md) | The cross-attention variant V3-T1 (supplementary) |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Licenses of third-party components |
| [upstream/seen2scene_README.md](upstream/seen2scene_README.md) | Original README of the upstream Seen2Scene code |
| `tasks/` | Task books of the CVPR runs (`cvpr_overnight_experiment_plan.md`, `cvpr_mp3d_UAVScenes_PARALLEL_EXECUTION.md`) |

Environment setup is documented in [`env/README.md`](../env/README.md). Experiment-specific documentation lives next to
each experiment under `experiments/`.

Local only (excluded via `.git/info/exclude`, never pushed): `notes/` (personal planning notes and environment memos)
and `history/` (execution logs of past experiments).

## Moved files (2026-12-09)

Older documents under `experiments/` still refer to the previous names.

| Previous location | Current location |
|---|---|
| `README.md` (upstream Seen2Scene) | `docs/upstream/seen2scene_README.md` |
| `THIRD_PARTY_NOTICES.md` | `docs/THIRD_PARTY_NOTICES.md` |
| `V3_T0_D1_MODEL_ARCHITECTURE.md` | `docs/model/SEEN2MAP_ARCHITECTURE.md` |
| `V3_T1_D1_MODEL_ARCHITECTURE.md` | `docs/model/V3_T1_D1_ARCHITECTURE.md` |
| `seen2scene/` (package) | `seen2map/` (`seen2scene` remains a symbolic link) |
| `work_dirs/<experiment>/…` data and caches | `data/seen2map/…` (old paths remain symbolic links; see `data/seen2map/manifest.json`) |
