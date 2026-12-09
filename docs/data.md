# Data

Everything lives under `data/` (not tracked by git). The folder layout is summarised in [`data/README.md`](../data/README.md).

## Raw datasets

| Folder | Dataset | Used for | How to obtain |
|---|---|---|---|
| `data/mp3d` | Matterport3D | indoor training floors and the indoor benchmark | Official release, under the Matterport3D Terms of Use. Link the folder that holds `v1/scans` |
| `data/mp3d_magician` | Matterport3D in MAGICIAN's format | MAGICIAN / FisherRF baselines indoors | Converted with the MAGICIAN tools |
| `data/macaronspp` | Macarons++ | outdoor training scenes and the outdoor benchmark | Distributed with MAGICIAN (`data/Macarons++`, including `magician_lmdb`) |
| `data/uavscenes` | UAVScenes | UAV experiment (supplementary) | Official release, CC BY-NC-SA 4.0 |
| `data/3D-FRONT` | 3D-FRONT | upstream Seen2Scene code only | — |
| `data/macaronspp_belief/v1` | Macarons++ trajectories | upstream of the outdoor training data (`trajectories/`) | Built by the EXP4 Task 0 pipeline (`experiments/exp4_multiworld_belief/task0`) |

## Derived data: `data/seen2map/`

### `train/` — read by the trainer (`seen2map/v3/data.py`)

| Folder | Content |
|---|---|
| `views_d100/mp3d/<level>/<traj>.npz` | One shard per indoor trajectory. Per state `t` and candidate view: pose (`R`, `T`), the 7,296 scoring rays (64 × 114) with their input channels computed from the partial map at `t`, and the labels (first-hit depth `tstar`, `cls`, `nseg`, `b`, `cat`, …); the coarse 8³ encoder grids of each refresh block |
| `views_d100/macaronspp/<scene>/<traj>.npz` | The same for the outdoor trajectories (Train-6 scenes) |
| `tsdf4/{mp3d,outdoor}/<scene>/<traj>.npz` | The 4× partial-observation TSDF of every state (`blob_<i>` zlib-compressed, `meta` json), input of the VAE encoder; `claims/` holds the build claims |

`D100` means the partial map is fused from all valid depth pixels of each observation (the sparse variant `S10` uses a
10 % sample).

### `benchmark/` — read by the closed-loop evaluation

| Folder | Content | Side |
|---|---|---|
| `mp3d/cards/{scenes,geometry,sensor_equiv.json}` | evaluation floors: level box, floor height, grid parameters, frozen MAGICIAN sensor | planner + simulator |
| `mp3d/manifests/` | scene lists and start states | planner + simulator |
| `mp3d/splits_official/` | official Matterport3D split files | — |
| `mp3d/gt/mesh_cache/`, `mp3d/gt/coverage/` | ground-truth meshes and coverage grids of the evaluation floors | **simulator / evaluator only** |
| `macaronspp/pose_tables/<scene>.npz` | camera pose table of the official settings grid (index, R, T, centre) | planner |
| `macaronspp/protocol/` | evaluation windows, scene list, settings checksums | planner + simulator |
| `macaronspp/gt/gt_points/` | ground-truth surface points | **evaluator only** |
| `uav/scenes/` | UAVScenes tiles converted to the Macarons++ format | simulator |

### `source/` — used to rebuild `train/`

| Folder | Content |
|---|---|
| `source/mp3d/` | `scenes/` (training-floor cards), `manifests/traj_jobs.json` (trajectory jobs = the training / selection split), `traj/` (simulator records of every trajectory), `tstar/` (first-hit depth labels), `mesh_cache/` (training-floor meshes), `data_summary.json` |
| `source/macaronspp_v2/` | outdoor candidate views and first-hit depth labels of the Train-6 trajectories |

### `cache/` — shared experiment caches

`tsdf4_s10/` (S10 TSDF cache), `exp6_v3_ablation/`, `exp6_v5_labels/`, `exp3b_zup_meshes/`. They are only needed to
re-run the corresponding ablations.

## Leakage rule

The planner and the model must never read ground truth: `benchmark/*/gt/`, `source/`, `data/mp3d` and `data/macaronspp`
meshes are opened only by the simulator, the label builders and the evaluator. The planner-side guards in
`experiments/` enforce this on the paths they open.

## Rebuilding the training data

See [`training/build_data.md`](../training/build_data.md) for the order of the builders and their commands.

## Old locations

The derived data used to live inside `work_dirs/<experiment>/…`. Every old path is now a relative symbolic link to the
new location, so the experiment scripts (some of which are frozen or checksum-protected) keep working unchanged.
