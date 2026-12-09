# data/

All datasets and caches used by Seen2Map live under `data/`. Nothing in this folder is tracked by git except this file
(see `.gitignore`). How each item is built and used is described in [`docs/data.md`](../docs/data.md).

## Layout

```
data/
├── mp3d/                 # Matterport3D (official release; obtain it under the Matterport3D Terms of Use)   — link
├── mp3d_magician/        # Matterport3D scenes in MAGICIAN's format (used by the MAGICIAN/FisherRF baselines) — link
├── macaronspp/           # Macarons++ outdoor benchmark (as distributed with MAGICIAN)                          — link
├── uavscenes/            # UAVScenes raw download (CC BY-NC-SA 4.0), used for the UAV experiment
├── 3D-FRONT/             # 3D-FRONT, used only by the upstream Seen2Scene code
├── macaronspp_belief/    # Macarons++ trajectories (v1); upstream of the outdoor training data
└── seen2map/             # everything we derive from the raw data
    ├── train/            # read by the trainer
    │   ├── views_d100/mp3d/          indoor candidate-view shards (pose, 7,296 rays, input channels, first-hit labels)
    │   ├── views_d100/macaronspp/    outdoor candidate-view shards (same format)
    │   └── tsdf4/{mp3d,outdoor}/     partial-observation TSDF per state (encoder input)
    ├── benchmark/        # read by the closed-loop evaluation
    │   ├── mp3d/cards/               evaluation floors: level boxes, geometry summaries, sensor configuration
    │   ├── mp3d/manifests/           scene lists and start states
    │   ├── mp3d/splits_official/     official Matterport3D split files
    │   ├── mp3d/gt/{mesh_cache,coverage}/   ground truth — simulator / evaluator side only
    │   ├── macaronspp/pose_tables/   per-scene camera pose tables (read by the planner)
    │   ├── macaronspp/protocol/      evaluation protocol (windows, scene list, settings checksums)
    │   ├── macaronspp/gt/gt_points/  ground-truth surface points — evaluator side only
    │   └── uav/scenes/               UAVScenes tiles converted to the Macarons++ format
    ├── source/           # intermediate data used to rebuild train/
    │   ├── mp3d/                     indoor trajectories, first-hit depth (tstar), training-floor meshes, splits
    │   └── macaronspp_v2/            outdoor candidate views and first-hit depth
    └── cache/            # shared experiment caches (ablations), kept for reproducibility
```

`mp3d`, `mp3d_magician` and `macaronspp` are symbolic links to wherever the raw datasets are stored; point them at your
own copies:

```bash
ln -s /path/to/matterport3d   data/mp3d
ln -s /path/to/mp3d_magician  data/mp3d_magician
ln -s /path/to/Macarons++     data/macaronspp
```

Ground truth under `benchmark/*/gt/` and everything under `source/` must only be read by the simulator and the
evaluator, never by the planner.
