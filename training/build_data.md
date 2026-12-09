# Rebuilding the training data

The training data under `data/seen2map/train/` is provided. This page lists how it was built, in order, for anyone
who wants to rebuild it from the raw datasets. The builders are frozen research scripts in `experiments/`. They still
write to their original `work_dirs/…` paths, which are symbolic links into `data/seen2map/`, so the outputs land in the
layout described in [`docs/data.md`](../docs/data.md).

Environments: `magician` for everything that renders or reads ground-truth meshes (label side), `seen2map` for
everything the planner would also see. `<i> <n>` = worker index and number of workers (workers claim jobs, so several
can run in parallel on different GPUs).

## Indoor (Matterport3D)

| # | Step | Command (from the repository root) | Output |
|---|---|---|---|
| 1 | training / selection floors, scene cards, trajectory jobs | `magician: python experiments/exp5_future_view/task2/scripts/t21_levels.py` | `source/mp3d/{scenes,mesh_cache,manifests/traj_jobs.json}` |
| 2 | simulator trajectories (150 moves; random-unvisited and GT-greedy policies) | `magician: python experiments/exp5_future_view/task2/scripts/t21_traj.py <i> <n>` | `source/mp3d/traj` |
| 3 | first-hit labels of every candidate view | `magician: python experiments/exp5_future_view/task2/scripts/t21_labels.py <i> <n>` | `source/mp3d/tstar` |
| 4 | view shards with D100 fusion | `seen2map: python experiments/exp5_future_view/task3_full_depth_p1/e2_pilot/scripts/e2_build.py mp3d <i> <n>` | `train/views_d100/mp3d` |

## Outdoor (Macarons++, Train-6 scenes)

| # | Step | Command | Output |
|---|---|---|---|
| 0 | trajectories (provided in `data/macaronspp_belief/v1/trajectories`) | EXP4 Task 0 pipeline, `experiments/exp4_multiworld_belief/task0` | — |
| 1 | first-hit labels | `magician: python experiments/exp5_future_view/task1/scripts/t11_labels.py run --scene <scene> --trajs <t1,t2,…> --out …` (the exact per-GPU driver used: `data/seen2map/source/macaronspp_v2/run_labels.sh`) | `source/macaronspp_v2/tstar` |
| 2 | sparse view shards (reference for the D100 check) | `seen2map: python experiments/exp5_future_view/task1/scripts/t11_build.py --scene <scene> --trajs <t1,t2,…>` (driver: `…/macaronspp_v2/run_build.sh`) | `source/macaronspp_v2/views` |
| 3 | view shards with D100 fusion | `seen2map: python experiments/exp5_future_view/task3_full_depth_p1/e2_pilot/scripts/e2_build.py out <scene> [<scene> …]` | `train/views_d100/macaronspp` |

## Partial-TSDF cache (both domains)

| # | Step | Command | Output |
|---|---|---|---|
| 5 | 4× partial TSDF of every state; stops if the replayed fusion differs from the shard's stored grid | `seen2map: python experiments/exp6_v3/shared/build_tsdf_cache.py mp3d\|outdoor <i> <n>` | `train/tsdf4/{mp3d,outdoor}` |

Ground truth enters only through the labels (steps 3 and 1), which are computed on the training and selection floors
and the Train-6 scenes. No evaluation floor or evaluation scene is used.
