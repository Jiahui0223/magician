# Closed-loop evaluation

Seen2Map is evaluated in closed loop: at every step the planner chooses one of the legal candidate poses offered by the
simulator, the simulator renders the next observation, and surface coverage is measured with the official evaluator.
Entry points: [`evaluation/eval_outdoor_seen2map.sh`](../evaluation/eval_outdoor_seen2map.sh) and
[`evaluation/eval_indoor_seen2map.sh`](../evaluation/eval_indoor_seen2map.sh).

## Two environments, two processes

| Process | Environment | Role |
|---|---|---|
| Simulator / evaluator (parent) | `magician` (PyTorch3D) | renders observations, enforces legality, computes official coverage; the only process that reads ground truth |
| Planner (child) | `seen2map` | fuses the partial map from the observations, runs the model (K = 4 hypotheses, 10 Euler steps) and the D1 planner, returns the chosen candidate |

The simulator script starts the planner as a child process in the `seen2map` environment by itself; you only launch the
simulator with the `magician` Python.

## Benchmarks

| Benchmark | Episodes | Steps | Main-table split | Simulator entry |
|---|---|---|---|---|
| Macarons++ outdoor (MAGICIAN protocol) | 14 scenes × 5 official starts | 100 | **Unseen-6**: alhambra, neuschwanstein, eiffel, bridge, barts, sestino_museum (not used to train any method); All-14 in the supplementary | `experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/scripts/sim_out_d.py` |
| Matterport3D indoor | 22 floors × 2 starts | 150 | **HO-12**: 12 floors of 5 official *val* houses (never used for training or selection) | `experiments/cvpr_results/fig/experiments/mp3d_uav/scripts/sim_in_d.py` |

Planner settings used in the paper (frozen): D100 input fusion, S10 scoring, latent refresh every 10 steps, K = 4,
10 Euler steps, D1 two-step lookahead with λ = 0, the whole scene as planning region
(outdoor `experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/configs/d_config.yaml`, indoor
`experiments/cvpr_results/fig/experiments/mp3d_uav/configs/d_config_mp3d.yaml`; both checksum-protected).

## Running one episode

```bash
# outdoor: scene + official start index (0..4)
bash evaluation/eval_outdoor_seen2map.sh colosseum 0
# indoor: scan, level, start
bash evaluation/eval_indoor_seen2map.sh <scan> <level> <start>
```

Each episode writes its per-step records and coverage curve under the given output root. Outdoor coverage is replayed
with `experiments/cvpr_results/fig/experiments/closed_loop/scripts/t1_out_cov.py` (the official MAGICIAN coverage must
equal the stored curve).

## Resources

- Planner GPU memory is 2–7 GB on most scenes; **dunnottar** peaks at about 40 GB and needs a GPU of its own.
- At most one or two episodes per GPU; limit CPU threads (`OMP_NUM_THREADS`) when running several workers on one node.

## Tables and figures

All paper tables and figures are regenerated from the stored episode records (CPU only, a few minutes) by
`experiments/cvpr_results/fig/scripts/run_all.sh`. Metrics: AUC@20, AUC@100 (AUC@150 indoors) and Final coverage; paired
scene-bootstrap confidence intervals against MAGICIAN.

## Baselines

MAGICIAN, MACARONS, SCONE, FisherRF, Frontier and Random are run with the same simulators; their launch commands are
recorded in `experiments/cvpr_results/fig/experiments/closed_loop/MODEL_REGISTRY.yaml` and the EXP7 / EXP8 folders
under `experiments/cvpr_results/fig/experiments/`.
