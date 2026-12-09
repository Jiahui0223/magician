# Seen2Map: Generative 3D Scene Priors for Active Mapping

> **Draft (2026-12-09) — not yet reviewed for release.** Paper link, project page, figures and citation are placeholders.

Seen2Map plans the next best view for active 3D reconstruction by imagining what is still unseen. At every step it
encodes the partial map observed so far, samples several plausible hypotheses of the hidden surfaces along the rays of
each candidate view with a generative scene prior, and chooses the view whose hypotheses promise the most new surface
coverage over a two-step lookahead.

- **Model.** A 3D convolutional VAE encodes the partial TSDF; per-ray features are sampled from the latent along the rays
  of every candidate view; a conditional rectified-flow U-Net generates K = 4 hypotheses of where each unknown ray first
  hits a surface (23.5 M parameters).
- **Planner (D1).** Each hypothesis is turned into the set of newly covered voxels; candidates are scored by the
  sample-mean coverage of a two-step lookahead, and the best one is executed.
- **Evaluation.** Closed loop on the Macarons++ outdoor benchmark (MAGICIAN protocol, 100 steps) and on Matterport3D
  indoor floors (150 steps).

[Paper (TODO)] · [Project page (TODO)] · [Supplementary (TODO)]

## Repository layout

| Path | Content |
|---|---|
| `seen2map/` | Python package. `seen2map/v3/` is the Seen2Map model and trainer, `seen2map/futureview/` the ray geometry and scoring utilities; the remaining sub-packages come from [Seen2Scene](https://github.com/quan-meng/seen2scene) (see [`seen2map/README.md`](seen2map/README.md)) |
| `training/` | Training entry point and instructions |
| `evaluation/` | Closed-loop evaluation entry points and instructions |
| `env/` | Environment files and one-command setup scripts |
| `data/` | Datasets and caches (not tracked; see [`data/README.md`](data/README.md)) |
| `docs/` | Documentation: data, training, evaluation, checkpoints, model architecture |
| `experiments/` | Research code of all experiments, including the planner, simulator wrappers and table / figure scripts |
| `tests/`, `assets/` | Unit tests and static assets |

> The package was renamed from `seen2scene` to `seen2map`. Until the imports are unified, `seen2scene` is a symbolic link
> to `seen2map`, and the code still imports `seen2scene.*`.

## Getting started

1. **Environment** — two conda environments: `seen2map` (model, training, planner) and `magician` (simulator and
   evaluator). See [`env/README.md`](env/README.md).
2. **Data** — Matterport3D, Macarons++ and the derived Seen2Map data. See [`docs/data.md`](docs/data.md).
3. **Checkpoints** — the paper model and the ablation / baseline weights. See [`docs/checkpoints.md`](docs/checkpoints.md).
4. **Training** — see [`docs/training.md`](docs/training.md) and `training/train_seen2map.sh`.
5. **Evaluation** — see [`docs/evaluation.md`](docs/evaluation.md) and `evaluation/eval_{outdoor,indoor}_seen2map.sh`.

## Citation

```bibtex
@inproceedings{seen2map2027,
  title     = {Seen2Map: Generative 3D Scene Priors for Active Mapping},
  author    = {TODO},
  booktitle = {TODO},
  year      = {2027}
}
```

## License and acknowledgements

Released under the [MIT License](LICENSE). Third-party components retain their respective licenses; see
[`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md).

Seen2Map builds on [Seen2Scene](https://github.com/quan-meng/seen2scene) (its original README is kept in
[`docs/upstream/seen2scene_README.md`](docs/upstream/seen2scene_README.md)). The outdoor simulator, evaluation protocol
and baseline weights come from [MAGICIAN](https://github.com/) and [MACARONS](https://github.com/) (links TODO). We thank
the creators of Matterport3D, Macarons++ and UAVScenes for making their data available.
