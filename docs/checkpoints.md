# Checkpoints

All weights needed to reproduce the paper are collected in `work_dirs/checkpoints/` (not tracked by git; release
location TODO).

| Used for | File (in `work_dirs/checkpoints/`) | sha256 (first 16) | Parameters |
|---|---|---|---|
| **Seen2Map** — Tables 1–3, Table 4 *Both*, Table 5 *Ours* / *Single sample* / *Mean* rows, all figures | `seen2map.pt` | `7ed0ddd72bb91d1e` | 23,539,622 (22,954,434 at inference) |
| Table 4 *Latent context only* | `paper/table4_latent_only.pt` | `9d4cb70cc599acf3` | 23,533,286 |
| Table 4 *Ray geometry only* | `paper/table4_explicit_only.pt` | `24f4b38d5f351bde` | 23,441,894 |
| Table 5 *Deterministic* | `paper/table5_deterministic_d0.pt` | `aeefe098e86517a1` | 23,539,622 |
| Supplementary: cross-attention variant (V3-T1) | `paper/v3_t1_xattn.pt` | `639c9d3ae3f3c069` | 23,730,986 |
| Baselines MAGICIAN, MACARONS, SCONE (official weights) | `baselines/magician_official_e697009/` | see its `MANIFEST.json` | — |

- All Seen2Map checkpoints are EMA weights (decay 0.999) chosen by the frozen selection rule described in
  [training.md](training.md).
- MAGICIAN and MACARONS use `macarons/trained_macarons.pth` (after `pretrained_macarons.pth`); SCONE uses
  `scone/occupancy/pretrained_scone_occ.pth` and `scone/coverage_gain/pretrained_scone_vis.pth`, all as released with
  the official MAGICIAN code.
- FisherRF, Frontier and Random have no learned weights.

The evaluation scripts load the checkpoint given with `--v3-ckpt` and check its sha256 where the frozen configuration
requires it.
