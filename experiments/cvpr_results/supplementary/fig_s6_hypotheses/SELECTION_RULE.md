# Fig. S6 selection rule (frozen 2026-11-20, written before any ranking was computed or any image was looked at)

Method record V3-T0-D1 (model V3-T0, `work_dirs/exp6_v3/task0_vae/checkpoints/final.pt`, sha256 7ed0ddd7...). No new inference:
every state comes from the existing fig4_scan.py / fig4_indoor_replay.py state files (executed next view only, K = 4 samples).

## 0. Pools and eligibility (unchanged from the main-paper Fig. 4 pipeline)

- **Outdoor pool** = the v7 pool of `fig4_v7.py`, restricted to the 6 unseen scenes
  alhambra, neuschwanstein (`work_dirs/cvpr_results/overnight_20261110/intermediates/fig4/`) and
  eiffel, bridge, barts, sestino_museum (`work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v7/states/`);
  5 official starts x t in {0, 10, 20, 30, 40, 50}; 180 states. Pool order = the `fig4_v7.pool()` order.
- **Indoor pool** (optional rows) = the HO-12 pool of `fig4_select.py --domain indoor`: first start per level, t in {10, ..., 50}; 60 states.
- **Eligible** = exactly `fig4_select.py --rule max_p90_inbox`: exactness guards true; not inside the mesh (sources 1-3 of fig4_select);
  UNKNOWN-ray share >= 0.20; GT hits on UNKNOWN rays >= 50 % inside the scene ROI box. Recomputed here and asserted equal to
  `fig/fig4/fig4_v7/ranking_v7.csv` (outdoor) and `manifests/fig4_selection_indoor_maxp90_inbox.csv` (indoor).
- **Hard exclusions** (applied before ranking, whatever the eligibility says):
  - starts whose camera begins inside the mesh: neuschwanstein s2 and s4, alhambra s2 (bannerman s1 / sofia s0 are not in the pool);
  - the states already shown in the main-paper Fig. 4 (`fig4_v7_final`): `outdoor_neuschwanstein_s3_t0`, `indoor_QUCTc6BB5sX_L1_S34_t40`
    (Colosseum s3 t0 is not an unseen scene).

## 1. Typical states (one per unseen scene; median disagreement)

- **Disagreement metric** = `flip_share_on_unknown` of fig4_select / fig4_scan: share of the UNKNOWN scoring rays (64 x 114) on which
  the 4 samples disagree on hit / no-hit (hit = finite decoded first hit within the sensor range).
- **Valid candidate** = eligible state that has at least one valid v6 zoom window (`fig4_v6.best_window` with GT_MIN = 0.30:
  21 x 38 cells, no GT hit of an unknown ray outside the ROI box, >= 30 % of the window's rays hit a real surface).
- Per scene: sort the valid candidates ascending by (flip share, pool order); N = number of valid candidates of that scene;
  pick nearest rank **ceil(0.5 N)** (the median rule (a) of fig4_select `median_p90`).
- Zoom window of a typical row = the v6 window (most disagreeing unknown rays among valid windows; ties smaller row, then column).

## 2. Failure states (2 over the 6 unseen scenes; phantom surfaces)

The pipeline has no phantom-surface metric, so it is defined here from the stored arrays of each state:

- unknown(r) = `cls[r] == 0`; gt(r) = `real_valid[r]` (GT surface within the 70-unit sensor range at sensor pixel (4r + 2, 4c + 2));
  hit_k(r) = `isfinite(t_dec[k, r])`.
- phantom_k(r) = unknown(r) AND hit_k(r) AND NOT gt(r)  (sample k draws a surface where the real view has none / sky).
- **phantom_area** = (1 / K) sum_k sum_r phantom_k(r) / 7,296 = mean share of the view's rays that a generation fills with a
  surface that does not exist (the coloured-in-generation, grey-in-GT area of the panels).
  Reported but not used for ranking: phantom_rate_given_empty = sum_k sum_r phantom_k / (K x #{unknown AND NOT gt}).
- Pool = all eligible outdoor states of section 0 (the v6 window condition is not required: it asks for real surface, the opposite
  of what a phantom failure shows), minus the hard exclusions and minus the 6 typical picks.
- Pick F1 = maximum phantom_area (ties: pool order); F2 = maximum phantom_area among states of a scene other than F1's.
- Zoom window of a failure row ("phantom window") = 21 x 38 window with no GT hit of an unknown ray outside the ROI box (v5 validity)
  that maximises sum_k phantom_k inside the window; ties smaller row, then column.

## 3. Optional indoor rows (2 HO-12 floors, same typical rule)

- Valid candidates = eligible indoor states with a valid v6 window, minus `indoor_QUCTc6BB5sX_L1_S34_t40`.
- I1 = nearest rank ceil(0.5 N) of all valid indoor candidates (ascending flip share, pool order);
  I2 = the rank nearest to ceil(0.5 N) whose level differs from I1's (lower rank first at equal distance; fig4_select's rule).
- Zoom window = the v6 window.

## 4. Rendering / figure

- Colour images: `fig4_v4_render.run_case` unchanged (all v4 guards C1 / A1-A4 asserted). An existing render of the same case in
  `fig4_v6/render/`, `fig4_v7/render/` or `fig4_v4/render/` may be reused (read-only); missing cases are rendered into
  `work_dirs/cvpr_results/supplementary/fig_s6/render/`. A case whose render fails a guard is dropped and replaced by the next
  candidate of the same rule (typical: nearest rank to the median, lower first; failure: next phantom_area), and this is logged.
- Panels and layout: `fig4_v5.panel_fns` + `fig4_v5_layouts.composite` (v5-3b, the main-paper Fig. 4 layout and colours).
- Nothing is chosen or swapped after looking at the images; any change to this rule would be logged below as a deviation.

## Deviation log
No deviation: the 10 states were picked by the rule above in a single run, before any image was rendered, and none was swapped afterwards.

Notes added after rendering (no change to the rule):
- Wording: "where the real view has none / sky" in section 2 means *no GT surface within the 70-unit sensor range*
  (`real_valid` false), which is the formal definition. For F2 (Neuschwanstein s0 t0), 99 % of the phantom ray-samples in the zoom window
  hit real terrain beyond the range (`cand_hit` of the render), not sky; for F1 (Manhattan Bridge s4 t10) 100 % are sky.
  Sensitivity only, not used: a sky-only variant (GT = no mesh hit at all) keeps F1 and would choose Alhambra s0 t10 as F2.
- Presentation (rendering only; data and windows unchanged): no red highlight is drawn. A pure-red outline of the GT-empty rays on
  the failure GT crops was tried, but on the bridge it only traced every cable. Colour-bar ticks use an adaptive interval: the main
  Fig. 4 used a fixed interval that left Barts with one tick. The row gap is 0.085 in instead of 0.045 in, because end tick labels of
  neighbouring colour bars collided. Row labels have two lines; the MP3D first lines are 6 pt so that they fit the row height.
