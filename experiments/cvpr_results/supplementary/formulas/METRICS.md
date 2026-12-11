# Evaluation metrics of the Seen2Map paper — definitions as implemented

Written 2026-11-20 from the code (read-only audit). LaTeX section: `metrics_section.tex`.
Every definition cites the implementing `file:line` (repository-relative; `MAGICIAN_clean/` = `/bsuscratch/jiahuizhang/projects/occupancy/MAGICIAN_clean_9521d69/`, the frozen MAGICIAN worktree the simulator imports).

Protocol documents checked:
- `experiments/exp6_v3/ablation_study/experiment_G_generative_vs_deterministic/reports/G2_PROTOCOL.md`: sha256 `83dd7436f00e4b262a1ffb603a4451ad66267c2669332bbfa8c271b0f8b25fea` (re-computed 2026-11-20; equals `reports/G2_PROTOCOL.sha256`).
- `.../reports/G3_PROTOCOL.md` (source of the Table 5 fixed-state rows): sha256 `34f5002b25c78868380f835747f66744f153f2abba721d095b54cb5f09da7303` (re-computed; equals `reports/G3_PROTOCOL.sha256`).

## 0. Units
| Quantity | Definition | Source |
|---|---|---|
| Runtime unit | simulator unit. Macarons++: MAGICIAN scene units (OBJ × 10, not metres). MP3D: 7 × metres | `experiments/exp6_v3/CVPR_MODEL_AUDIT.md:356`, `experiments/exp5_future_view/task0/scripts/mp3d_sim.py:31` |
| Model unit | runtime unit / k_M (per-scene scale); fine voxel VS = 0.011 model units | `experiments/exp6_v3/CVPR_MODEL_AUDIT.md:357`, `seen2scene/futureview/geometry.py:15` |
| Ray march step | h = VS / 2; one UNKNOWN sample = 0.5 voxel of arclength | `seen2scene/futureview/geometry.py:17` |

## 1. Coverage curve C_t

### 1.1 Outdoor (Macarons++): official MAGICIAN coverage, t = 0..100
At step t the simulator renders perfect depth. Valid pixels: mask ∧ depth < 70. A seeded random 10 % of them (`gathering_factor × 2`, gathering_factor = 0.05) is back-projected to points S_t (`experiments/exp3b_macaronspp_transfer/m_t6_sim.py:79-97`, `MAGICIAN_clean/configs/macarons/macarons_default_training_config.json:52`).
S_t is added to the covered-scene store R with `fill_cells` (`m_t6_sim.py:98`): points inside the scene box go to grid cells; inside a cell a point is kept only if it is farther than the cell resolution (0.05 × 10 = 0.5) from the stored points, and the cell then keeps a random subset of at most 1,000 points (`MAGICIAN_clean/macarons/utility/macarons_utils.py:4670-4697`, `:4855-4865`; capacity `MAGICIAN_clean/configs/macarons/macarons_default_training_config.json:63`; resolution `MAGICIAN_clean/macarons/testers/magician_planning.py:315-321`). Stored points can therefore be replaced, and C_t may decrease.
The GT points G (100,000 surface samples, `macarons_default_training_config.json:67`, `magician_planning.py:330-336`) live in the same cells. With ε = 2 × 0.05 × 10 = 1.0 runtime unit (`m_t6_sim.py:72`, `experiments/exp3b_macaronspp_transfer/m_magician_replay.py:51`) and the scene's visibility ratio ρ_s from `settings.json` (`m_t6_sim.py:73`):

C_t = (1 / ρ_s) · (1 / |G|) · Σ_cells c Σ_{g ∈ G_c} 1[ min_{p ∈ R_{t,c}} ‖g − p‖₂ < ε ]

(`MAGICIAN_clean/macarons/utility/macarons_utils.py:5190-5215`; division by ρ_s at `m_t6_sim.py:99-100`). A GT point is compared only with stored points of its own cell. C_0 is the coverage after the start observation. Every curve is replayed with the same seeds and must equal the stored curve bitwise (`experiments/exp5_future_view/task2/scripts/t25_out_cov.py:57-71`).

### 1.2 Indoor (MP3D-150): C_obs, t = 0..150
G: 300,000 points sampled on the mesh faces whose centroid lies in the floor box, area-weighted and seeded (`experiments/exp5_future_view/task0/scripts/mp3d_sim.py:281`, `:300-310`).
V ⊆ G: the points within ε of a depth point observed (all valid pixels) from any reference station pose of the floor (every panorama site × 3 elevations × 8 azimuths). V is computed once per floor and is the same for every method (`mp3d_sim.py:284-285`, `:311-319`).
ε = 0.08 model units = 0.08 k runtime units (`mp3d_sim.py:280`, `:294`). S_s is the simulator's 10 % sample of step s (`mp3d_sim.py:234-248`).

C_t = |{ g ∈ V : ∃ s ≤ t, ∃ p ∈ S_s, ‖g − p‖₂ < ε }| / |V|

(`mp3d_sim.py:327-339`; strict `<` from `cKDTree.query(distance_upper_bound = ε)`). The curve is monotone. It is replayed from the stored sample points to within 1e-12 (`experiments/cvpr_results/fig/experiments/mp3d_uav/scripts/collect_mp3d150.py:4-6`).

## 2. Curve metrics
| Metric | Definition | Source |
|---|---|---|
| AUC@T | (1/T) · trapz(C_0..C_T, dx = 1) = (1/T) Σ_{t=0}^{T−1} (C_t + C_{t+1}) / 2 | `experiments/cvpr_results/fig/scripts/cvpr_lib.py:100-102`, `experiments/cvpr_results/fig/experiments/mp3d_uav/scripts/collect_mp3d150.py:40`, `experiments/cvpr_results/fig/experiments/closed_loop/PROTOCOL.md:60` |
| Cov@T | C_T | `cvpr_lib.py:105-106`, `collect_mp3d150.py:41` |
| Final | C_100 outdoor (= Cov@100); C_150 indoor | `cvpr_lib.py:109-112`, `collect_mp3d150.py:42` |
| AUC@a–b (Table 5 v2 only) | trapz(C_a..C_b, dx = 1) / (b − a) | `experiments/cvpr_results/fig/scripts/make_table5_v2.py:60-61` |

MAGICIAN's own `evaluation_lmdb.py` uses the unnormalised trapz(C[0..99]); it is not used (`PROTOCOL.md:63`). Metrics are computed per episode and then averaged. They are never computed on an averaged curve.

## 3. Aggregation (scene-equal)
- Outdoor: m_s = (1/5) Σ_{k=0}^{4} m(C^{(s,k)}) over the 5 official starts. A scene counts only if all 5 starts are complete. Group value M = (1/|S|) Σ_{s∈S} m_s with equal weight per scene (`cvpr_lib.py:195-207`, `cvpr_lib.py:8-9`, `PROTOCOL.md:66-72`).
- Indoor: floor value = mean over its 2 starts. Group value = floor-equal mean over complete floors (`collect_mp3d150.py:12`, `:163-164`, `:175-179`).
- Groups: All-14, Unseen-6 = {alhambra, neuschwanstein, eiffel, bridge, barts, sestino_museum} (`make_table5_v2.py:42`); MP3D ALL-22 / HO-12 / VALSEL-10 (`collect_mp3d150.py:166-167`).

## 4. Bootstrap confidence intervals
- **Single method**: values v_s, one per scene. For b = 1..10,000, draw |S| scene indices uniformly with replacement (`numpy.random.default_rng(0).integers`) and take the mean. The CI is the 2.5 / 97.5 percentiles (`cvpr_lib.py:210-216`).
- **Scene-paired difference (A − B)**: d_s = m_s^A − m_s^B on the same 5 official starts (the scene mean of per-start differences). The point estimate is mean_s d_s. The bootstrap resamples scenes, never individual starts or episodes, with the same procedure as above. Wins / losses = #{d_s > 0} / #{d_s < 0} (`cvpr_lib.py:219-224`, `PROTOCOL.md:74`, `FROZEN_CONFIG.yaml:38-40`). Indoor: identical with floors as the unit (`collect_mp3d150.py:105-110`, `:181-189`). "Significant" means the CI excludes 0 (`PROTOCOL.md:75`).
- **Prediction metrics, Table 5 (cluster = trajectory)**: per trajectory c, sums num_c and den_c. Each of 10,000 draws (seed 0) picks C trajectories with replacement, with multiplicities W_c. The statistic is Σ W_c num_c / Σ W_c den_c. The paired difference (row − Ours) uses the same draw for both rows; percentile 95 % CI (`make_table5_v2.py:101-123`).
- **Prediction metrics, Table 4 (cluster = scene, primary; trajectory, secondary)**: per-state differences d_i. The statistic is Σ_{c∈draw} tot_c / Σ_{c∈draw} cnt_c, with 10,000 draws and seed 0 (`np.quantile` 2.5 / 97.5) (`experiments/exp6_v3/ablation_study/experiment_CT_continued_training/scripts/ct_analyze.py:38-50`, `experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/make_table4_v5.py:85-91`).

## 5. Prediction-quality metrics (Table 5, Experiment G2 / G3, Table 4)

### 5.1 Rays, labels and the arclength coordinate
- **Rays**: each candidate view has R = 64 × 114 = 7,296 rays (`seen2scene/futureview/rays.py:11-16`). A ray is marched from scene-grid entry t_min to t_max = min(exit, t_cap), with t_cap = 70 / (dz · k_M), i.e. the sensor range of 70 runtime units in z-depth (`seen2scene/futureview/geometry.py:36-42`, `seen2scene/futureview/rays.py:58-81`).
- **UNKNOWN samples**: march samples whose voxel is in the grid and the domain, has P1 state UNKNOWN, and lies before the first observed surface t_known. n_u = their count; lu = 0.5 n_u voxels (`geometry.py:50-63`, `G2_PROTOCOL.md:29-30`).
- **Truth**: t* is the first GT-mesh intersection, set to ∞ beyond t_cap (`experiments/exp6_v3/ablation_study/experiment_G_generative_vs_deterministic/scripts/g3_fixed.py:113-115`). Labels use the training rule (`geometry.py:101-166`): HIT if an UNKNOWN sample lies within one voxel of t*, giving b = +1. NOHIT (t* = ∞ or > t_max) and KNOWN (t* ≥ t_known − VS) give b = −1. BLOCKED, NEAR (z < 0.5) and infeasible rays give b = 0.
- **Labelled ray set** of view v: L_v = { r : n_u(r) > 0 ∧ b(r) ≠ 0 } (`g3_fixed.py:119`, `seen2scene/v3/data.py:168`, `G2_PROTOCOL.md:27`).
- **Hypothesis k**: decoded first hit t̂_k and hit flag h_k = (b̂_k > 0) ∧ (ŷ_k < 1) ∧ (n_u > 0) (`geometry.py:194-217`).
- **Arclength coordinate (Table 5 / G3 pool)**: ℓ(t) = 0.5 · #{UNKNOWN samples j : t_j ≤ t} (`g3_fixed.py:52-62`).
  - Prediction: x_k(r) = ℓ(t̂_k) if h_k, else lu.
  - Truth: y(r) = ℓ(t*) if b = +1, else lu (`g3_fixed.py:121-132`).
  - "No hit" is encoded as the whole unknown arclength lu, for prediction and truth alike. Values lie in [0, lu].
  - Unit: fine voxels (1 = 0.011 model units = 0.011 k_M runtime units).
- **Arclength, validation sets (training selection, G2 VALSEL-in / S-c-out)**: x_k = s_k · lu with s_k = clamp((ŷ_k + 1)/2, 0, 1) on hits and s_k = 1 otherwise; y = s* · lu (`seen2scene/v3/eval_dev.py:84-91`, `G2_PROTOCOL.md:31-32`). Here lu is taken from the shard's fp16 ratio, so lu = min(0.5 n_u, t_cap / VS) (`seen2scene/v3/data.py:172`, `geometry.py:176`).

### 5.2 Energy score (Table 5, G2 item 1, checkpoint selection)
Per view v with n_v = |L_v| ≥ 1 and K samples, define ‖a‖_v = sqrt( (1/n_v) Σ_{r∈L_v} a(r)² ), i.e. the Euclidean norm divided by √n_v. Then

ES_v = (1/K) Σ_k ‖x_k − y‖_v − 1/(2K(K−1)) Σ_{k≠k'} ‖x_k − x_{k'}‖_v,  with ES_v = ‖x_1 − y‖_v for K = 1.

This is the fair (unbiased) energy-score estimator with an RMS norm over the labelled unknown rays of the view (`g3_fixed.py:75-81`, `eval_dev.py:93-101`, `experiments/exp6_v3/ablation_study/experiment_G_generative_vs_deterministic/scripts/g2_prob.py:63-71`, `G2_PROTOCOL.md:36`). The reported value is Σ_v ES_v / #views over all first-layer legal candidate views with n_v ≥ 1, pooled over states (`g3_fixed.py:135-138`, `make_table5_v2.py:115-120`). Ours uses K = 4 (noise maps 0–3); single-map rows use K = 1.

### 5.3 CRPS (Table 5 v3, G2)
Per labelled ray: CRPS(r) = (1/K) Σ_k |x_k − y| − 1/(2K(K−1)) Σ_{k≠k'} |x_k − x_{k'}|. The code evaluates the pair term from the sorted samples as Σ_i (2i − K − 1) x_(i) / (K(K−1)); for K = 1 it is |x − y|. The reported value is the ray-pooled mean Σ_r CRPS(r) / Σ_v n_v (`g3_fixed.py:65-72`, `:137`, `make_table5_v2.py:115`, `G2_PROTOCOL.md:37`).

### 5.4 Brier score and hit ratio
p(r) = (1/K) Σ_k h_k(r). Brier = Σ_{r∈L} (p(r) − 1[b(r) = +1])² / |L|, pooled over all labelled rays (`g3_fixed.py:139-140`, `eval_dev.py:86`, `:102`, `G2_PROTOCOL.md:39-43`). Hit ratio = Σ_{r∈L} p(r) / Σ_{r∈L} 1[b = +1] (`eval_dev.py:104-105`, `:116`).

### 5.5 Precision, recall, hit F1
- **G3 tables (pooled)**: TP = (1/K) Σ_k Σ_{r∈L} h_k 1[b = +1] and Ĥ = (1/K) Σ_k Σ_{r∈L} h_k. Precision = TP / Ĥ; recall = TP / #{r ∈ L : b = +1} (`g3_fixed.py:141`, `experiments/exp6_v3/ablation_study/experiment_G_generative_vs_deterministic/scripts/g3_analyze_fixed.py:21`).
- **Table 4 hit F1 (per state)**: for state σ, pool its candidate views and the K samples:
  - TP_σ = Σ h_k 1[HIT], FP_σ = Σ h_k 1[¬HIT], FN_σ = Σ (1 − h_k) 1[HIT], summed over r ∈ L.
  - P = TP/(TP + FP), R = TP/(TP + FN), F1_σ = 2PR/(P + R); undefined if P or R is 0 or undefined.
  - The reported value is the mean over the states where every compared row is defined, × 100 % (`experiments/exp6_v3/ablation_study/experiment_CT_continued_training/scripts/ct_fixed.py:50-66`, `ct_analyze.py:66-70`, `make_table4_v5.py:33-41`, `:76-78`).

### 5.6 Depth error
- **Table 4 (relative, %)**: z = t · k_M · dz is the runtime z-depth. err_σ = Σ_{TP (k, r)} |ẑ_k(r) − z*(r)| / z*(r) / TP_σ, averaged over states (`ct_fixed.py:69-75`, `ct_analyze.py:72`).
- **G3 tables (absolute)**: |t̂_k − t*| · k_M runtime units along the ray, averaged over all TP (sample, ray) pairs, plus the share ≤ 1.0 (`g3_fixed.py:142-144`, `G3_PROTOCOL.md:59`).

### 5.7 Evaluation states
- Table 5: the Experiment F outdoor pool (755 states), restricted to states of unseen scenes (barts, eiffel, sestino_museum: 211 states, 16 trajectories) (`experiments/cvpr_results/fig/scripts/make_table5_v4.py:17-18`, `experiments/cvpr_results/fig/table5/README.md:122`).
- Table 4 v5: 363 valid fixed states of the 6 Unseen-6 scenes (`experiments/cvpr_results/fig/table4/README_v5.md:66`).
- G2: VALSEL-in, S-c-out (2,048 views each) and the F pool (`G2_PROTOCOL.md:17-21`).

## 6. Time to target (Table 2 / S8, experiment A2)
- **Replay**: each method replays its own Table 1 trajectory on one dedicated L40S. An episode is valid iff every replayed pick equals the recorded pick, with 100 cycle times and 101 coverage values (`experiments/cvpr_results/supplementary/exp_a2_time_to_target/scripts/analyze_a2.py:3-6`, `:52`).
- **Cycle time** c_t: the planner's `decision_s` of step t, i.e. online map update plus decision (`analyze_a2.py:51`, `experiments/cvpr_results/fig/experiments/efficiency/scripts/eff_analyze.py:5-10`, `:64`).
- **Steps to target**: s* = min{ s : C_s ≥ 0.8 } on the canonical official curve. Compute time T80 = Σ_{t<s*} c_t (`analyze_a2.py:30`, `:53-58`).
- **Censoring**: if the target is never reached, s* = 100 and T80 = Σ_{t=0}^{99} c_t (the total compute), and the episode counts as not reached (`analyze_a2.py:56-58`).
- **Reported**:
  - success rate;
  - median s*;
  - median censored T80 and median over reached episodes only;
  - paired difference Ours − MAGICIAN on episodes both reached, with an episode-level bootstrap (10,000, seed 0, percentile);
  - speed-up = median T80(MAGICIAN) / median T80(Ours) (`analyze_a2.py:33-38`, `:71-89`).
  - Groups: Unseen-6 (30 episodes per method) and All-14 (70).

## 7. Notes for the reader of this file
- The fair ES of Table 5 and the checkpoint-selection ES share the formula but not the arclength coordinate: Table 5 uses the counted ℓ(t) of §5.1, while selection and the G2 validation sets use s · lu.
- "Depth error" means different things in Table 4 (relative z-depth error, %) and in the G3 tables (absolute ray-distance error, runtime units).
- The Table 1 protocol files (`FROZEN_CONFIG.yaml:25`, `PROTOCOL.md:35`) still describe our planner as Greedy-NV + DistP1. Seen2Map uses D1; the metrics above do not depend on the planner.
