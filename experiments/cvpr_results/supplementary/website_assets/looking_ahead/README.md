# Looking Ahead: Predicting Before Planning (website assets)

Each state shows one real planning step of the Seen2Map paper planner (V3-T0 checkpoint `7ed0ddd7…` with the D1 planner). At step t:

1. Seen2Map predicts what every legal candidate view would see.
2. The D1 planner scores each candidate by the new coverage it predicts.
3. The planner executes the best candidate.

The scores and the selection are the planner's logged values, reproduced bitwise. Nothing was retrained or tuned.

## Deploy

**Copy:**
- `manifest.json`
- `outdoor/state_00{1,2}/` and `indoor/state_00{1,2}/`, every file in each folder.

**Do not deploy:**
- `previews/` (review only)
- `GENERATION_REPORT.md`

## Files per state

| File | Size | Content |
|---|---|---|
| `state.json` | | Everything the page needs (see below). |
| `scene_base.png` | 1600×900 RGB | Partial map at step t: observed points #3878C5 on white, no frustums. |
| `scene_all.png` | 1600×900 RGB | `scene_base.png` with every candidate frustum: selected #9472CF, others #9AA1AB. Fallback or thumbnail; it is pixel-identical to the base away from the frustums. |
| `c<k>_new_layer.png` | 1600×900 RGBA | Predicted new surface of candidate k (sample 0), #269D7B. Stack it on `scene_base.png`. Points in front of the observed map are opaque; points behind it have alpha 0.35 (x-ray). |
| `c<k>_next_new_layer.png` | 1600×900 RGBA | Optional. The extra new surface of the best next view that D1 paired with candidate k, light green #8CCFB8. |
| `c<k>_pred_depth.png` | 800×600 RGBA | Predicted depth of candidate k (sample 0). Same format as Future Observation `predicted_depth.png`: 798×448 at (1, 76), `viridis_r`, outdoor 0–70 scene units, indoor 0–10 m, grey #BFBFBF = no hit, transparent padding. |
| `c<k>_new_in_view.png` | 800×600 RGBA | Same canvas. #269D7B = the ray's predicted hit counts as new coverage; #E3E6EA = it adds nothing; #BFBFBF = no hit. |
| `c<sel>_gt_depth.png` | 800×600 RGBA | Selected candidate only: the depth actually recorded after moving there. For evaluation only. |
| `depth_colorbar.png` | | The same colour bar as the Future Observation section. |

**Candidate ids.** Ids are the planner's own 0-based indices `c0 … c<N-1>`, the same convention as `candidate_id` in the Future Observation section. For example, Alhambra step 10 selects `c4` in both sections.

## `state.json`

**Top level**
- `selected_candidate`: the executed candidate (★).
- `overview.current_camera_px`: where the agent is now, in `scene_base.png` pixels.
- `planner.score_definition`, `planner.score_unit`, `planner.selection_rule`: copied from the code.

**`candidates[i]`**
- `frustum_px.apex` / `frustum_px.corners`: pixel coordinates in `scene_base.png`. The apex is the camera centre; the corners are the far plane of an illustrative frustum. Draw the clickable frustums from these.
- `predicted_gain`: the planner's D1 score, which is what ranks and selects. Rank 1 = best.
- `one_step_gain`: the candidate alone (mean of the 4 samples).
- `one_step_gain_sample0`: the value of the green rays and points in the images (recomputed from them, relative difference ≤ 3e-8).
- `eligible_for_selection` / `visited_before`: indoors, the planner prefers views it has not executed before.
- `unknown_ray_share`, `generated_hit_share`, `new_ray_share_sample0`.
- `actual_one_step_gain_eval_only`: set for the selected candidate only. It is the same value function applied to the recorded depth. It is never a planner input.

**`combined`**
- D1 scores two consecutive views. For each candidate, this gives its best next view (`second_view_frustum_px`) and the joint score (= `predicted_gain`).
- The planner executes only the first view and plans again at the next step.

## Wording that matches what the planner does

- **Bars:** "predicted coverage gain of the candidate together with its best next view (D1 score, mean over 4 predicted samples)". The images show one sample (k = 0).
- **Panel 3:** "rays whose predicted surface would be new: not within 1 unit of anything observed, inside the region the planner represents".
- The ground-truth depth is the selected view only, recorded after the move. The other candidates were never visited, so they have no ground truth.
