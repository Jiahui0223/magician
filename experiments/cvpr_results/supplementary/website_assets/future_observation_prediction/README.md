# Future Observation Prediction: website assets

Real outputs of the Seen2Map paper model: V3-T0 checkpoint, sha256 `7ed0ddd7…`, with the D1 planner. Each case is one stored exploration state plus the candidate view that the planner executed. Nothing was retrained or re-tuned for these images. GENERATION_REPORT.md documents how they were made.

## Deploy

Copy these files:

- `manifest.json`
- `indoor/case_00{1..4}/*.png`
- `outdoor/case_00{1..4}/*.png`
- optionally the `metadata.json` file in each case folder (it contains no paths or account data)

Do **not** deploy:

- `README.md`
- `GENERATION_REPORT.md`
- `contact_sheet.png`
- `previews/`
- `failure_cases/`

## Reading the manifest

- Groups are `groups.indoor` (Matterport3D) and `groups.outdoor` (MACARONS++), with 4 cases each.
- All paths are relative to `manifest.json`.
- Each case has `images.{partial_scene, candidate_view, predicted_depth, ground_truth, depth_colorbar}`, plus `caption`, `scene_id`, `exploration_step`, `candidate_id` and `depth_visualization`.
- `extras.predicted_region_overlay` is optional; see below.

## Images

All images are 800 × 600 PNG.

**3D renders** (`partial_scene.png`, `candidate_view.png`)
- White background.
- The two images of a case are pixel-identical except for the purple candidate frustum.
- Blue (#3878C5) = surface observed up to the given step. Purple (#9472CF) = the candidate camera.

**Depth images** (`predicted_depth.png`, `ground_truth.png`)
- The depth map occupies 798 × 448 px at offset (1, 76). The padding is transparent, so put the image on a white or light background.
- Colormap is `viridis_r`: yellow = near, purple = far.
- Grey #BFBFBF = no surface within the sensor range.
- The prediction and the ground truth of a case use exactly the same range:
  - outdoor: 0–70 scene units (non-metric Macarons++ units);
  - indoor: 0–10 m.
- `depth_colorbar.png` is identical for every case of a group, with a transparent background.

**`predicted_region_overlay.png`** (optional)
- A transparent layer for the same 800 × 600 canvas. Stack it on top of `predicted_depth.png`.
- It veils, in white, the rays whose depth comes from the already observed map. The generative model fills the unveiled rays, inside the dark outline.
- Use it as a toggle or hover state. Without it, viewers may credit the model with depth that was already observed.

## Suggested caption text (honest wording)

"Seen2Map predicts the depth a candidate camera would record (one sample of the planner's four) from the partially observed scene; the ground truth is the depth the agent actually recorded after moving there."

The per-case `caption` fields already include the scene, the step, and a note when part of the view lies outside the region the model represents.
