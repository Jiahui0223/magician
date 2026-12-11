#!/bin/bash
# Regenerate every CVPR overnight table / figure / report from the canonical records (CPU only, ~3 min).
# Order: manifest (+ record validation) -> Tables 1-2 -> Fig. 3 -> EXP9 Table 3 / Fig. 5 -> K = 1 pairing check -> Fig. 4 (only when the scan and the
# extended back-face check of all six pool scenes exist) -> quality gates -> reports -> checksums.
export CUDA_VISIBLE_DEVICES=""   # CPU only
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python; S=experiments/cvpr_results/fig/scripts; D=work_dirs/cvpr_results/overnight_20261110/intermediates/fig4
set -e
$PY $S/build_manifest.py
$PY $S/make_tables.py
$PY $S/make_table1_v2.py
$PY $S/make_table1_v3.py   # Table 1 v3 = Macarons++ outdoor + MP3D indoor (reads fig/experiments/mp3d_uav/results/mp3d150_*.csv)
$PY $S/make_table1_v4.py   # Table 1 v4 = paper main table on unseen units (outdoor Unseen-6 | indoor HO-12) + v4_all (all units, supplementary); rewrites fig/table1/README.md
$PY experiments/cvpr_results/fig/experiments/efficiency/exp8_r2/scripts/r2_analyze.py > /dev/null   # EXP8-R2 tables (from the exclusive-GPU replays in work_dirs)
$PY $S/make_table2.py      # Table 2 = computational efficiency, Macarons++ All-14 (replaces the held-out-split Table 2, 2026-11-11)
$PY $S/make_table2_v2.py   # Table 2 compact paper layout (3 rows x 5 columns: Plan, Cycle, Views per step; Gain only, Pred. + gain per view)
$PY $S/table1_metric_profile.py
$PY $S/make_figures.py   # Fig. 3 only; the legacy radar (old Fig. 5) is no longer written to fig/fig5 (archive: fig/fig5/archive/radar_20261110/)
X9=experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table3_fig5
$PY $X9/make_table3.py > /dev/null   # Table 3 = EXP9 K x planner, 8 closed-loop cells (fig/table3/table3_hypothesis_planning.*; old 4-cell version in fig/table3/archive/20261112/)
$PY $X9/make_fig5.py > /dev/null 2>&1   # Figure 5 = EXP9 accuracy vs decision latency (fig/fig5/fig5_accuracy_latency_tradeoff.*; reads the Table 3 CSV + exclusive-GPU replays)
$PY $S/make_fig3_v1.py   # Fig. 3 V1 (paper version: legend "Ours", axes from the origin) + Excel data
$PY $S/make_fig3_v2.py   # Fig. 3 V2 = V1 + scene-bootstrap 95 % bands (reads fig3_data.csv)
$PY $S/fig3_raw_check.py  # sanity check: raw per-episode curves behind Fig. 3 (asserts equality with the V1 data)
[ -x /bsuscratch/jiahuizhang/envs/legoocc/bin/python ] && /bsuscratch/jiahuizhang/envs/legoocc/bin/python $S/fig3_v1_xlsx.py || echo "fig3_v1_excel.xlsx NOT rebuilt (needs openpyxl)"
$PY $S/table3/k1_pairing_check.py
ok=1; for s in bannerman redeemer colosseum pantheon alhambra neuschwanstein; do
  [ -f $D/$s.jsonl ] && [ "$(wc -l < $D/backface_$s.jsonl 2>/dev/null)" = "30" ] && grep -q back_share_hist_max $D/backface_$s.jsonl || ok=0; done
if [ $ok = 1 ]; then $PY $S/fig4/fig4_plot.py; else echo "Fig. 4 NOT regenerated: scan / extended back-face check incomplete"; fi
$PY $S/validate.py
$PY $S/make_reports.py
cp experiments/cvpr_results/OVERNIGHT_AUDIT.md experiments/cvpr_results/report/AUDIT.md
( cd experiments/cvpr_results && find fig manifest report scripts OVERNIGHT_AUDIT.md OVERNIGHT_RUN_PLAN.md -type f ! -name sha256.txt ! -path "*/__pycache__/*" ! -path "fig/fig2/*" | sort | xargs sha256sum > manifest/sha256.txt )
echo "sha256.txt: $(wc -l < experiments/cvpr_results/fig/experiments/protocol/manifest/sha256.txt) files"
