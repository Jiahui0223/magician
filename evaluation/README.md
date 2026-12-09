# evaluation/

| File | Content |
|---|---|
| `eval_outdoor_seen2map.sh` | One Macarons++ episode (MAGICIAN protocol, 100 steps): `SCENE START [OUT_ROOT]` |
| `eval_indoor_seen2map.sh` | One Matterport3D floor episode (150 steps): `SCAN LEVEL START [OUT_DIR]` |

Both scripts call the frozen closed-loop chain of the paper in `experiments/` unchanged: the simulator runs in the
`magician` environment and starts the Seen2Map planner (D1) as a child process in the `seen2map` environment. Benchmarks,
splits, planner settings, resources and how the paper tables are produced are described in
[`docs/evaluation.md`](../docs/evaluation.md).

```bash
bash evaluation/eval_outdoor_seen2map.sh colosseum 0
bash evaluation/eval_indoor_seen2map.sh <scan> <level> <start>
```
