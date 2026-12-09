# training/

| File | Content |
|---|---|
| `train_seen2map.sh` | Trains the Seen2Map model from scratch (`seen2map/v3/trainer.py --arm t0`, frozen configuration) and applies the checkpoint-selection rule |
| `build_data.md` | How the training data under `data/seen2map/train/` is rebuilt from the raw datasets |

The training setting of the paper, the hardware and the ablation models are described in
[`docs/training.md`](../docs/training.md). The training code itself lives in the package (`seen2map/v3/`); the
configuration is `experiments/exp6_v3/configs/train_v3.json` (read from there by the trainer).

```bash
conda activate seen2map
bash training/train_seen2map.sh                       # 4 GPUs, 40,000 steps
NGPU=1 SMOKE=short bash training/train_seen2map.sh    # quick pipeline check
```
