# EXP8-R2 状态板

## 此刻在跑什么（2026-11-11 16:28 更新）
| 编号 | 作业 | 节点 / GPU | 内容 | 日志 | 开始 | 预计 |
|---|---|---|---|---|---|---|
| R2-A | 3496417 | gpu116 · GPU 3（L40S，独占） | 室外 RAYSCOUT 自身 14 条 → 室外 MAGICIAN 自身 4 条 → 室内 RAYSCOUT 自身 22 条 → 任务池 | `work_dirs/cvpr_results/efficiency/exp8_r2/logs/sbatch_r2_A_3496417.out` | 16:14 | 约 23:30 |
| R2-B | 3496418 | gpu117 · GPU 1（L40S，独占） | 室外 MAGICIAN 在 RAYSCOUT 轨迹上 14 条 → 室内同类 22 条 → 任务池 | `…/sbatch_r2_B_3496418.out` | 16:14 | 约 23:30 |
| R2-M | 3496440 | gpu116（L40S，独占） | 单候选微基准（室外 4 条 × 3 状态 × 2 方法，室内 4 条 × 3 状态 × 2 方法）→ 任务池 | `…/sbatch_r2_M_3496440.out` | 16:24 | 微基准约 19:10，之后跑任务池 |

**任务池：** `configs/r2_pool_C.txt`，32 条，为 MAGICIAN 自身轨迹（室外 10 条、室内 22 条），由 A / B / M / D 用 mkdir 原子认领。17:00 起所有重放先做运行级认领（`scripts/r2_claim.py`），然后各作业倒序帮跑 A / B 清单的尾部（`configs/r2_steal_AB.txt`），保证同一次重放只跑一次。

| R2-D | 3497226 | gpu115（L40S，独占） | 预热 → 任务池（MAGICIAN 自身轨迹）→ 倒序帮跑 A / B 尾部 | `…/sbatch_r2_D_3497226.out` | 17:21 | 全部约 22:30 |
| R2-G114 ×4 | vscode-dev 3489889 内（ssh + setsid） | gpu114 · GPU 0/1/2/3（L40S，每张 1 个 worker；taskset 绑 12 核，与 sbatch 作业相同） | 预热 → 任务池 → 倒序帮跑 A / B 尾部 | `logs/gpu114_g{0..3}.out` | 17:59 | 全部约 20:30–21:00 |

**进度查询：** `python scripts/r2_status.py`；分析：`python scripts/r2_analyze.py`（可在数据不全时运行）。

## 任务
| 编号 | 内容 | 状态 |
|---|---|---|
| A | MAGICIAN 25× 论文 / 代码审计 → `reports/MAGICIAN_25X_AUDIT.md` | ✅ |
| B | 历史计时审计 → `reports/HISTORICAL_RUNTIME_AUDIT.md` | ✅ 无可直接复用项；0.57 / 1.52 s = EXP1 TSDF 光线步进，42–47 ms = EXP5 V2 一步 |
| 协议 | `reports/BENCHMARK_PROTOCOL.md`（含阈值规则，在任何 R2 汇总前写定） | ✅ |
| C1 / C2 | 单候选微基准（调试已通过，室内外两方法 picks 无副作用） | 🔄 R2-M |
| C3 / C4 / D | 配对决策延迟 / 在线周期 / 显存 / 计数：室外 P 14、Q 14，室内 P 22、Q 22 | 🔄 R2-A / R2-B |
| E / F / G | 自身轨迹：室外 P 14 + M 14，室内 P 22 + M 22 | 🔄（M 在任务池） |
| H | Table 2 与明细表 | ⬜ 等数据 |

## 事件
- 16:14：提交 A、B、C 三个作业。C 在排队时 `--test-only` 显示需要抢占其他用户的作业，16:16 取消（未启动）。改为任务池方案，再加一个后台检查：只在无需抢占时才提交。
- 16:20–16:24：用 50 分钟的调试作业 3496432 验证微基准（室内外、两方法），通过后取消。随后提交 R2-M，并停掉后台检查。
- 16:26：dunnottar（室外，RAYSCOUT 自身）R2 决策中位数 4.293 s，EXP8 为 4.280 s，相差 +0.3%；100/100 决策与记录一致。
- 17:00：用户腾出 1 个 QoS 名额。此时所有空闲 L40S 都需要抢占才能启动，未提交；改为每 5 分钟自动检查。同时加入运行级认领和倒序帮跑。认领逻辑已在一条已完成的运行上测试（正确跳过）。
- 17:21：R2-D（3497226）在 gpu115 启动，无需抢占；自动提交日志为 `logs/autosubmit_d.log`。
- 17:59：用户暂停 gpu114 上的其他任务。核实 4 张卡空闲（0%，1 MiB），也没有会自动重启的循环；随后在每张卡上起 1 个 worker（`configs/r2_J114.txt`），开跑前每张卡上的进程数均为 0。EXP8-R2 现用 8 张独占 L40S。
- 19:17：**用户要求暂停室内测试**（暂时不用，之后再跑），GPU 不释放。
  - 已完成：室外 42/42；室内 MAGICIAN 自身轨迹 22/22（包括 pLe4wQe7qrG）；室内 P 5/22、Q 5/22（含 x8F5xyUWy9e，让它跑完）；微基准 45/48 个状态（室内 Z6MFQCViBuw 的 MAGICIAN 那组没跑完）。
  - 操作：写入 `work_dirs/.../exp8_r2/PAUSE`，所有重放启动即跳过；中止了 7 条正在跑的室内运行：8194nk5LbLH_L1 P/Q、pLe4wQe7qrG P/Q、oLBMNvg9in8_L3 P/Q、Z6MFQCViBuw 微基准 MAG，对应的 PID 逐个 kill。
  - 4 个 sbatch 作业（A / B / M / D）跑完清单后转为通用 GPU 队列 worker（`experiments/cvpr_results/fig/scripts/gpu_queue_worker.sh`，队列目录 `work_dirs/cvpr_results/gpu_queue/`），保留 GPU 给下一个实验用。
  - **恢复方法：** 删除 PAUSE，再删除未完成运行（无 summary.json）的 `claims_run/` 认领目录，然后重新投放 `configs/r2_steal_AB.txt`。
- Table 2（室外）已由 `experiments/cvpr_results/fig/scripts/make_table2.py` / `make_table2_v2.py` 定稿到 `fig/table2/`。
