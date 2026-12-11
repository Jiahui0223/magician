# Table 4 条件分支消融：代码检查（CPU）

> 由 `scripts/table4/test_t4_cpu.py` 自动生成，2026-11-11 19:59:15，主机 gpu114，torch 2.4.1，CPU 6 线程（`CUDA_VISIBLE_DEVICES=` 为空），耗时 98 s。没有用 GPU，没有训练，没有提交 Slurm；只在临时目录写了几个 KB 的假 EMA 文件（运行后删除）。
> 结果：**67 / 67 通过**。

| 编号 | 检查项 | 结果 | 细节 |
|---|---|---|---|
| a0 | T0 reference (seed 0) common-module init hash == V3-T0 run manifest | PASS | 6a9d6071a22564c3 |
| a0 | T0 parameter count | PASS | 23,539,622 (expect 23,539,622) |
| a1 | t4_explicit_only: class / cond flags | PASS | V3ModelT4 latent=False explicit=True rays=None |
| a1 | t4_explicit_only: state_dict keys = T0 keys minus rays.* (unet.inp re-shaped) | PASS | 372 keys (T0 380); extra [] missing [] |
| a1 | t4_explicit_only: all 370 shared keys torch.equal to the T0 init | PASS | mismatched [] |
| a1 | t4_explicit_only: unet.inp = Conv2d(14, 64, 3, padding=1) right after torch.manual_seed(0), other args / dtype as T0 | PASS | shape (64, 14, 3, 3), args equal True |
| a1 | t4_explicit_only: parameter count | PASS | 23,441,894 (expect 23,441,894; delta vs T0 -97,728) |
| a1 | t4_explicit_only: global CPU RNG state after construction == after T0 construction | PASS |  |
| a2 | t4_explicit_only: train_t4.init_audit (the check run inside the training hook) passes | PASS | shared 370, mismatched 0, extra [], T0 hash ok True |
| a2 | t4_explicit_only: hooked trainer.model_cfg('t0', train_v3.json) = arm config, xattn off | PASS |  |
| a2 | t4_explicit_only: hooked trainer.model_cfg refuses arm t1 | PASS |  |
| a2 | t4_explicit_only: hooked trainer.make_model(mcfg, seed 0, cpu) == model_t4.build under seed 0 | PASS |  |
| a1 | t4_latent_only: class / cond flags | PASS | V3ModelT4 latent=True explicit=False rays=module |
| a1 | t4_latent_only: state_dict keys = T0 keys minus nothing (unet.inp re-shaped) | PASS | 380 keys (T0 380); extra [] missing [] |
| a1 | t4_latent_only: all 378 shared keys torch.equal to the T0 init | PASS | mismatched [] |
| a1 | t4_latent_only: unet.inp = Conv2d(67, 64, 3, padding=1) right after torch.manual_seed(0), other args / dtype as T0 | PASS | shape (64, 67, 3, 3), args equal True |
| a1 | t4_latent_only: parameter count | PASS | 23,533,286 (expect 23,533,286; delta vs T0 -6,336) |
| a1 | t4_latent_only: global CPU RNG state after construction == after T0 construction | PASS |  |
| a2 | t4_latent_only: train_t4.init_audit (the check run inside the training hook) passes | PASS | shared 378, mismatched 0, extra [], T0 hash ok True |
| a2 | t4_latent_only: hooked trainer.model_cfg('t0', train_v3.json) = arm config, xattn off | PASS |  |
| a2 | t4_latent_only: hooked trainer.model_cfg refuses arm t1 | PASS |  |
| a2 | t4_latent_only: hooked trainer.make_model(mcfg, seed 0, cpu) == model_t4.build under seed 0 | PASS |  |
| a3 | train_v3.json / model_v3.json sha256 == experiments/exp6_v3/configs/FROZEN_SHA256.json | PASS | {'configs/train_v3.json': 'a076e0880f20', 'configs/model_v3.json': 'd42e5d267100'} |
| a3 | configs/model_t4_explicit_only.json = model_v3.json (same order / formatting) except version / note / + cond | PASS | cond {'latent': False, 'explicit': True} |
| a3 | configs/model_t4_latent_only.json = model_v3.json (same order / formatting) except version / note / + cond | PASS | cond {'latent': True, 'explicit': False} |
| b0 | V3-T0 final.pt sha256 == registry value | PASS | 7ed0ddd72bb91d1e |
| b0 | final.pt model_cfg has no cond key and xattn disabled | PASS |  |
| b1 | cond {latent: true, explicit: true}: V3ModelT4 loads final.pt with strict=True | PASS | V3ModelT4, missing 0, unexpected 0 |
| b1 | loaded state bitwise equal to the original V3Model | PASS |  |
| b2 | eval / no_grad: encode outputs bitwise equal | PASS |  |
| b2 | eval / no_grad: view_cond bitwise equal (shape, dtype) | PASS | (2, 76, 64, 128) torch.float32, max/rf part/ 0.154 |
| b2 | eval / no_grad: velocity bitwise equal | PASS | (2, 2, 64, 128), max/v/ 7.4 |
| b2 | eval / no_grad: 2-step Euler sample bitwise equal | PASS |  |
| b3 | train / grad (activation-checkpoint path): view_cond and velocity bitwise equal | PASS |  |
| b3 | train / grad: all parameter gradients of a test loss bitwise equal | PASS |  |
| c1 | t0: forward on CPU (V = 2, R = 7296, 16^3 grid): cond (2, 76, 64, 128) torch.float32, velocity (2, 2, 64, 128) | PASS | U-Net input 78; valid column channel kept and padding zero: True |
| c1 | t4_explicit_only: forward on CPU (V = 2, R = 7296, 16^3 grid): cond (2, 12, 64, 128) torch.float32, velocity (2, 2, 64, 128) | PASS | U-Net input 14; valid column channel kept and padding zero: True |
| c1 | explicit-only: cond = [ch (11), valid] (explicit channels passed through unchanged) | PASS |  |
| c1 | t4_latent_only: forward on CPU (V = 2, R = 7296, 16^3 grid): cond (2, 65, 64, 128) torch.float32, velocity (2, 2, 64, 128) | PASS | U-Net input 67; valid column channel kept and padding zero: True |
| c1 | latent-only: cond = [rf (64), valid] (rf identical to the T0-init ray encoder's output: shared init + same encoder input) | PASS |  |
| c1 | velocity output shape of every variant == T0 | PASS | {'t0': (2, 2, 64, 128), 't4_explicit_only': (2, 2, 64, 128), 't4_latent_only': (2, 2, 64, 128)} |
| c2 | cond dtype rule: float32 without autocast, the autocast dtype under (CPU) autocast, identical to T0 in every arm | PASS | {'t0': ('torch.float32', 'torch.bfloat16'), 't4_explicit_only': ('torch.float32', 'torch.bfloat16'), 't4_latent_only': ('torch.float32', 'torch.bfloat16')} |
| c3 | t0: trainer grad-check expression (hooked getattr == builtin result here); all four modules > 0 | PASS | {'vae_enc': 31.841156005859375, 'vae_dec': 50.35643768310547, 'rays': 2.3195414543151855, 'unet': 14.55217456817627} |
| c3 | t0: total loss L_FM + 1.0 L_recon + 0.02 KL finite (train mode, activation checkpoints) | PASS | 6.8206 |
| c4 | t0: L_FM alone reaches the VAE encoder through the latent ray features | PASS | sum/grad/ vae_enc 2.07e+03, unet 8.85e+03 |
| c3 | explicit-only: the trainer's grad-check expression with the builtin getattr raises AttributeError (rays is None) | PASS | 'NoneType' object has no attribute 'parameters' |
| c3 | explicit-only: with the train_t4 hook (trainer.getattr) it runs; rays 0.0, vae_enc / vae_dec / unet > 0 | PASS | {'vae_enc': 30.889808654785156, 'vae_dec': 50.35643768310547, 'rays': 0.0, 'unet': 20.47702407836914} |
| c3 | t4_explicit_only: total loss L_FM + 1.0 L_recon + 0.02 KL finite (train mode, activation checkpoints) | PASS | 6.9861 |
| c4 | explicit-only: L_FM alone sends no gradient to the VAE encoder (the VAE is a side task), but to the U-Net | PASS | sum/grad/ vae_enc 0, unet 1.07e+04 |
| c3 | t4_latent_only: trainer grad-check expression (hooked getattr == builtin result here); all four modules > 0 | PASS | {'vae_enc': 31.1087703704834, 'vae_dec': 50.35643768310547, 'rays': 2.7568376064300537, 'unet': 19.252239227294922} |
| c3 | t4_latent_only: total loss L_FM + 1.0 L_recon + 0.02 KL finite (train mode, activation checkpoints) | PASS | 6.1190 |
| c4 | t4_latent_only: L_FM alone reaches the VAE encoder through the latent ray features | PASS | sum/grad/ vae_enc 713, unet 9.55e+03 |
| d1 | T4Core on an in-memory t4_explicit_only checkpoint (model_cfg.cond = {'latent': False, 'explicit': True}) builds V3ModelT4 with that cond, strict load, eval | PASS | 14 |
| d2 | t4_explicit_only: V3Predictor.sample (planner path, K = 2, 2 Euler steps) runs; b / y shape [V, K, R] | PASS | (2, 2, 7296) |
| d1 | T4Core on an in-memory t4_latent_only checkpoint (model_cfg.cond = {'latent': True, 'explicit': False}) builds V3ModelT4 with that cond, strict load, eval | PASS | 67 |
| d2 | t4_latent_only: V3Predictor.sample (planner path, K = 2, 2 Euler steps) runs; b / y shape [V, K, R] | PASS | (2, 2, 7296) |
| d1 | T4Core on an in-memory full_cond checkpoint (model_cfg.cond = {'latent': True, 'explicit': True}) builds V3ModelT4 with that cond, strict load, eval | PASS | 78 |
| d2 | full_cond: V3Predictor.sample (planner path, K = 2, 2 Euler steps) runs; b / y shape [V, K, R] | PASS | (2, 2, 7296) |
| d3 | wrong expected sha256 -> RuntimeError (same rule as predictor.load_core) | PASS |  |
| d4 | T4Core on V3-T0 final.pt (no cond key) builds exactly seen2scene.v3.model.V3Model, state bitwise = predictor.load_core | PASS |  |
| d5 | planner_t4.install() -> planner_v3.install() patch with v2_plan_core.Core = T4Core (CPU import of the planner core OK) | PASS |  |
| e1 | py_compile of 7 scripts (model_t4.py, planner_t4.py, select_final_t4.py, sim_out_t4.py, t4_out_planner.py, test_t4_cpu.py, train_t4.py) | PASS | [] |
| e1 | bash -n train_t4.sh | PASS |  |
| e3 | closed-loop parent sim_out_t4.py imports in the magician env (t24_out_sim chain, frozen d_config.yaml exists); planner child t4_out_planner.py imports in the seen2scene env (t24_v2_out_planner, p1_full, planner_v3, d_policy, planner_t4); nothing executed | PASS | parent rc 0 ; child rc 0  |
| e2 | select_final_t4.py t4_explicit_only on a synthetic run with the T0 eval / log files reproduces the T0 choice | PASS | dry rc 0, no-EXIT rc 1, publish rc 0, re-publish rc 1; chosen 40000 score 1.3803274991122891 (T0 40000 1.3803274991122891), early_stopped False |
| e2 | select_final_t4.py t4_latent_only on a synthetic run with the T0 eval / log files reproduces the T0 choice | PASS | dry rc 0, no-EXIT rc 1, publish rc 0, re-publish rc 1; chosen 40000 score 1.3803274991122891 (T0 40000 1.3803274991122891), early_stopped False |
| e2 | select_final_t4.py refuses an EMA whose model_cfg.cond belongs to the other arm | PASS | /tmp/claude-723282/-bsuscratch-jiahuizhang-projects-occupancy-seen2scene/d0f59b60-1dec-45a8-bd11-10c8b566010e/scratchpad/t4_cpu_du92e8_w/mismatch/runs/main/ema_ |

## 各组含义

- **a**：初值审计。两个消融臂与同 seed 新建的 T0 模型相比，除 `unet.inp.*`（以及 Explicit-only 的 `rays.*`）以外全部键 `torch.equal`；新 `unet.inp` 等于 `torch.manual_seed(0)` 后新建的 `Conv2d(n_in, 64, 3, padding=1)`；参数量与审计 §4.4 一致；构造后的全局 CPU RNG 状态与构造 T0 后相同；训练包装的 hook（`model_cfg` / `make_model` / `init_audit` / 冻结配置 sha）可用。
- **b**：`cond = {latent: true, explicit: true}` 的子类严格加载 V3-T0 `final.pt`，encode / view_cond / velocity / 2 步 Euler 采样（eval 路径）以及 train 路径（激活检查点）的前向和梯度都与原 `V3Model` 逐位相同（CPU，float32）。
- **c**：三个变体的 CPU 前向形状、cond dtype 规则、训练器的三项损失和反向；Explicit-only 中 L_FM 不回传到 VAE 编码器。c3 / c4 的梯度检查用“热”权重：所有形状相容的键载入训练好的 V3-T0 EMA，各臂保留自己新建的 `unet.inp`。原因是初始化时 U-Net 输出卷积为零（`futureview/model.py` 的 `UNet2D` 对 `out[-1]` 做 `zeros_`），任何臂（包括 T0）都没有梯度能传到 U-Net 输入，训练器也因此在第 10 步而不是第 0 步做梯度检查。用初始化权重时 T0 / Latent-only 的这 4 项会 FAIL，这是测试设计问题，不是代码问题；训练器第 10 步梯度检查表达式在 Explicit-only 下用内置 getattr 会因 `rays is None` 报 AttributeError，经 `train_t4.py` 的 `trainer.getattr` hook 后可运行（rays 记为 0.0，训练器自己的 pass 字段会是 false，包装另写 `t4_grad_check.json` 只对存在的模块判定）。
- **d**：规划器 hook。`model_cfg` 带 `cond` 的内存 checkpoint 经 `planner_t4.T4Core` 建出 `V3ModelT4`（严格加载、eval、sha 校验）；不带 `cond` 的 V3-T0 `final.pt` 建出的正是 `seen2scene.v3.model.V3Model`，权重与 `predictor.load_core` 逐位相同；`planner_t4.install()` 在 CPU 上可导入并替换 `Core`。
- **e**：所有脚本 `py_compile`、`bash -n train_t4.sh`；`select_final_t4.py` 用 T0 的 eval / log 文件和假 EMA 复现 T0 的选择（EMA@40000，1.38033，未早停），并拒绝未正常结束的运行、重复发布和 cond 不匹配的 EMA。

## 只能在 GPU 上验证的部分（未运行，命令见 `scripts/table4/README.md`）

1. CUDA bf16 autocast 下的训练循环、手写 DDP 梯度 all-reduce、`eval_dev` 评估和 `ema_<step>.pt` 写出（训练器 `main()` 需要 CUDA）：单卡 overfit 冒烟（200 步固定 batch，含第 10 步梯度检查）+ 单卡 2 步完整流程冒烟。
2. 4 卡 torchrun 下的 40K 正式训练（只在用户批准后启动）。
3. 闭环：`sim_out_t4.py` 需要 magician 环境与 GPU。回归：用 V3-T0 `final.pt`（无 `cond`，走 `V3Model`）跑 liberty_s0，执行键和覆盖率应与 Table 1 的 V3-T0-D1 记录逐位一致；再用冒烟 EMA 跑几步，确认 `T4_MODEL` 日志行显示正确的变体。
4. CUDA autocast 下 Explicit-only 的 cond dtype（应为 bf16，与 T0 相同）：逻辑与本表 c2 的 CPU autocast 检查相同，冒烟日志可顺带确认。
