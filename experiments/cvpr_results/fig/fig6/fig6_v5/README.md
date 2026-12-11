# Fig. 6 v5（第 20 步观测到的表面，2026-11-16）

按用户 2026-11-16 的意见重排 Figure 6，并给每一列加红圈。v3（`../fig6_v3_sources/`、`../fig6_v4/v3_kept/`）与 v4（`../fig6_v4/`）原样保留，没有改动。

## 列（从左到右）

| 列 | 案例 | 面板来源 | 视角 | 划分 | Cov@20 MAGICIAN → Ours | Δ |
|---|---|---|---|---|---|---|
| Pisa Cathedral | pisa s0 | v3 原面板 | v3 | **train**（双方都训练过） | 0.614 → 0.677 | +0.063 |
| Christ the Redeemer | redeemer s0 | v3 原面板 | v3 | **train**（双方都训练过） | 0.559 → 0.748 | +0.189 |
| Eiffel Tower | eiffel s2 | **v5 新渲染** | 270° / 45° | Unseen-6（dev） | 0.589 → 0.681 | +0.092（27 条中第 21） |
| Manhattan Bridge | bridge s3 | v5 新渲染（与 v4 面板逐字节相同） | 90° / 20° | Unseen-6（test） | 0.461 → 0.639 | +0.178（第 14，中位数） |
| Barts | barts s0 | **v5 新渲染，剔除背面** | 135° / 35°（墙角视角） | Unseen-6（dev） | 0.535 → 0.890 | +0.354（第 4） |
| MP3D Scene 1 | oLBMNvg9in8 L2 S50 | v3 原面板 | v3 室内规则 | HO-12 | 0.256 → 0.292 | +0.036 |
| MP3D Scene 2 | **8194nk5LbLH L0 S19** | v3 室内候选原面板（`../fig6_v3_sources/indoor_candidates/panels/`） | v3 室内规则 | **VALSEL**（训练时用于验证监控，不是完全留出） | 0.240 → 0.681 | +0.442（44 条室内 episode 中第 1） |

> 11-16 更正：MP3D Scene 2 最初误用了 v3 主图的 TbHJrupSAjP L2 S2（0.163 → 0.190）。用户指出应沿用 Fig. 6 v3 时选定的 8194nk5LbLH L0 S19，已替换。面板、相机与 v3 候选完全相同，C_obs 曲线已逐位核对（`indoor_candidates.csv`）。

可选版 `fig6_v5_castle.*`：把 Neuschwanstein s3（v4 面板，0.448 → 0.629）放在第 3 列。它同时是 Fig. 1 teaser 的场景，所以默认不放。

## 视角怎么定的（`view_search/`，脚本 `f6v5_views.py`）

在用户指定的视角附近做小网格，每个视角都算 v3/v4 的对称得分（只被一种方法观测到的可见像素数，对两种方法对称），并渲染小图：
- **Eiffel s2**（用户："270/50，稍微微调"）：方位 250–290° × 仰角 40–55°，共 20 个视角。每个视角下 MAGICIAN 都漏掉塔的上半截。对称得分最高的是 270/55，但这个仰角下塔身被压短。选用 270/45：比 270/50 只低 5°，塔身最长，漏掉的上半截最明显。
  - **注意**：在这个视角下，第 0 层可见表面中 MAGICIAN 独有的像素（1809）多于 Ours 独有（635）。MAGICIAN 看到更多塔的正面，Ours 看到的是背面，透过镂空显示出来，所以 Ours 一行的塔偏暗。
- **Bridge s3**（用户："s3，微调到能看出我们高、它低"）：方位 60–120° × 仰角 20–35°，共 20 个视角。原来的 90/20 就是最高分，保持不变。
- **Barts s0**（用户："像平面图，不立体"）：原视角 180/20 正对一面墙，剖切后像立面图。改为墙角（对角）视角，能同时看到两面墙、地面和楼梯。共 36 个视角（12 个方位 × 仰角 30/35/40），背面剔除与 `fig6_v4/interior_cull` 相同。选 135/35，在墙角视角中最对称、最立体。对称得分最高的是 165/30（9138，135/35 为 6636），但它几乎正对窗墙，又回到原来的平面感，所以不用。

渲染器、掩码、面板高度（1.508 in，400 dpi）与 v4 完全相同（`f6v5_render.py` 调用 `f6v4_render.render_cases`），只有视角不同。bridge s3 重渲染后与 v4 面板逐字节相同，可作为一致性检查。

## 红圈规则（`f6v5_compose.py`，无手工摆放）

- **范围**：MAGICIAN 和 Ours 两行都画，位置相同（同一列共用一个相机）。
- **区域**：Ours 面板有观测表面、MAGICIAN 面板为空白的像素。纯白纹理只会让像素被漏判，不会造成误判。先做 3×3 闭运算（5 次），再取最大连通区域，椭圆为其包围盒 × 1.10 / 1.06，并限制在面板内。红圈为纯红（#E41A1C，线宽 1 pt），不带白边。这与 Fig. 1 teaser V5-1 的规则相同。
- **过大时取核心**：如果椭圆会盖住面板 50% 以上，就以 5 px 为步长腐蚀，直到最大核心的椭圆不超过 25%，再在原区域内膨胀回来。当前没有任何列用到这一步。
- **Barts 改为圈中间空洞**（用户 11-16）：区域定义为 MAGICIAN 已观测表面所包围的空洞中 Ours 观测到的部分，即 MAGICIAN 剪影闭运算并填洞后，减去它自己的观测。其余步骤不变：取最大连通区域，椭圆为其包围盒 × 1.10 / 1.06。
  - 圈出的是楼梯环绕的下层大厅（桌椅），区域 x 207–441、y 294–489 px，闭运算 5–20 次结果相同。
  - 用户随后要求左侧窗墙也圈上，所以 Barts 共有两个椭圆。
    - 窗墙椭圆按默认规则生成：最大 Ours-only 区域，过大时取核心。
    - 它原本与中间椭圆略有交叠，所以把它的下沿往上收 75 px，使两圈线条至少相隔 1 pt。
    - 收哪条边是我定的：收右沿保留的区域略多（85% vs 82%），但会切掉第二扇窗；收下沿只舍掉下段楼梯，整面窗墙都在圈内。参数见 `ellipses.json` 的 `ellipse2_*`。
- **各列圈出的内容**：
  - Pisa：洗礼堂穹顶；
  - Redeemer：头部和双臂；
  - Eiffel：塔的上半截；
  - Bridge：桥的近端半段；
  - Barts：中间空洞，即楼梯环绕的下层大厅；另加左侧窗墙一圈；
  - MP3D Scene 1：右上方的房间；
  - MP3D Scene 2：左侧客厅区域，MAGICIAN 第 20 步基本没看到；另加一个横向胶囊圈，圈出顶部那面长背景墙（用户 11-16 要求）。
    - 这面墙是第二大的 Ours-only 区域，共 30,835 px。MAGICIAN 在这一列的观测从第 262 行才开始，墙完全没看到。
    - 胶囊圈是能圈住该区域全部像素的最小横向胶囊，线条完整落在面板内，所以不会碰到上方 MAGICIAN 那一行的 Cov@20 标注。
    - 可选版面板更矮，线条会越出面板上沿约 3 px（0.004 in），程序已检查与文字至少隔 1 pt。
- **防碰检查**：合成时程序检查每个红圈（含线宽）与图中所有文字至少相隔 1 pt，不满足就报错。
- 每列的数值见 `ellipses.json`。

## 文件

| 文件 | 内容 |
|---|---|
| `fig6_v5.{pdf,png}` | 主图，7 列，6.875 × 3.45 in，面板高 1.010 in（Scene 2 面板较宽） |
| `fig6_v5_castle.{pdf,png}` | 可选版，8 列（含 Neuschwanstein s3），6.875 × 2.79 in；列较窄，标题自动缩到 5.4 pt，避免相互碰到 |
| `panels/` | 3 个新列的 GT / MAGICIAN / Ours 单面板（400 dpi，无红圈） |
| `panels_circled/` | 8 列的 MAGICIAN / Ours 面板，红圈已画入，供手工排版 |
| `views/`, `checks/` | 新列的相机、得分、渲染检查（GT 点叠加、分块一致性） |
| `ellipses.json` | 每列的椭圆参数、区域占比、Cov@20 |
| `view_search/` | 链接：视角小网格的对比图和 CSV（位于 work_dirs） |

## 图注需要写明

1. **划分**：Pisa / Redeemer 是训练场景，我们和 MAGICIAN 都训练过。Eiffel / Bridge / Barts 是双方都没见过的场景（Unseen-6）。MP3D Scene 1 是 HO-12 留出楼层。MP3D Scene 2 来自 VALSEL 房屋：没有参与训练，但训练时用于验证监控（选模参考）。MAGICIAN 只在 Macarons++ 上训练，MP3D 对它都是没见过的。不要写成"all unseen"。
2. **选例**：这是挑出来展示差异的例子。室外 27 条未见 episode 的 Δ 中位数为 +0.178，Ours 赢 24/27。Barts s0 排第 4，Bridge s3 在中位数，Eiffel s2 偏低（第 21）。室内：MP3D Scene 2 是 44 条室内 episode 中 Δ 最大的一条（+0.442；中位数 +0.064），图注需写明是挑选的例子。
3. **渲染方式**：Barts 是室内大厅，按室内方式渲染（剔除背面，剖切视角）。
4. **红圈含义**：红圈标出 Ours 观测到、MAGICIAN 第 20 步仍未观测到的最大区域。

建议图注（英文）：

> **Figure 6. Surface observed after 20 steps.** Row 1: textured scene (GT). Rows 2–3: only the surface that MAGICIAN and our method observed within steps 0–20, shown with its true texture; one camera per column; numbers are Cov@20 (Macarons++: official protocol; MP3D: C_obs). Red ellipses mark the largest region observed by our method but not by MAGICIAN. Pisa and Christ the Redeemer are training scenes of both methods; Eiffel Tower, Manhattan Bridge and Barts are unseen by both (median Cov@20 gain over the 27 unseen outdoor episodes: +0.178); MP3D Scene 1 is a held-out level and Scene 2 a validation level (largest indoor gain; median over 44 indoor episodes: +0.064). Barts is an interior hall and is rendered with back faces culled.

## 复现

```
# magician env, 1 GPU each
CUDA_VISIBLE_DEVICES=0 $MAGPY -B scripts/fig6_v5/f6v5_views.py --case outdoor_barts_s0     # view grid (also eiffel_s2 / bridge_s3)
CUDA_VISIBLE_DEVICES=0 $MAGPY -B scripts/fig6_v5/f6v5_render.py                            # 3 new columns
# seen2scene env, CPU
$S2PY -B scripts/fig6_v5/f6v5_compose.py                                                   # composites, ellipses, circled panels
```

`scripts/` 指 `experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/`。
