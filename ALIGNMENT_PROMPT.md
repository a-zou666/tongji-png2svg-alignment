# 天池 532537 PNG2SVG — 本地与官网评分持续对齐提示词

你可以直接把本文件内容复制给另一台设备上的 AI。仓库已公开，无需任何 GitHub 登录或密钥。

## 1. 一键拉取与开箱运行

```bash
git clone https://github.com/a-zou666/tongji-png2svg-alignment.git
cd tongji-png2svg-alignment
pip install -e ".[dev]"
python scripts/alignment_workbench.py --diagnose --out deliverables/alignment_workbench_report.json
python -m pytest tests/test_alignment_workbench.py tests/test_platform_calibration.py -q
```

说明：
- 本仓库为 **Public**，包含全部核心代码、测试、真值样本 `data/official_sample/`（10 张）、`data/floorplancad_dev_20/`、`data/floorplancad_blind_10/`（仅防退化检查）、`data/official_prelim_test/`（仅无监督健康/域偏移诊断，**严禁用于训练或调参**）、核心模型权重，以及 W7C / W8E / W9.1 / W9.2 四个版本的完整 SVG 与评估 JSON。
- 已排除 `models/architect_yolov8m.onnx`（默认流水线不用，如需可由 `scripts/export_cad_onnx_models.py` 重导）。

## 2. 当前 4 个真实天池线上锚点（统一尺子：`strict-e1b-conservative-v1`）

真值锚点注册表：`deliverables/live_anchors.json`

| 版本 | 提交时间 | 线上分 (Δ) | strict (Δ) | arch strict | struct strict | 82/18 strict | official (Δ) | 82/18 official | 方向一致 | strict−live | 评估 JSON / SVG 目录 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W7C | 2026-12-27 18:09:25 | 54.22 | 57.011 | 57.920 | 56.102 | 57.5928 | 86.306 | 87.115 | - | +2.791 | `deliverables/official_sample_w7c_triple_eval.json`（E1b 冻结在 `verified_e1b_strict`）/ `deliverables/official_sample_after/` |
| W8E | 2026-12-27 23:50:38 | 54.39 (+0.17) | 58.897 (+1.886) | 57.340 | 60.454 | 57.9005 (+0.3078) | 84.489 (-1.817) | 85.160 | 6/10 | +4.507 | `deliverables/official_sample_w8e_triple_eval.json`（E1b 冻结在 `verified_e1b_strict`）/ `deliverables/official_sample_w8e_oof/` |
| W9.1 | 2026-12-28 04:11:42 | 54.94 (+0.55) | 60.033 (+1.136) | 58.092 | 61.974 | 58.7908 (+0.8903) | 86.141 (+1.652) | 86.828 | 10/10 | +5.093 | `deliverables/i2_w9_1_e1b_comparison.json` / `deliverables/official_sample_w9_1_oof_svgs/` |
| W9.2 | 2026-12-28 10:27:28 | 56.16 (+1.22) | 69.377 (+9.344) | 71.474 | 67.280 | 70.7191 (+11.9283) | 87.210 (+1.069) | 88.2826 | 10/10 | +13.217 | `deliverables/official_sample_w9_2_triple_eval.json` / `deliverables/official_sample_w9_2_oof_svgs/` |

注意：
- `deliverables/official_sample_w{7c,8e,9_1}_triple_eval.json` 是 pre-E1b 归档报告，`scripts/alignment_workbench.py` 已通过 `verified_e1b_strict` 和 `i2_w9_1_e1b_comparison.json` 保证 4 个锚点全部在 `strict-e1b-conservative-v1` 同尺下对比，**绝不混用版本**。
- `deliverables/prelim_health_w{7c,8e,9_1,9_2}.json` 存放四个版本的初赛 20 张无监督健康报告。
- 基线包：`deliverables/tianchi_532537_w9_2_submission.zip`（当前最佳 56.16，SHA-256 `419B27D44BEAD124CBBAF33DF5A8245A2EBA36FF4CD5B83DFA51E83BC9C3A833`）；`deliverables/tianchi_532537_w9_1_submission.zip`（回滚 54.94）。

## 3. 已确认的核心误差机制
1. **strict 严重高估线段合并/切分收益**：W9.1 → W9.2 时 `strict` 涨 +9.344，但线上只涨 +1.22（转化率 13.06%）；相比之下，`official` 涨 +1.069、82/18 加权 `official` 涨 +1.4549，更接近线上 Δ (+1.22)。
2. **域偏移（Domain Shift）**：`official_sample` 为 50% 建筑（001–005）/ 50% 结构（006–010），而 `prelim_20` 推断约 80–85% 建筑 / 15–20% 结构（建筑密度 +42.4%、墙体占比 3.47×、语义覆盖低 11.31 pp）。
3. **render_f1 饱和**：4px 膨胀下饱和在 ~0.99（W9.2 = 0.9894）；1px（0.9369）与 0px（~0.624）更有区分度。
4. **text_f1 为字符级匹配**；高风险 prelim 图纸为 `002, 005, 014, 016, 018, 020`（`016` 占全部 prelim 文本字符的 49.5%）。

## 4. 持续对齐目标：LOOCV MAE ≤ 0.10（防过拟合硬门禁）

`scripts/alignment_workbench.py` 内置了严格防伪门禁：
- **目标**：`LOOCV MAE <= 0.10` 且 `LOOCV max_abs_err <= 0.15` 且 **排序严格单调**（W7C < W8E < W9.1 < W9.2 < ...）。
- **硬门槛**：`min_anchors_for_certification = 6`。当真实线上锚点数 `< 6` 时，`certified_0_1` 强制为 `false`，并标记 `UNDERDETERMINED_N_ANCHORS (<6 real live submissions)`——**严禁在 4 个点上硬拟合出 0.10 假精度**。

### 你可以立即持续执行的对齐闭环
1. **先跑基线诊断**：
   `python scripts/alignment_workbench.py --diagnose --out deliverables/alignment_workbench_report.json`
2. **按物理机制提出并验证候选尺子**（改 `src/png2svg/evaluator.py` 或新增独立诊断函数，保留原 `strict-e1b-conservative-v1` 不被污染）：
   - 方向 A：中间态线段匹配（多对一长度覆盖、容差 2px/3px/4px 消融、切分惩罚系数）
   - 方向 B：分层权重（82/18 建筑/结构 vs 50/50）与 `render_f1_1px` / `render_f1_0px` 替换 4px 饱和项
   - 方向 C：语义类分布对齐（以无监督统计的建筑/结构占比和图元密度作为域偏移参考，绝不偷看测试标签）
   - 方向 D：将 W9.2 (`56.16`) 正式纳入 `src/png2svg/evaluator.py` 的 `PLATFORM_ANCHOR_SETS` 与 `scripts/predict_platform_score.py`
3. **每次假设验证后必须**：
   - 在全部归档 SVG 目录（W7C / W8E / W9.1 / W9.2）上统一重算，禁止混用不同尺子版本的分数
   - 跑 `python -m pytest tests/test_alignment_workbench.py tests/test_platform_calibration.py -q`（改动 `evaluator.py` 时加跑相关评估测试）
   - 用 `python scripts/alignment_workbench.py --log-experiment "假设与结果摘要"` 记录到 `deliverables/alignment_experiments.jsonl`
4. **接入第 5、6、7... 个真实天池线上锚点**：
   每当我给你新的线上提交分后，立刻执行：
   ```bash
   python scripts/alignment_workbench.py --add-anchor \
     --version W9.3 --live-score <NEW_LIVE_SCORE> \
     --triple-eval deliverables/official_sample_w9_3_triple_eval.json \
     --sample-dir deliverables/official_sample_w9_3_oof_svgs \
     --prelim-dir deliverables/official_prelim_20_svgs_w9_3 \
     --prelim-health deliverables/prelim_health_w9_3.json \
     --out deliverables/alignment_workbench_report.json
   ```
   当 `n_anchors >= 6` 且通过 `LOOCV MAE <= 0.10` + `max_err <= 0.15` + 严格单调门禁时，才可宣告达成 **0.10 对齐精度**。

## 5. 硬性红线
- **严禁数据泄漏**：绝不可使用 `data/official_prelim_test/` 或 `data/floorplancad_blind_10/` 训练、调规则或拟合阈值。
- **保护基线包**：不要修改或覆盖 `deliverables/tianchi_532537_w9_1_submission.zip` 与 `w9_2` 包。
- **诚实汇报误差**：必须同时输出 `LOOCV MAE`、`max_abs_err`、每锚点残差和 `certification_blocker`，不得伪造窄区间。
- **不要擅自线上提交**：天池每日提交配额有限，需由我确认后提交。
