# 交接文档：同济 PNG2SVG（天池 532537）— 切换 AI 软件续做

> 更新时间：2026-12-28 06:19。本文不含任何密钥、令牌、API 地址或凭据；接手者也**严禁**把任何此类内容写入仓库或对话。
> 沟通语言：简体中文。文件路径用可点击链接。

## 0. 五条说明（来自用户）
1. 项目**没有被舍弃**，继续冲榜。
2. 因额度原因，改在另一个 AI 软件上继续；本文就是交接材料。
3. 一切脱敏：文档、代码、提示词、日志里不得出现 API 地址、密钥、令牌。
4. 文档与后续工作**不涉及也不需要调用任何外部代码代理**，全部由接手的 AI 自己读代码、改代码、跑测试。
5. 下面如实写明：在做什么、做了什么、进度到哪、代码在哪。

## 1. 在做什么
- 赛事：第二届国际工程智能大赛 工程智能图模 CAD+ 赛道「工程图纸矢量重建（PNG2SVG）」，天池 532537。
- 任务：输入工程图纸 PNG，**自动**输出 SVG（平铺在 zip 顶层 `001.svg…020.svg`；仅 `<line>/<path A>/<circle>/<text>`；线宽固定 1.50；带 `data-semantic-name`）。
- 目标：把线上分从 **54.94** 提到榜单前列（前三约 91~93 分）。
- 工作区：`f:\bs_code\code\tongji-png2svg`（项目一，主战场）；`f:\bs_code\code\opencsg-yancheng-opc`（项目二，盐智工坊，已完成，`pytest` 230/230 通过，不要破坏）。
- Python：基础环境 `B:\school\huanjin\conda\python.exe`；训练/ML 环境 `B:\school\huanjin\conda\envs\zm\python.exe`。
- 每条 PowerShell 命令先清空代理：`$env:HTTP_PROXY=''; $env:HTTPS_PROXY=''; $env:ALL_PROXY=''`（不得走 10808）；PowerShell 5.1 不支持 `&&`。

## 2. 线上成绩与本地尺子
| 版本 | 线上实测 | 本地 strict | 本地 official |
| --- | --- | --- | --- |
| W7C | 54.22 | 56.276 | 86.306 |
| W8E | 54.39 | 57.856 | 84.489 |
| W9.1 | **54.94**（今日 04:11，最佳） | 58.780 | 86.141 |

- 结论：`official`/`legacy` 是点云覆盖尺子，虚高约 31 分且与线上不单调；**`strict`（一对一图元、端点容差 4px）才是线上尺子的同族**，只高约 3.8 分。
- 校准工具：[evaluator.py](file:///f:/bs_code/code/tongji-png2svg/src/png2svg/evaluator.py)（`evaluate_svg_pair_strict`、`evaluate_svg_pair_platform`、`calibrate_platform_score`）、[predict_platform_score.py](file:///f:/bs_code/code/tongji-png2svg/scripts/predict_platform_score.py)、[test_platform_calibration.py](file:///f:/bs_code/code/tongji-png2svg/tests/test_platform_calibration.py)。三锚点回测预测误差 ≤0.19。
- 评测脚本：[eval_dual_ruler.py](file:///f:/bs_code/code/tongji-png2svg/scripts/eval_dual_ruler.py)；基线结果 [official_sample_w9_1_triple_eval.json](file:///f:/bs_code/code/tongji-png2svg/deliverables/official_sample_w9_1_triple_eval.json)。

## 3. 找到的 4 个 strict 大失分根因（Wave-9.2 的修复目标）
1. 圆弧 `sweep` 方向：官方参考 2926/2926 条都是 `sweep=0`，我们输出里 44% 是 `sweep=1`。
2. 门扇圆弧在交汇尖点被截短 8~9px（超 4px 容差）。
3. 轴网 `grid` 把两端轴号引线（应为 `annotation`）并成一整根；`001/003/005` 的 grid strict 为 0。
4. 嵌入窗把连续外墙线切碎（参考里外墙边线是整根 `wall`，只有窗扇线是 `glass`）；外框梁在柱位被切断。
另：盲测域偏移（空心梁格误判柱、无字圆餐桌误判柱、车位内汽车轮廓误判墙、稀疏图 OCR 召回低）。

## 4. 已做了什么（Wave-9.2，已落盘，工作区**没有 git**，注意自行备份）
| 内容 | 文件 | 状态 / 已测数据 |
| --- | --- | --- |
| 圆弧统一 `sweep=0`、反向去重 | [svg_writer.py](file:///f:/bs_code/code/tongji-png2svg/src/png2svg/svg_writer.py) | 完成；`001/003` 输出圆弧 `sweep=1` 为 0 |
| 门扇精确 90° 弧替换 | [semantics_doors.py](file:///f:/bs_code/code/tongji-png2svg/src/png2svg/semantics_doors.py) | 完成；`001` 双开门 0.280→0.854，单开门 0.687→1.0；`003` 双开 0.291→0.594，单开 0.399→1.0 |
| 轴号引线/grid 切分、嵌入窗不断外墙 | [semantics.py](file:///f:/bs_code/code/tongji-png2svg/src/png2svg/semantics.py)、[semantics_walls_glass.py](file:///f:/bs_code/code/tongji-png2svg/src/png2svg/semantics_walls_glass.py) | 已落盘；`001` strict 58.74→66.02，`003` 62.69→66.63；**`003` 的 wall 0.598→0.436、glass 0.779→0.610、vector 0.533→0.487 有回落，待修** |
| 连续外框梁、空心楼板跨/边缘轴圈禁判柱 | [semantics_structural.py](file:///f:/bs_code/code/tongji-png2svg/src/png2svg/semantics_structural.py) | 已落盘；`008` 69.81→71.26 |
| 无字圆餐桌+放射椅、车位区域、OCR 伪文本抑制 | [semantics_furniture.py](file:///f:/bs_code/code/tongji-png2svg/src/png2svg/semantics_furniture.py)、[semantics_circulation.py](file:///f:/bs_code/code/tongji-png2svg/src/png2svg/semantics_circulation.py)、[ocr_engine.py](file:///f:/bs_code/code/tongji-png2svg/src/png2svg/ocr_engine.py) | 已落盘；**未验证** `009 text_f1≥0.768`、`010 text_f1≥0.775`、`004/005` |
| 新增测试 | `tests/test_*_w92.py`、`tests/test_qual_a01…b06_*.py`（共约 22 个） | 部分跑过；**需全量 pytest 复核** |

> 注意：上表数据是 04:50 前后的抽测；其后 `semantics.py / semantics_structural.py / semantics_furniture.py / semantics_circulation.py / ocr_engine.py / semantics_walls_glass.py` 又被改过（05:04~05:12），**必须重新评测，勿直接信上表数字**。
> `tests/test_qual_*` 是补充的回归测试；若发现某个测试在写错/过拟合，直接修正或删除，不要为通过而改 `src`。

## 5. 进度（到哪了）
- [x] 本地平台校准器、4 个根因定位
- [x] Wave-9.2 主要代码已落盘并通过各自的单测
- [ ] **全量 pytest**（基础环境 `0 failed`；`zm` 环境跑 `tests/test_primitive_ml.py tests/test_platform_calibration.py`）
- [ ] 修复 `003` 的 wall/glass/vector 回落；复核 `006~010`、`004/005`、`009/010` OCR 不回退
- [ ] 零泄漏 OOF 重训 → `deliverables/oof_train_w9_2.json`、`deliverables/official_sample_w9_2_oof_svgs`
- [ ] Tier1：`deliverables/official_sample_w9_2_triple_eval.json`，要求 strict **> 58.78**
- [ ] Tier2：FloorPlanCAD dev_20 / blind_10 不退化（W9.1：0.5263 / 0.5029）
- [ ] Tier3：生成初赛 20 张 SVG、overlay、`prelim_health_w9_2.json`、打包 `deliverables/tianchi_532537_w9_2_submission.zip`，并抽看 `001/004/011/013/016` overlay
- [ ] `predict_platform_score.py` 预测分必须 **> 54.94** 才可提交
- [ ] 今日第 2 次提交

## 6. 提交额度
今日已提交 1 次（剩 2/3）。**最多再提交 1 次，必须保留最后 1/3**；若页面剩余 < 2 就不要提交。提交用浏览器自动化（ego-browser）：先读其 SKILL.md、运行 `ego-browser skill`，不得关闭用户标签页，遇登录/验证码立即交还用户。

## 7. 铁律
- **零数据泄漏**：`data/official_prelim_test`、`data/preliminary_20`、`data/prelim_20`、`data/floorplancad_blind_10` 绝不能用于训练、调参或写图号/尺寸特判。OOF 重训用 `PNG2SVGPipeline(enable_primitive_ml=False)` 生成特征。
- 不要把「自己打的分」当成绩；以 strict 本地分 + 线上分为准，且说明与线上的差距来源。
- 保持 W9.1 提交包 `deliverables/tianchi_532537_w9_1_submission.zip` 不动，作为可回滚基线。
- 不写任何密钥/地址/凭据。

## 8. 接手后第一步建议
1. 先备份 `src/` 与 `tests/`（无 git）。
2. 跑全量 pytest，记录失败项。
3. 用 `eval_dual_ruler.py` 对 `official_sample` 重新三尺评测，对照 W9.1 基线逐图逐类找回落（尤其 `003`）。
4. 修到 strict 稳定高于 58.78 后，再走第 5 节剩余清单。
