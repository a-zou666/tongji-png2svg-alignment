# 工程图纸矢量重建（PNG2SVG）· 005

根据 `input/drawing.png`，尽可能完整、准确地重建图中的几何、构件类别和文字，保存为可编辑的 `005.svg`。保持原图的形状、位置、连接关系和文字内容。

## 输出要求

画布为 4120×2403 像素，使用 `viewBox="0 0 4120 2403"`、`width="4120"`、`height="2403"`。坐标与输入 PNG 一致，左上角为原点 `(0, 0)`，X 轴向右，Y 轴向下。

只使用直线、圆弧、圆和文字四种对象。以下仅示范格式，坐标、文字和类别按输入图片填写：

```svg
<svg xmlns="http://www.w3.org/2000/svg" width="4120" height="2403" viewBox="0 0 4120 2403" stroke="black" stroke-width="1.5" fill="none">
  <line x1="100" y1="100" x2="200" y2="100" data-semantic-name="wall"/>
  <path d="M 200 100 A 40 40 0 0 1 240 140" data-semantic-name="single_leaf_door"/>
  <circle cx="100" cy="200" r="15" data-semantic-name="annotation"/>
  <text x="100" y="250" font-size="24" fill="black" stroke="none">KL1</text>
</svg>
```

矩形和折线用多条 `<line>`；每个 `<path>` 只表示一段完整圆弧，圆弧的两个半径相等。圆用 `<circle>`，重合线只需画一次。几何图元请使用深色细线描边（如 `stroke="black" stroke-width="1.5"`）并保持 `fill="none"`，避免圆或圆弧被实心填充；白色、透明或无有效描边与填充的元素会被视为不可见而忽略。几何位置容差为 4 像素；几何使用绝对像素坐标（所有坐标与半径属性均写纯数值，不带 `px` 后缀），几何和分组不使用 `transform`。

使用 `<text>` 重建文字，保留内容、字号（`font-size`）、位置及排布（SVG `<text>` 的 `y` 默认为文字基线，且须显式设置深色填充如 `fill="black"`，避免继承根元素的 `fill="none"` 导致文字不可见；字符中心位置容差为参考字高的 0.5 倍，字号须在参考字高的 0.5～2.0 倍内且字符朝向偏差不超过 30°）。同一条文字可以放在一个或多个 `<text>` 中。需要旋转文字时，将 `transform` 直接写在 `<text>` 元素上，例如 `<text x="100" y="100" font-size="24" fill="black" stroke="none" transform="rotate(90 100 100)">A</text>`；写在 `style` 或 CSS 样式表里的 `transform` 会使该文字被忽略。

配筋及管径等标注中的直径符号可写为 `Φ`、`φ`、`Ø`、`ø`、`⌀` 或 `%%131`。结构配筋中图面显示为 `A`、`B`、`C` 的钢筋级别符号（如 `6 B 25`、`12 C 8@200`），直接按图面字母写为 `<text ...>6B25</text>` 或替换为直径符号写为 `<text ...>6Φ25</text>` 均判正确，无需设置专用字体；普通文字和轴号中的 `A`、`B`、`C` 按原字母识别。

提交独立的 UTF-8 SVG 文件，根元素须声明 SVG 命名空间（见上例）。画布尺寸或 `viewBox` 不符、嵌入或引用图片等外部资源时，整题计 0 分。单个图元的格式错误只影响该图元；带变换的几何分组按整组忽略，其他合规内容继续评分。

图元匹配占 40%，构件类别占 30%，渲染几何匹配占 20%，文字匹配占 10%。

## 构件类别

根据图中实际内容选择下表类别，填写在每个几何元素的 `data-semantic-name` 中。例如，单开门填写 `data-semantic-name="single_leaf_door"`，混凝土柱填写 `data-semantic-name="concrete_column"`。构件的轮廓、构造线和表示其形态、方向或动作的符号归所属构件。

穿过图面、相互交叉的轴网线使用 `grid`。外围轴号圈及其引出线使用 `annotation` 或 `grid` 均可。尺寸标注、标高等公共符号使用 `annotation`；它们不属于下表的 30 个构件类别。其他未列出的对象及文字无需填写类别，仍需完整重建。请仅标注图中实际存在的目标类别，误标图中不存在的目标类别会计入类别平均分母。

| 图中对象 | 填写的类别 |
|---|---|
| 轴线轴网 | `grid` |
| 单开门 | `single_leaf_door` |
| 双开门 | `double_leaf_door` |
| 子母门 | `unequal_leaf_double_door` |
| 其他门（推拉门、人防门、卷帘门、旋转门等） | `other_door` |
| 电梯 | `elevator` |
| 楼梯 | `stairs` |
| 水槽 | `sink` |
| 小便池 | `urinal` |
| 马桶 | `toilet` |
| 浴缸 | `bathtub` |
| 蹲便器 | `squat_toilet` |
| 其他洁具设备 | `other_plumbing_fixture` |
| 排水（管道、排水沟、地漏） | `drain` |
| 桌子 | `table` |
| 椅子 | `chair` |
| 床 | `bed` |
| 沙发 | `sofa` |
| 洞口 | `opening` |
| 玻璃类（窗、幕墙） | `glass` |
| 墙（普通墙、剪力墙、玻璃墙） | `wall` |
| 混凝土柱及组合柱 | `concrete_column` |
| 钢柱 | `steel_column` |
| 混凝土梁 | `concrete_beam` |
| 钢梁 | `steel_beam` |
| 停车位 | `parking_space` |
| 基础（独立基础、条形基础、筏板、承台等结构基础，不含设备基础） | `foundation` |
| 桩 | `pile` |
| 钢筋 | `rebar` |
| 消防栓 | `fire_hydrant` |

## 说明与交付

初赛阶段请通过智能体或自动化程序独立生成结果，严禁人工描图、人工改图或针对特定赛题硬编码。将全部 20 道初赛题的结果文件（`001.svg` 至 `020.svg`）直接置于单个 ZIP 压缩包根目录下提交。
