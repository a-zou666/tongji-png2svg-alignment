# tongji-png2svg

**工程图纸栅格转矢量重建流水线**（同济大学 IAIE / 天池大赛 `532537`）  
**Offline-First Engineering CAD Drawing PNG-to-SVG Reconstruction Pipeline** (Tongji IAIE / Tianchi Competition `532537`).

---

## 1. 赛事规则与零分红线 / Competition Rules & Zero-Score Disqualifiers

Every output SVG must satisfy **all** Tianchi `532537` structural constraints:

- **Allowed primitives only**: `<line>`, `<path>` (single constant-radius circular arc `M x1 y1 A r r 0 [01] [01] x2 y2`), `<circle>`, `<text>`.
- **Exact root metadata**: `xmlns="http://www.w3.org/2000/svg"`, `width="W"`, `height="H"`, `viewBox="0 0 W H"` matching the input PNG dimensions.
- **30 official semantic labels** (`data-semantic-name`): `grid`, `single_leaf_door`, `double_leaf_door`, `unequal_leaf_double_door`, `other_door`, `elevator`, `stairs`, `sink`, `urinal`, `toilet`, `bathtub`, `squat_toilet`, `other_plumbing_fixture`, `drain`, `table`, `chair`, `bed`, `sofa`, `opening`, `glass`, `wall`, `concrete_column`, `steel_column`, `concrete_beam`, `steel_beam`, `parking_space`, `foundation`, `pile`, `rebar`, `fire_hydrant` (plus general `annotation`).
- **Zero-score disqualifiers (严禁触发)**:
  1. XML parse error.
  2. Missing/invalid `xmlns` or mismatched `width` / `height` / `viewBox`.
  3. Embedded raster images (`<image>`, `href`, `xlink:href`, `data:image`, `base64`).
  4. `<g transform="...">` or CSS `transform`/`rotate` inside `<text style="...">`.
- **Flat submission ZIP**: `<id>.svg` directly at ZIP root (e.g. `001.svg` .. `020.svg`), **no outer wrapper directory**.

## 2. 官方评分公式 / Official 4-Metric Scoring Formula

\[
\text{Total} = 100 \times \bigl(0.40 \cdot \text{Vector F1} + 0.30 \cdot \text{Semantic Macro-F1} + 0.20 \cdot \text{Render F1} + 0.10 \cdot \text{Text F1}\bigr)
\]

- **Vector F1 (40%)**: Point-cloud precision/recall (4 px tolerance, 2 px sampling step) across all geometric primitives.
- **Semantic Macro-F1 (30%)**: Mean per-class geometric F1 over the union of predicted and ground-truth semantic classes (false-positive classes are penalized heavily).
- **Render F1 (20%)**: Rasterized geometry F1 with a 4 px disk dilation tolerance.
- **Text F1 (10%)**: Character-level matching with rebar symbol normalization (`Φ`/`φ`/`Ø` → `B`), position, font-size, and rotation angle checks.

## 3. 架构流程 / Pipeline Architecture

```mermaid
flowchart LR
    A["input/drawing.png + optional instruction.md"] --> B["preprocess_drawing"]
    B --> C["parse_instruction (actual W x H)"]
    B --> D["extract_geometric_primitives"]
    D --> E["refine_topology"]
    B --> F["recognize_texts (offline OCR)"]
    E --> G["classify_semantics (+ optional local VLM)"]
    F --> G
    C --> G
    G --> H["write_canonical_svg"]
    H --> I["validate_svg + auto-sanitize"]
    I --> J["flat submission.zip"]
```

## 4. CLI 使用指南 / CLI Usage

Install locally (offline-safe, zero heavy ML frameworks):

```powershell
pip install --no-build-isolation --no-deps .
```

Or run directly with `PYTHONPATH=src`:

```powershell
# Single drawing reconstruction
python -m png2svg.cli reconstruct --input path\to\drawing.png --instruction path\to\instruction.md --out out.svg

# Batch reconstruct a dataset directory (<id>/input/drawing.png)
python -m png2svg.cli batch --dataset path\to\dataset --out-dir path\to\pred_svgs

# Evaluate predictions against reference.svg files
python -m png2svg.cli evaluate --pred-dir path\to\pred_svgs --ref-dir path\to\dataset --json-out eval.json

# Package a strictly flat and verified submission.zip
python -m png2svg.cli package --svg-dir path\to\pred_svgs --out-zip submission.zip --expected-count 20

# Generate a synthetic benchmark dataset (architectural + structural plans)
python -m png2svg.cli generate-dataset --out-dir bench --count 10 --seed 42
```

## 5. 初赛提交 / Preliminary Submission

```powershell
python scripts/run_preliminary_submission.py `
  --dataset path\to\preliminary_dataset `
  --out-dir outputs\preliminary_svgs `
  --zip outputs\submission.zip `
  --expected-count 20 `
  --json-out outputs\eval_summary.json
```

If `reference.svg` files exist, per-problem and mean scores across all 4 official metrics are printed alongside the 0-violation count. The script strictly never reads `reference.svg` during reconstruction.

## 6. 决赛离线封闭部署 / Air-Gapped Semifinal Deployment

Build the Docker image (for air-gapped environments, pass pre-fetched wheels via `PIP_EXTRA_ARGS`):

```bash
docker build -t tongji-png2svg:latest .
```

Run inside the air-gapped environment without internet access (set `PNG2SVG_VLM_API_BASE` only if a local OpenAI-compatible VLM server such as vLLM/Qwen2.5-VL is available):

```bash
docker run --rm \
  -e PNG2SVG_INPUT_DIR=/data/input \
  -e PNG2SVG_OUTPUT_DIR=/data/output \
  -e PNG2SVG_ZIP_PATH=/data/output/submission.zip \
  -e PNG2SVG_VLM_API_BASE=http://local-vlm.example:8000/v1 \
  -e PNG2SVG_VLM_API_KEY="" \
  -e PNG2SVG_VLM_MODEL=qwen2.5-vl-72b-instruct \
  -v /host/data:/data \
  --entrypoint python \
  tongji-png2svg:latest \
  scripts/run_intranet_semifinal.py
```

If `PNG2SVG_VLM_API_BASE` is unset or unreachable, the pipeline automatically falls back to pure deterministic offline reconstruction with zero errors.
