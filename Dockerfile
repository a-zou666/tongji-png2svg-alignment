# Offline-ready container image for Tongji IAIE / Tianchi 532537 (tongji-png2svg)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install runtime dependencies.
# For strictly air-gapped builds, mount or copy a pre-fetched wheelhouse into /wheels
# and pass: --build-arg PIP_EXTRA_ARGS="--no-index --find-links=/wheels"
ARG PIP_EXTRA_ARGS=""
COPY pyproject.toml README.md /app/
COPY src /app/src
COPY scripts /app/scripts

RUN pip install ${PIP_EXTRA_ARGS} \
      "numpy>=1.26" \
      "scipy>=1.11" \
      "Pillow>=10.0" \
      "lxml>=5.0" \
      "httpx>=0.27" \
 && pip install --no-build-isolation --no-deps .

# Optional intranet environment defaults (override at runtime via -e)
ENV PNG2SVG_INPUT_DIR="/data/input" \
    PNG2SVG_OUTPUT_DIR="/data/output" \
    PNG2SVG_VLM_MODEL="qwen2.5-vl-72b-instruct"

ENTRYPOINT ["python", "-m", "png2svg.cli"]
CMD ["--help"]
