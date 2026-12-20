FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /usr/local/bin/uv

ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra cpu --no-cache
RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 libquadmath0 \
    && rm -rf /var/lib/apt/lists/*


COPY core/ ./core/
COPY env/ ./env/
COPY models/ ./models/
COPY sources/ ./sources/
COPY utils/ ./utils/
COPY train.py evaluate.py ./
COPY configs/ ./configs/
COPY data/processed/west-cairo-10km/ ./data/processed/west-cairo-10km/
COPY weights/dfcn_dqn_best.pt ./weights/dfcn_dqn_best.pt
COPY outputs/west-cairo-10km/training/dfcn_dqn_curve.png ./training_artifacts/dfcn_dqn_curve.png
COPY outputs/west-cairo-10km/training/dfcn_dqn_seed42.csv ./training_artifacts/dfcn_dqn_seed42.csv
COPY docker/entrypoint.py ./docker/entrypoint.py

RUN uv sync --frozen --no-dev --no-editable --extra cpu --no-cache \
    && chmod -R a+rX /app \
    && useradd -m -u 10001 runner

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/cache \
    TORCH_HOME=/tmp/torch \
    HF_HOME=/tmp/hf \
    NUMBA_CACHE_DIR=/tmp/numba

EXPOSE 8000
USER runner
ENTRYPOINT ["python", "/app/docker/entrypoint.py"]
