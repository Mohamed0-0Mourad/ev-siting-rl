# Contributing Guide

We follow a lightweight 2-person Pull Request workflow to keep `main` green and reproducible at all times.

## Branching & Pull Request Workflow

1. **Never push directly to `main`** (after initial repository setup).
2. Always create a feature branch from an up-to-date `main`:
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/<feature-name>
   ```
3. Make your changes while respecting the invariants in [AGENTS.md](AGENTS.md) (keep all domain parameters in `configs/env_config.yaml`, use `EPSG:32636` for metric grid math, and seed entry points via `utils.seed.set_global_seed`).
4. Run the full test suite locally before committing:
   ```bash
   uv sync --locked --extra cpu
   uv run --extra cpu pytest -v
   ```
5. Push your branch and open a Pull Request targeting `main`:
   ```bash
   git push -u origin feat/<feature-name>
   ```
6. Wait for the GitHub Actions CI workflow (`.github/workflows/ci.yml`) to pass before merging into `main`.
