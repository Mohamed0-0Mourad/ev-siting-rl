# AGENTS.md — `ev-siting-rl` Project Invariants

This repository implements a lightweight, modular Reinforcement Learning decision-support prototype for sequential Dual-Tier EV Charging Station Siting & Sizing across West Cairo (`[30.9125, 29.9491, 31.0233, 30.0490]`).

## Core Invariants

1. **Python & Packaging (`uv`)**
   - Python **3.12** managed exclusively via `uv` (`uv sync`, `uv run ...`).
   - Keep dependencies lightweight and CPU-compatible so deterministic evaluation in Docker finishes in `< 5 min`.
   - Do **not** add RF propagation, DEM/2.5D height, NTRA regulatory filters, or heavy 3D rendering dependencies.

2. **Configuration-Driven Parameters**
   - All study-area bounds, $25 \times 25$ grid dimensions, charger tier specs (Tier 1 Level 2 AC vs. Tier 2 DC Fast), CAPEX parameters, reward weights, and random seeds must live in `configs/env_config.yaml` and be loaded through `core.config.load_config`.
   - Never hardcode domain constants or magic numbers inside environment, model, or data-source code.

3. **Spatial Coordinate System & Grid**
   - External coordinates use WGS84 (`EPSG:4326`); all metric grid math, catchment radii, and distances use **UTM Zone 36N (`EPSG:32636`)**.
   - The study area is discretized into a fixed **$25 \times 25$** row-major grid (`625` cells).
   - Processed grid layers are stored as deterministic `.npy` tensors accompanied by `manifest.json` via `utils.io.TensorStore`.

4. **RL Environment & Reproducibility**
   - The RL environment (`env.ev_env.EVSitingEnv`) is a pure NumPy / PyTorch in-memory `gymnasium.Env` with a discrete dual-tier action space (`2 * 625 = 1,250` actions) and explicit `action_masks()`.
   - Every training and evaluation entry point must call `utils.seed.set_global_seed(seed)` for deterministic `random`, `numpy`, and `torch` behavior.
