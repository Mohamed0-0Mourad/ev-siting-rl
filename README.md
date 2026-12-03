# Sequential EV Charging Station Siting & Sizing via Deep Reinforcement Learning

**Course:** DSAI 402 — Reinforcement Learning (Fall 2026)  
**Track:** Innovator / Entrepreneur Track  
**Study Area:** Sheikh Zayed & 6th of October, West Cairo (`[30.9125°E, 29.9491°N, 31.0233°E, 30.0490°N]`)

---

## Overview

Deploying public Electric Vehicle (EV) charging infrastructure is a budget-constrained, sequential decision-making problem: every new charger reshapes local unserved demand, cannibalizes nearby candidate sites, and incurs location-dependent electrical grid connection costs.

This repository provides a **Gymnasium-compatible spatial environment**, a **multi-source geospatial data pipeline**, and **Deep Reinforcement Learning agents** that jointly optimize **where to build** (siting) and **what capacity tier to install** (Level 2 AC vs. DC Fast Charging) across a $10\text{ km} \times 10\text{ km}$ West Cairo corridor discretized into a **$25 \times 25$ grid** ($625$ candidate zones).

---

## Key Features

- **Dual-Tier Siting & Sizing MDP:** Discrete action space ($2N = 1,250$ actions) selecting both candidate grid cell and charger tier (**Tier 1: Level 2 AC** vs. **Tier 2: DC Fast Charger**) with strict invalid-action masking.
- **Geospatial Data Pipeline:** Fuses **WorldPop (100m)** residential density, **Overture Maps** commercial/corridor POIs and land-use masks, **OpenChargeMap** existing stations, and **OpenStreetMap** power substations to estimate both demand and grid-connection CAPEX.
- **Model Lineup & Non-RL Baselines:**
  - *Baselines:* Random Valid Policy & Myopic Greedy Heuristic (marginal demand-to-CAPEX ratio).
  - *RL Agents:* Vanilla DQN, Double DQN (DDQN), CNN-DDQN, and CNN + Spatial Self-Attention DDQN.
- **Reproducible CPU Docker Evaluation:** Pre-trained weights and deterministic evaluation scripts run on CPU in under 5 minutes and export an interactive HTML deployment map.

---

## Quickstart

### Prerequisites
- Python **3.12** and [`uv`](https://docs.astral.sh/uv/)

### Setup & Verification
```bash
git clone https://github.com/Mohamed0-0Mourad/ev-siting-rl.git
cd ev-siting-rl
uv sync --locked
uv run pytest -v
```

---

## Repository Layout

```text
ev-siting-rl/
├── AGENTS.md               # Project architectural & reproducibility invariants
├── pyproject.toml          # Python 3.12 dependencies (managed by uv)
├── uv.lock                 # Deterministic dependency lockfile
├── configs/
│   └── env_config.yaml     # Study-area bbox, 25x25 grid, charger tiers, CAPEX, reward weights, seed
├── core/
│   ├── config.py           # Typed Pydantic configuration loader
│   └── geo.py              # BoundingBox & GridSpec in UTM Zone 36N (EPSG:32636)
├── utils/
│   ├── crs.py              # WGS84 <-> UTM 36N coordinate transforms
│   ├── io.py               # Deterministic .npy + manifest.json TensorStore
│   └── seed.py             # Global RNG seeding (random, numpy, torch)
├── sources/
│   └── base.py             # DataSource abstract contract outputting (25, 25) arrays
├── env/
│   └── ev_env.py           # EVSitingEnv Gymnasium skeleton with action_masks()
├── models/
│   └── base.py             # BaseSitingAgent abstract interface
├── data/
│   └── processed/          # Committed processed (25, 25) grid tensors & manifest
├── weights/                # Saved model checkpoints for offline CPU evaluation
├── outputs/                # Generated HTML maps & plots (transient outputs ignored)
└── tests/
    └── test_core_setup.py  # Core config, grid, TensorStore, seeding, and env tests
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for our branching and Pull Request workflow.
