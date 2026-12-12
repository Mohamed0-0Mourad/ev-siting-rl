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
- **Geospatial Data Pipeline:** Fuses **WorldPop (100m)** residential density, **Overture Maps** places, roads, buildings, water and power infrastructure, **Google Open Buildings** 2D footprints, and **OpenChargeMap** existing charging stations.
- **Model Lineup & Non-RL Baselines:**
  - *Baselines:* Random Valid, Reward Greedy, and Efficiency Greedy policies.
  - *RL Agent:* Vanilla action-masked Dilated Fully Convolutional DQN (DFCN-DQN) with a spatial 1250-action Q-value map.
- **Training Without Canonical-State Leakage:** Training episodes begin with $k \sim \mathrm{Uniform}\{1,\ldots,6\}$ valid warm-start placements, while periodic and final evaluation always start from the canonical $k=0$ state.
- **Reproducible CPU Evaluation:** Canonical DFCN-DQN evaluation and all baselines run deterministically on CPU and export GeoPackage, HTML, PNG, CSV, and checkpoint artifacts.

---

## Quickstart

### Prerequisites
- Python **3.12** and [`uv`](https://docs.astral.sh/uv/)

### Setup & Verification
```bash
git clone https://github.com/Mohamed0-0Mourad/ev-siting-rl.git
cd ev-siting-rl
uv sync --locked --extra cpu
uv run --extra cpu pytest -v
```

PyTorch is an optional, mutually exclusive extra. Use `--extra cpu` for CPU
evaluation, or `uv sync --locked --extra cu132` for a CUDA 13.2 training setup.

### Fetching the geospatial data

The CLI stores raw downloads and normalized layers under `data/raw/<slug>/`; with the
default configuration, `<slug>` is `west-cairo-10km`. The ordered pipeline downloads
public datasets first, builds the augmented 2D building footprints, and fetches charger
locations last:

```bash
uv run ev-fetch --source all
```

To fetch or refresh one source, pass its name. For example, `--force` bypasses that
source's raw cache and re-downloads/re-extracts its input:

```bash
uv run ev-fetch --source overture
uv run ev-fetch --source google_open_buildings --force
```

The sources run in this order for `--source all`: `worldpop`, `overture`,
`google_open_buildings`, `augmented_buildings`, `openchargemap`. The first four use
public data and do not require API keys. `augmented_buildings` reads the Google and
Overture layers already written to the shared GeoPackage, so running it individually
requires those two sources to have completed first.

OpenChargeMap requires an API key to retrieve station data. Request a key from
[OpenChargeMap](https://openchargemap.org/site/develop/api) and set it in your shell:

```bash
export OPENCHARGEMAP_API_KEY="your-key"
uv run ev-fetch --source openchargemap
```

Alternatively, put `OPENCHARGEMAP_API_KEY=your-key` in a local `.env` file at the
repository root. Do not commit the key. If the key is missing, the source warns and
caches an empty station list; after adding a key, rerun with `--force` to replace that
cached empty response:

```bash
uv run ev-fetch --source openchargemap --force
```

Each successful source updates `data/raw/<slug>/manifest.json`; normalized vector
layers are stored in `environment.gpkg` in **EPSG:32636**. Downloaded source caches
live under `data/raw/<source>/<slug>/`. Fetching data does not generate processed
grid tensors. See the [data acquisition guide](documentation/data_acquisition.md)
for source details and troubleshooting.

### Processing tensors and previewing baseline rollouts

After fetching the raw inputs, fuse them into the 14 deterministic grid tensors and
run one or all non-RL baseline policies:

```bash
uv run ev-process
uv run ev-preview --policy all --seed 42
```

`ev-preview` also accepts `--policy random`, `--policy reward_greedy`, or
`--policy efficiency_greedy`. Each rollout writes `preview.gpkg`, `preview.html`,
and `preview.png` to `outputs/<slug>/<policy_name>/`; the GeoPackage is in

To generate the self-contained interactive satellite rollout explorer (`presentation_explorer.html`) with physical and normalized channel inspection across all policies:
```bash
uv run --extra cpu python -c "from env.rollout_explorer import export_presentation_explorer; export_presentation_explorer()"
```
**EPSG:32636**, and the HTML map is interactive in **WGS84**.

### Training and evaluating DFCN-DQN

Train the vanilla action-masked dilated convolutional DQN on warm-started episodes:

```bash
uv run --extra cpu ev-train --episodes 800 --seed 42 --warm-start-min 1 --warm-start-max 6 --utd 2 --eval-every 25 --device auto
```

For local CUDA training, install and run with the CUDA extra:

```bash
uv sync --locked --extra cu132
uv run --extra cu132 ev-train --episodes 800 --seed 42 --device auto
```

Training samples $k$ uniformly from `1..6` for every episode reset. Warm-start placements
are applied only before episode measurement begins: they change demand, budget, and charger
counts, but do not increment episode steps or reward. Evaluation callbacks use the canonical
`k=0` reset, so the exact initial state remains unseen during training.

Exploration decays linearly once per completed episode using
`training.epsilon_start`, `training.epsilon_end`, and
`training.epsilon_decay_episodes` in `configs/env_config.yaml`. Checkpoints are selected
by mean reward over the fixed warm-start validation batch; canonical `k=0` reward is the
tie-breaker. The default batch has six configured deterministic seeds for each `k=1..6`
(36 matched layouts total), and is reused at each evaluation checkpoint.

The main training artifacts are:

```text
weights/dfcn_dqn_best.pt
weights/dfcn_dqn_final.pt
outputs/<slug>/training/dfcn_dqn_seed<seed>.csv
outputs/<slug>/training/dfcn_dqn_curve.png
```

The diagnostic plot includes faint episode rewards, EMA and rolling-median/IQR smoothing,
a warm-`k`-centered view, and sampled canonical evaluation reward/coverage. Its sampling
stride and EMA span are configurable under `training.plot_eval_stride` and
`training.plot_eval_ema_span`. `env.training_plots.plot_training_diagnostics` also accepts
multiple seed CSVs to show mean ± standard-deviation envelopes.

Evaluate the best available checkpoint against every baseline on the canonical state and
the fixed warm-start batch:

```bash
uv run --extra cpu ev-eval --seed 42 --device cpu
```

The evaluator loads `weights/dfcn_dqn_best.pt` when present, otherwise
`weights/dfcn_dqn_final.pt`. It writes DFCN-DQN previews under
`outputs/<slug>/dfcn_dqn/` and the four-policy CSV comparison at
`outputs/<slug>/results_summary.csv`. Per-layout warm-start KPI rows are written to
`outputs/<slug>/results_per_layout.csv`. Paired reward comparisons are generated and saved
to `outputs/<slug>/stats_comparison.csv`; rerun them independently with:

```bash
uv run ev-stats
```

The paired report compares DFCN-DQN with each baseline on matched `(warm_k, layout_seed)`
pairs using paired Student's t and Wilcoxon tests, a 10,000-resample paired bootstrap
95% confidence interval, Cohen's $d_z$, and Holm-Bonferroni adjusted p-values. The
canonical `k=0` deployment benchmark remains a separate row in `results_summary.csv`.

See [Vanilla DFCN-DQN Design and Training](documentation/vanilla_dfcn_dqn.md)
for the network receptive field, Bellman target, replay format, masking, warm-start
protocol, and evaluation methodology.

---

## Repository Layout

```text
ev-siting-rl/
├── AGENTS.md               # Project architectural & reproducibility invariants
├── pyproject.toml          # Python 3.12 dependencies (managed by uv)
├── uv.lock                 # Deterministic dependency lockfile
├── configs/
│   └── env_config.yaml     # Environment, reward, training, validation, and plot settings
├── data/
│   ├── raw/                # Download caches, environment.gpkg layers, source manifest
│   └── processed/          # Reserved for processed (25, 25) grid tensors & manifest
├── documentation/
│   ├── data_acquisition.md # Fetch order, requirements, API key, cache behavior
│   ├── spatial_state_representation_tensor_fusion_specification.md
│   ├── vanilla_dfcn_dqn.md
│   └── project_executive_overview_strategic_specification.md
├── core/
│   ├── config.py           # Typed Pydantic configuration loader
│   └── geo.py              # BoundingBox & GridSpec in UTM Zone 36N (EPSG:32636)
├── utils/
│   ├── crs.py              # WGS84 <-> UTM 36N coordinate transforms
│   ├── io.py               # Raw GeoPackage/manifest and deterministic TensorStore I/O
│   └── seed.py             # Global RNG seeding (random, numpy, torch)
├── sources/
│   ├── base.py             # Common source ingestion contract
│   ├── overture.py         # Overture Maps vector layers
│   ├── google_open_buildings.py
│   ├── augmented_buildings.py
│   ├── worldpop.py
│   └── openchargemap.py
├── env/
│   ├── ev_env.py           # NumPy EVSitingEnv with action_masks()
│   ├── baselines.py        # Baseline policies and rollout recording
│   ├── preview.py          # GeoPackage, Folium, and Matplotlib previews
│   ├── rollout_explorer.py # Self-contained satellite rollout HTML explorer exporter
│   ├── validation.py       # Fixed warm-start layouts and paired rollout records
│   ├── statistics.py       # Paired tests, bootstrap intervals, and Holm correction
│   └── training_plots.py   # Smoothed, warm-k-centered, multi-seed diagnostics
├── models/
│   ├── base.py             # BaseSitingAgent abstract interface
│   ├── networks.py         # Dilated spatial action-map Q-network
│   └── dqn_agent.py        # Replay buffer and vanilla masked DQN
├── train.py                # ev-train entrypoint
├── evaluate.py             # ev-eval entrypoint
├── presentation_explorer.html # Self-contained interactive satellite rollout explorer
├── weights/                # Saved model checkpoints for offline CPU evaluation
├── outputs/                # Generated HTML maps & plots (transient outputs ignored)
└── tests/
    └── test_core_setup.py  # Core config, grid, TensorStore, seeding, and env tests
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for our branching and Pull Request workflow.
