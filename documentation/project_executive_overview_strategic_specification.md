# Project Executive Overview & Strategic Specification

**Course:** DSAI 402 — Reinforcement Learning (Fall 2026)  
**Institution:** Zewail City of Science and Technology (Department of Data Science & Artificial Intelligence)  
**Project Track:** **Innovator / Entrepreneur Track**  
**Team Structure:** 2 Undergraduate Students (DSAI)  
**Domain Mentor:** Dr. Ahmed Sayed Abdelsamea (Mathematical Optimization / Operations Research; Graduation Project Co-Supervisor)  

---

## 1. Executive Summary

This project develops an intelligent, Reinforcement Learning-based decision-support prototype for multi-phase urban Electric Vehicle (EV) charging network expansion across West Cairo (**Sheikh Zayed City** and **6th of October City**). By framing infrastructure rollout as a sequential decision-making process under capital expenditure (CAPEX) and electrical grid constraints, our system jointly determines **where** to locate new stations (siting) and **what charging tier** to deploy (sizing: neighborhood Level 2 AC hubs vs. highway DC Fast Chargers).

Beyond delivering a commercial prototype, feasibility memo, and pitch presentation for the Innovator Track, this project serves as a strategic architectural foundation for our upcoming **Multi-Objective Telecom Base Station Placement** graduation project.

---

## 2. Problem Statement

As EV adoption accelerates in Egypt, Charge Point Operators (CPOs) and master-planned urban developers face a high-stakes capital allocation challenge across growing urban corridors:

* **Spatial Demand Mismatch:** Charging demand is unevenly split between residential neighborhoods (overnight/long-dwell charging) and major arterial corridors or commercial hubs (rapid on-the-go charging).
* **Grid & Infrastructure Constraints:** Deploying high-power DC Fast Chargers far from electrical substations triggers prohibitive trenching and transformer upgrade expenses, while urban building footprints limit viable sites.
* **Limitations of Current Approaches:** Operators currently rely on ad-hoc real estate partnerships and myopic, single-step site selection. These static approaches cluster chargers in saturated retail hubs, cannibalize utilization across nearby stations, and misallocate budget across charger tiers.

---

## 3. Study Area & Spatial Scope

* **Target Region:** A $\sim 10\text{ km} \times 10\text{ km}$ urban corridor spanning the boundary between **Sheikh Zayed** and **6th of October** (`[30.9125°E, 29.9491°N, 31.0233°E, 30.0490°N]`).
* **Strategic Significance:** Captures high-traffic arterial highways (**26th of July Corridor** and **Waslet Dahshur**), dense residential compounds, commercial centers, fuel station clusters, and active competitor charging points.
* **Spatial Representation:** Modeled as a $25 \times 25$ grid of candidate zones ($\sim 400\text{ m}$ block resolution), with all physical, economic, and reward parameters decoupled in an external configuration file to support scenario testing and sensitivity analysis.

---

## 4. Targeted Problem Formulation

We formulate EV charging expansion as a **Constructive, Budget-Constrained Dual-Tier Siting and Sizing Markov Decision Process (MDP)**:

* **Sequential Decision Flow:** Starting from the existing charging landscape and a fixed deployment budget, the agent incrementally selects candidate zones and charger tiers step-by-step until the budget is exhausted.
* **State Representation:** Captures the remaining unserved charging demand across the city, location-specific installation and grid-connection costs for each charger tier, existing and newly placed stations, site buildability masks, and remaining budget.
* **Decision Space & Feasibility:** At each step, the agent chooses both a candidate zone and a power tier—**Tier 1 (Neighborhood Level 2 AC Hub)** for localized residential coverage or **Tier 2 (Corridor DC Fast Charger)** for wide-catchment highway/commercial throughput—subject to strict feasibility rules preventing invalid or over-budget placements.
* **Multi-Objective Trade-Off:** Each placement rewards newly captured unserved demand while penalizing total capital expenditure (hardware, site preparation, and electrical substation proximity/upgrade costs) and excessive overlap with existing stations.

---

## 5. Data Sources

The environment synthesizes four open geospatial and infrastructure datasets over the study area:

1. **WorldPop (100m Population Raster):** Provides baseline residential population distribution to estimate neighborhood charging demand.
2. **Overture Maps:** Supplies categorized places and road networks for trip-attraction demand, 2D building footprints and land-use exclusions for site suitability, water polygons, and power infrastructure for grid-distance calculations.
3. **Google Open Buildings V3:** Adds high-confidence 2D building footprints; these are spatially conflated with Overture footprints, retaining Google geometry for matched buildings and filling substantial Overture-only gaps.
4. **OpenChargeMap API:** Identifies existing public charging stations within the target corridor so the model optimizes expansion around real market supply. Fetching station data requires an OpenChargeMap API key.

### Data acquisition

Install dependencies with `uv sync --locked`, then fetch the sources in dependency
order with `uv run ev-fetch --source all`. WorldPop, Overture Maps, and Google Open
Buildings use public datasets and do not require API keys. Set
`OPENCHARGEMAP_API_KEY` in the shell or a local, untracked `.env` file to retrieve
OpenChargeMap stations; if no key is set, the source warns and caches an empty
response. Use `--force` to refresh the selected source's cache. See the
[data acquisition guide](data_acquisition.md) for individual-source commands,
caching, and output locations.

---

## 6. Implemented and Targeted Models & Evaluation Strategy

The current implementation aligns directly with DSAI 402 course foundations and
interpretable spatial deep-learning architectures. It is intentionally lightweight
and deterministic on CPU.

* **Non-RL Benchmarks:**
  * **Random Valid Policy:** Samples uniformly from the explicit valid-action mask.
  * **Reward Greedy Policy:** Scores each valid action using the exact immediate environment reward.
  * **Efficiency Greedy Policy:** Maximizes marginal demand per unit of CAPEX.
* **Implemented Deep RL Baseline:**
  * **Vanilla Action-Masked DFCN-DQN:** A 12-channel spatial network uses replicate-padded
    $3\times3$ convolutions, GroupNorm, SiLU, and dilations `(1,2,4)` to produce a
    1250-action Q map. Invalid Tier 1/Tier 2-cell actions receive `-1e9` in Q-value
    selection. Training uses warm-started states, replay, SmoothL1 regression,
    unclipped rewards, gradient clipping, and a hard-synchronized target network.
* **Targeted Future Extensions:**
  * **Double DQN (DDQN):** Replaces target-network greedy action selection with
    online-network action selection to reduce maximization bias.
  * **CNN + Spatial Attention:** Adds attention or transformer-style spatial mixing
    to capture corridor-scale dependencies beyond the dilated FCN receptive field.
  * **Other On-Policy or Actor-Critic Variants:** Optional Maskable PPO or related
    methods can compare policy-gradient control against vanilla value learning.

* **Warm-Start Protocol:** Training resets use $k\sim\mathrm{Uniform}\{1,\ldots,6\}$,
  while periodic and final evaluation use the canonical $k=0$ state, keeping the
  empty starting state unseen during training.
* **Evaluation Criteria:** Policies are compared on stations and Tier 1/Tier 2 balance,
  budget utilization and remaining budget, served/residual demand and coverage,
  demand per 100k spent, overlap penalty, and total reward. The unified CSV and
  synchronized GeoPackage/HTML/PNG artifacts support interpretable policy comparison.

---

## 7. Innovator Track Business Case & Deliverables

* **Target Customers:** Egyptian Charge Point Operators (such as **Infinity EV**, **Sha7en**, **ELSEWEDY Plug**, **IKARUS Grid**, and **Electra**) and large-scale real estate developers planning phased EV infrastructure.
* **Value Proposition:** Replaces guesswork and myopic site selection with a fast, data-driven rollout planner that maximizes network coverage per EGP/USD invested while avoiding grid-connection cost surprises and station cannibalization.
* **Scaling Pathway:** Future commercial deployment scales from static geospatial proxies to live charger utilization logs, telecom mobility flows, and utility feeder capacity data—directly bridging into our upcoming wireless infrastructure graduation project.
* **Key Course Deliverables:**
  * **Working Prototype & Reproducible Docker Image (Dec 14):** CPU-compatible container executing deterministic model evaluation and generating an interactive map visualization of optimal station placements.
  * **Final Package & Live Demo (Dec 20 & Weeks 14–15):** Comprehensive report, business feasibility memo, 15-minute pitch presentation, and domain validation from Dr. Ahmed Sayed Abdelsamea.