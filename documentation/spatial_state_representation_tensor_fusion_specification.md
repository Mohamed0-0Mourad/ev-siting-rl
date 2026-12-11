# Spatial State Representation & Tensor Fusion Design

**Project:** `ev-siting-rl` — Sequential Dual-Tier EV Charging Station Siting & Sizing  
**Study Corridor:** Sheikh Zayed & 6th of October, West Cairo (`EPSG:32636`, $25 \times 25$ grid, $400\text{ m}$ resolution)  
**Pipeline Stage:** Stage 2 (`data/raw/<slug>/` $\rightarrow$ `data/processed/<slug>/`)

---

## 1. Architectural Overview

To enable fast, CPU-compatible reinforcement learning rollouts and leverage convolutional inductive biases without coupling the RL environment to heavy vector/raster GIS I/O, the normalized `EPSG:32636` artifacts in `data/raw/<slug>/` are fused once into a canonical $25 \times 25$ grid ($N = 625$ cells, cell area $A_{\text{cell}} = 160{,}000\text{ m}^2$).

At any decision step $t$, the agent observes an **$11 \times 25 \times 25$ `float32` tensor** $S_t \in [-1, 1]^{11 \times 25 \times 25}$ partitioned into:
* **7 Static Spatial Channels** (pre-computed once from `data/raw/<slug>/` and stored in `data/processed/<slug>/`).
* **4 Dynamic MDP State Channels** (updated in-memory at every step $t$ inside `EVSitingEnv`).

In addition, three unnormalized physical `(25, 25)` arrays (`initial_demand_raw`, `capex_tier1`, `capex_tier2`) and two initial station-count arrays (`init_tier1_count`, `init_tier2_count`) are exported so the simulator computes exact monetary CAPEX deductions and radial demand capture without opaque scaling artifacts.

---

## 2. Static Spatial Channels (7 Channels)

Every static feature is computed over cell $i \in \{1, \dots, 625\}$ in UTM Zone 36N (`EPSG:32636`) and normalized to $[0, 1]$ (or $[-1, 1]$ for CoordConv coordinates).

| Index | Channel Name | Upstream Raw Layer | Aggregation & Normalization Formula | Domain Rationale |
| :---: | :--- | :--- | :--- | :--- |
| **0** | `pop_norm` | `worldpop/population_counts_100m.tif` | $P_i = \sum_{p \in \text{cell}_i} \max(0,\, \text{pop}(p))$, scaled via $\frac{\log(1 + P_i)}{\max_j \log(1 + P_j)}$ | Captures residential overnight/neighborhood charging demand. Log-compression prevents dense urban spikes from squashing suburban compounds toward zero. |
| **1** | `poi_attractiveness` | `overture_places` | $\text{POI}_i = \sum_{k \in \text{cell}_i} w_{\text{cat}}(k) \cdot \text{conf}(k)$, min-max normalized to $[0, 1]$ | Captures destination charging demand at commercial, retail, institutional, healthcare, and fuel hubs where dwell times range from 30 to 180 minutes. |
| **2** | `road_corridor_density` | `overture_segments` | $L_i = \sum_{e \in \text{cell}_i} w_{\text{road}}(e) \cdot \text{len}(e \cap \text{cell}_i)$, min-max normalized to $[0, 1]$ | Captures corridor pass-through traffic flow and arterial accessibility (e.g., 26th of July Corridor, Waslet Dahshur), including `unclassified` and untagged local collector roads. |
| **3** | `building_coverage_ratio` | `augmented_buildings` | $B_i = \text{clip}\!\left(\frac{\text{Area}(\text{Buildings} \cap \text{cell}_i)}{A_{\text{cell}}},\, 0,\, 1\right)$ | Captures physical land saturation: moderate density indicates urban activity, whereas $B_i > 0.85$ indicates insufficient open lot/parking space and increases civil site-preparation cost. |
| **4** | `substation_proximity` | `overture_infrastructure` (`subtype == "power"`) | $G_i = 1 - \frac{\min(d_{\text{sub}}(i),\, d_{\max})}{d_{\max}} \in [0, 1]$ | Encodes proximity to electrical substations/transformers ($d_{\max} = 5{,}000\text{ m}$ default), governing medium-voltage trenching and transformer upgrade CAPEX. |
| **5** | `feasibility_mask` | `overture_water`, `overture_exclusions`, `augmented_buildings` | $M_i = \mathbb{I}\!\left(\text{ExclRatio}_i < \tau_{\text{excl}} \;\land\; B_i \le 0.85\right) \in \{0, 1\}$ | Hard zoning and physical buildability mask blocking water bodies, parks/schools, and over-saturated building footprints. |
| **6** | `coord_x` | `GridSpec` cell centroids | $X_{r,c} = \frac{2c}{24} - 1 \in [-1, 1]$ | **CoordConv** horizontal coordinate channel (*Liu et al., NeurIPS 2018*), breaking translational blindness so CNN filters distinguish western desert-edge arteries from eastern urban cores. |
| **7** | `coord_y` | `GridSpec` cell centroids | $Y_{r,c} = \frac{2r}{24} - 1 \in [-1, 1]$ | **CoordConv** vertical coordinate channel (*Liu et al., NeurIPS 2018*), enabling filters to localize north–south corridors (Sheikh Zayed vs. 6th of October). |

*(Note: `coord_x` and `coord_y` occupy two distinct channels, yielding 8 static tensors if counted individually, or 7 logical feature groups; see Section 5 for the exact 11-channel tensor index map.)*

---

## 3. Road Classification & Missing-Data Handling Policy

Open-source geospatial datasets in rapidly developing Egyptian urban corridors exhibit systematic tagging gaps—particularly **`unclassified` or missing road classes**, **null POI categories/confidences**, **WorldPop `NoData` cells**, and **sparse crowdsourced OpenChargeMap records**. Rather than dropping incomplete features or crashing on empty layers, the fusion pipeline enforces deterministic fallback rules:

### 3.1 Road Segment Weighting (`overture_segments`)
In OpenStreetMap and Overture Maps (`transportation/segment`), `road_class = "unclassified"` represents legitimate minor collector and local connector roads (not missing data), while `road_class = None` / `"unknown"` occurs on newly mapped compound roads. Both must be retained so new developments in Sheikh Zayed and 6th of October are not treated as roadless desert:

| Overture `road_class` Tier | Assigned Weight $w_{\text{road}}$ | Rationale |
| :--- | :---: | :--- |
| `motorway`, `trunk` | `1.00` | High-speed inter-city arteries and primary DC Fast Charging corridors. |
| `primary`, `secondary` | `0.70` | Major intra-city boulevards and commercial connectors. |
| `tertiary` | `0.40` | District distributor roads feeding neighborhood centers. |
| `unclassified` | `0.25` | Minor collector/connector roads linking residential compounds to arterial avenues; weighted above residential alleys so unlabelled collector roads still register corridor connectivity. |
| `residential`, `living_street`, `service` | `0.15` | Low-speed internal compound streets and parking access lanes. |
| `None`, `""`, `"unknown"`, or unrecognized string | `0.20` | Conservative fallback weight for untagged road segments (`subtype == "road"`), logged as a warning count in `manifest.json`. |
| `pedestrian`, `footway`, `steps`, `path`, `track`, `cycleway`, `bridleway` | `0.00` | Non-motorized segments excluded from vehicular EV charging demand. |

### 3.2 General Missing-Data & Edge-Case Fallbacks

1. **WorldPop `NoData` & Negative Values (`population_counts_100m.tif`):**
   * Constrained WorldPop 100 m rasters encode unsettled desert and non-built-up pixels as `NoData` (typically `-99999.0` or `NaN`).
   * All `NoData`, non-finite, or negative pixel values are explicitly masked to `0.0` prior to spatial point-in-cell summation so desert cells never corrupt grid totals with `NaN` or negative population.
2. **Overture Places (`overture_places`):**
   * **Missing `confidence`:** Null confidence values are imputed to a neutral prior (`0.75`) rather than zeroing out valid POIs.
   * **Missing `l0_category` / `basic_category`:** Categorized POIs use dwell-time weights:
     * *High-dwell / anchor hubs (`1.0`):* `shopping`, `automotive`, `health_and_medical`, `education`.
     * *Medium-dwell destinations (`0.6`):* `food_and_drink`, `lodging`, `arts_and_entertainment`, `business_and_professional_services`.
     * *Errand / general retail (`0.3`):* `retail` and any POI with a null/unrecognized category (`fallback = 0.3`).
3. **Building Footprints (`augmented_buildings` with Fallback Chain):**
   * Primary input is `augmented_buildings`. If missing or empty in `environment.gpkg`, the fusion pipeline falls back cleanly to `overture_buildings`, then `google_open_buildings`, and finally a zero-building prior ($B_i = 0.0$) with a warning recorded in `manifest.json`.
   * Overlapping building polygons within a single grid cell are dissolved (`unary_union`) before dividing by $A_{\text{cell}}$ so double-counted footprints never push $B_i > 1.0$.
4. **Power Infrastructure (`overture_infrastructure`):**
   * Distance $d_{\text{sub}}(i)$ is measured first to point/polygon centroids where `class` is `"substation"` or `"transformer"`.
   * If zero substations/transformers exist in the bounding box, fallback expands to all `subtype == "power"` features (`power_tower`, `power_line`). If `overture_infrastructure` is completely empty, $d_{\text{sub}}(i)$ defaults uniformly to $d_{\max} / 2$ (`2,500 m`) so CAPEX calculations remain finite and deterministic.
5. **Water & Exclusions (`overture_water`, `overture_exclusions`):**
   * If either layer is absent or empty in `environment.gpkg`, its blocked area fraction defaults to `0.0` (`feasibility_mask` remains `1.0` unless blocked by $B_i > 0.85$).
6. **Existing Chargers (`openchargemap_stations` + Overture Charging POIs):**
   * Existing stations are merged from `openchargemap_stations` and any charging POIs in `overture_places` (`basic_category` in `{"ev_charging_station", "charging_station"}`).
   * If both are empty (e.g., keyless offline fetch), `init_tier1_count` and `init_tier2_count` initialize to all zeros (pure greenfield baseline).
7. **Zero-Variance Normalization Guard:**
   * Every min-max or log-max normalization uses a safe denominator $\max(\text{arr}, \epsilon)$ with $\epsilon = 10^{-8}$ so an all-zero layer (e.g., in synthetic unit tests or sparse regions) produces an all-zero `float32` tensor rather than `NaN`.

---

## 4. Dynamic MDP State Channels (4 Channels)

Updated in-memory by `EVSitingEnv` at every step $t$ to preserve the Markov property as stations are deployed:

| Index | Channel Name | Formula at Step $t$ | Role in Policy Learning |
| :---: | :--- | :--- | :--- |
| **8** | `unserved_demand_norm` | $\tilde{D}_t(i) = \frac{D_t(i)}{\max_j D_{\text{base}}(j)} \in [0, 1]$ | Tracks remaining unserved demand after radial capture by existing stations and chargers placed in steps $0 \dots t-1$. |
| **9** | `tier1_ac_map` | $C^{(1)}_t(i) = \frac{n^{(1)}_t(i)}{C_{\max}} \in [0, 1]$ | Normalized density of Level 2 AC chargers in cell $i$ (initialized from existing Tier 1 stations). |
| **10** | `tier2_dcfc_map` | $C^{(2)}_t(i) = \frac{n^{(2)}_t(i)}{C_{\max}} \in [0, 1]$ | Normalized density of DC Fast Chargers in cell $i$ (initialized from existing Tier 2 stations). |
| **11** *(or 10 in 0-indexed 11-ch layout — see Section 5)* | `remaining_budget_plane` | $\beta_t(i) = \frac{\text{Budget}_t}{\text{Budget}_0} \cdot \mathbf{1}_{25 \times 25}$ | Broadcast scalar plane allowing convolutional layers to condition tier selection (expensive DCFC vs. lower-cost AC) on remaining CAPEX headroom. |

---

## 5. Canonical 11-Channel Observation Tensor Index Map

To keep the observation tensor strictly `11 x 25 x 25` (`float32`):

| Channel | Name | Source | Range |
| :---: | :--- | :--- | :---: |
| `0` | `pop_norm` | Static (`data/processed`) | $[0, 1]$ |
| `1` | `poi_attractiveness` | Static (`data/processed`) | $[0, 1]$ |
| `2` | `road_corridor_density` | Static (`data/processed`) | $[0, 1]$ |
| `3` | `building_coverage_ratio` | Static (`data/processed`) | $[0, 1]$ |
| `4` | `substation_proximity` | Static (`data/processed`) | $[0, 1]$ |
| `5` | `feasibility_mask` | Static (`data/processed`) | $\{0, 1\}$ |
| `6` | `coord_x` | Static (`data/processed`) | $[-1, 1]$ |
| `7` | `coord_y` | Static (`data/processed`) | $[-1, 1]$ |
| `8` | `unserved_demand_norm` | Dynamic (`EVSitingEnv`) | $[0, 1]$ |
| `9` | `placed_chargers_norm` *(or split AC/DC in 12-ch variant)* | Dynamic (`EVSitingEnv`) | $[0, 1]$ |
| `10` | `remaining_budget_plane` | Dynamic (`EVSitingEnv`) | $[0, 1]$ |

*(Note: If separating Tier 1 AC and Tier 2 DCFC into distinct dynamic channels, the observation tensor simply expands from `11 x 25 x 25` to `12 x 25 x 25`, configured dynamically via `env.observation_space.shape[0]` so CNN/Attention model architectures adapt automatically without hard-coded channel counts.)*

---

## 6. Simulator Physical Cost & Demand Arrays

Exported alongside the static channels in `data/processed/<slug>/` for physical environment transitions:

1. **Base Spatial Demand (`initial_demand_raw.npy`):**
   $$D_{\text{base}}(i) = S_{\text{demand}} \cdot \left(w_{\text{pop}} \cdot \text{pop\_norm}(i) + w_{\text{poi}} \cdot \text{poi\_attractiveness}(i) + w_{\text{road}} \cdot \text{road\_corridor\_density}(i)\right)$$
   At episode reset ($t = 0$), any pre-existing stations in `init_tier1_count` / `init_tier2_count` discount $D_{\text{base}}(i)$ using the radial exponential capture kernel $\eta_k \exp(-d_{ij} / \lambda_k)$ to yield the initial unserved demand $D_0(i)$.
2. **Tier-Specific Location CAPEX (`capex_tier1.npy`, `capex_tier2.npy`):**
   $$\text{CAPEX}_k(i) = C^{\text{base}}_k \cdot \left(1 + \alpha_{\text{site}} \cdot B_i\right) + \beta_{\text{grid}, k} \cdot d_{\text{sub}}(i), \quad k \in \{1, 2\}$$
   where $C^{\text{base}}_k$ is base equipment + civil installation cost, $\alpha_{\text{site}}$ scales civil works in dense built-up cells, and $\beta_{\text{grid}, k}$ captures distance-dependent feeder trenching and transformer upgrade costs.