# Vanilla Dilated Fully Convolutional DQN

**Issue:** #5  
**Branch:** `feat/5-vanilla-dfcn-dqn`  
**Method:** Action-masked vanilla DQN with a dilated fully convolutional spatial Q-head

## 1. Decision problem

`EVSitingEnv` is a constructive, budget-constrained dual-tier Markov decision process
over a fixed $25 \times 25$ UTM 36N grid. One observation is a float32 tensor
$s_t \in [-1,1]^{12 \times 25 \times 25}$ containing eight static spatial channels
and four dynamic channels:

* channels 8-10: normalized residual demand and Tier 1/Tier 2 charger counts;
* channel 11: remaining budget as a broadcast scalar plane;
* demand, CAPEX, and counts are the MDP state, not part of a flattened network input.

An action is encoded as

$$
a = 625\,t + i,\qquad t\in\{0,1\},\ i\in\{0,\ldots,624\},
$$

where $t=0$ denotes Level 2 AC and $t=1$ denotes DC Fast Charging. Row and column are
therefore $r=\lfloor i/25\rfloor$ and $c=i\bmod25$. Invalid actions are masked by
buildability, the per-cell charger limit, and remaining budget.

The immediate reward is

$$
R_t =
w_d \frac{m_t}{D_{\max}}
-w_c \frac{C_t}{B_0}
-w_o O_t,
$$

where $m_t$ is marginal unserved demand captured by the selected tier's kernel,
$C_t$ is location-specific CAPEX, $B_0$ is the initial budget, and $O_t$ is
episode-captured demand that the candidate kernel overlaps again.

## 2. Warm-start training protocol

The canonical reset, `EVSitingEnv.reset(options=None)`, initializes the state from
existing chargers and the initial demand, budget, and empty newly placed-charge maps.
It is the $k=0$ state used for official and periodic evaluation.

Training may request:

```python
env.reset(seed=seed, options={"warm_start_range": (1, 6)})
```

For each warm-started episode, the environment samples

$$
k \sim \mathrm{Uniform}\{k_{\min},k_{\min}+1,\ldots,k_{\max}\}.
$$

At most $k$ valid random placements are applied using the same internal placement
transition as `step()`:

1. sample uniformly from `action_masks()`;
2. deduct location and tier CAPEX;
3. multiply residual demand by $(1-K_t[:,i])$;
4. increment tier counts and per-cell station counts;
5. stop early if no valid action remains.

Warm-start placements are deliberately excluded from `step_count` and
`total_reward`; they are only a changed reset distribution. Thus, after a warm start,
the episode's measured placement steps still begin at zero and follow the normal MDP
termination rule. The canonical $k=0$ state is never used as a warm-started training
reset and remains reserved for validation and final comparison.

This protocol exposes the network to multiple levels of demand depletion and budget
headroom while preventing data leakage of the exact empty-state rollout distribution
into the training reset distribution.

## 3. DFCN architecture

`DilatedFCNQNetwork` preserves spatial structure instead of flattening grid features:

```text
12x25x25 observation
  -> Conv2d(12,32,3), replicate padding
  -> GroupNorm(4,32)
  -> SiLU
  -> Conv2d(32,64,1)
  -> residual dilated block, dilation 1
  -> residual dilated block, dilation 2
  -> residual dilated block, dilation 4
  -> Conv2d(64,32,1)
  -> SiLU
  -> Conv2d(32,2,1)
  -> reshape (B,1250)
```

Each residual block uses:

```text
x + Conv3x3(dilation) -> GroupNorm(8) -> SiLU
  -> Conv3x3(dilation) -> GroupNorm(8)
  -> SiLU
```

Replicate padding avoids artificial spatial boundaries at the grid edge. The three
dilations use receptive-field radii of 1, 2, and 4, producing a cumulative
$17\times17$ receptive field (`(3x3)` effective span under three block pairs). No
pooling is used, so every output cell remains aligned to one candidate grid cell.

The final two channels are reshaped to the action order:

* channel 0: Tier 1 actions at indices `0..624`;
* channel 1: Tier 2 actions at indices `625..1249`.

The network exposes raw Q-values, masked Q-values with invalid entries set to
`-1e9`, and deterministic masked greedy selection.

## 4. Vanilla DQN target

The agent stores online and target copies of the DFCN. It uses vanilla single-network
DQN action selection for the target; it does not implement Double DQN.

For a replay transition $(s_t,a_t,r_t,s_{t+1},d_t,m_{t+1})$, the target is

$$
y_t =
r_t +
\gamma(1-d_t)
\begin{cases}
\max_{a'\,:\,m_{t+1}(a')=1}
Q_{\text{target}}(s_{t+1},a'), & m_{t+1}\neq\mathbf0,\\
0, & m_{t+1}=\mathbf0.
\end{cases}
$$

Invalid next-state actions are masked before the maximum. If no next action is valid,
the bootstrapped continuation is zero rather than propagating `-1e9`.

The replay buffer capacity is 25,000 transitions and stores:

* observation `(12,25,25)`;
* integer action;
* unclipped reward;
* next observation;
* terminal/done float;
* next action mask `(1250,)`.

Training uses:

* discount $\gamma=0.99$;
* AdamW learning rate $3\times10^{-4}$;
* weight decay $10^{-4}$;
* batch size 64;
* SmoothL1/Q regression loss;
* gradient norm clipping at 1.0;
* hard target-network synchronization every 500 gradient steps;
* unclipped continuous rewards.

## 5. Action selection and training schedule

The policy mixes exploration and exploitation through an episode-indexed linear
schedule. For zero-based episode index $e$:

$$
\epsilon_e = \max\left(\epsilon_{\min},
\epsilon_{\max} -
(\epsilon_{\max}-\epsilon_{\min})\frac{e}{E_{\text{decay}}}\right),
$$

with configured defaults `epsilon_start=1.0`, `epsilon_end=0.05`, and
`epsilon_decay_episodes=550`. The active value remains fixed throughout an episode;
it is advanced once after the episode completes. With probability $\epsilon$, actions
are sampled uniformly from `flatnonzero(action_masks())`; otherwise the online network
selects the highest masked Q-value.

The default training schedule is 800 episodes and two gradient updates per
environment step after 500 replay warmup transitions (`--utd 2`). Training transitions
can come from the warm-start reset distribution, but replay content and network updates
contain no separately learned environment model.

At every `--eval-every` interval, the agent is evaluated greedily with `epsilon=0.0`
on the canonical reset (`options=None`) and on a fixed robustness batch. By default,
the batch uses six deterministic seeds for each `k=1..6`, for 36 layouts; the configured
seed list is reused without advancing the training RNG. `k=0` remains excluded from
training and is reported as the separate canonical deployment scenario. Checkpoint
selection maximizes mean reward across the warm-start batch, breaking ties with canonical
reward. The final network is always saved to `weights/dfcn_dqn_final.pt`.

Training writes:

* `outputs/<slug>/training/dfcn_dqn_seed<seed>.csv`;
* `outputs/<slug>/training/dfcn_dqn_curve.png`, with raw rewards, EMA (span 30),
  rolling median/IQR (window 35), a warm-`k`-centered diagnostic, and sampled canonical
  reward/coverage;
* best and final weights under `weights/`.

The evaluation plot sampling stride and EMA span are controlled by
`training.plot_eval_stride` (default 50) and `training.plot_eval_ema_span` (default 4).
The plotting helper accepts multiple per-seed training CSVs and displays mean ± SD
envelopes for smoothed training and evaluation curves.

## 6. Canonical evaluation and comparison

`ev-eval --device cpu` constructs the DFCN-DQN and loads
`weights/dfcn_dqn_best.pt` if it exists, otherwise `weights/dfcn_dqn_final.pt`.
All policies run a canonical $k=0$ rollout:

1. `dfcn_dqn`;
2. `random`;
3. `reward_greedy`;
4. `efficiency_greedy`.

The canonical deployment rollouts do not receive warm-start placements. The separate
paired robustness batch starts each policy from the same fixed warm-start layout for a
given `(warm_k, layout_seed)`. The unified
`outputs/<slug>/results_summary.csv` contains canonical station counts and tier mix,
budget utilization, initial/residual demand, demand coverage, demand per 100k spent,
overlap penalty, and total reward, with warm-batch mean/std KPI columns.

The paired warm-layout results are exported to `outputs/<slug>/results_per_layout.csv`
with one row per policy and matched `(warm_k, layout_seed)` start. Its columns are
`policy`, `warm_k`, `layout_seed`, `steps`, `tier1_count`, `tier2_count`,
`budget_remaining`, `coverage_pct`, `captured_demand`, `overlap_penalty`, and
`total_reward`. The `ev-stats` command compares paired `total_reward` differences
between DFCN-DQN and each baseline using paired Student t-tests, Wilcoxon signed-rank
tests, 10,000-resample paired bootstrap 95% confidence intervals, and Cohen's $d_z$.
Holm-Bonferroni correction is applied across the three baseline comparisons separately
for the t-test and Wilcoxon p-values. Results are saved to
`outputs/<slug>/stats_comparison.csv`; evaluation also generates this file automatically.

The DFCN-DQN rollout additionally exports synchronized:

* `outputs/<slug>/dfcn_dqn/preview.gpkg`;
* `outputs/<slug>/dfcn_dqn/preview.html`;
* `outputs/<slug>/dfcn_dqn/preview.png`.

The GeoPackage preserves EPSG:32636, while HTML uses WGS84 for Leaflet/Folium
display. Existing and newly placed stations, catchment radii, shared demand
color scales, and the KPI dashboard remain synchronized with the CSV and rollout
trajectory.

## 7. Reproducibility and limitations

`set_global_seed(seed)` seeds Python, NumPy, and PyTorch. `EVSitingEnv` also uses
Gymnasium's NumPy RNG for environment warm starts and resets. The replay and agent
classes use independent NumPy and Torch RNG streams where applicable.

This implementation is an initial vanilla value-based spatial baseline, not a
guaranteed production policy. Its limitations include:

* substantial Q-value scale and training sensitivity;
* no prioritized replay or distributional value decomposition;
* no Double DQN target;
* no curriculum beyond uniform warm-start sampling;
* no learned world model or uncertainty estimate;
* no neural-network training dependence on GeoPandas, Rasterio, or Matplotlib.

## 8. Architectural Rationale and IEEE References

`DilatedFCNQNetwork` is fixed by the submitted implementation (`feat/5-vanilla-dfcn-dqn`) and is justified as a spatial value-based baseline:

* **Spatial action alignment:** Preserving the $25\times 25$ grid without strided pooling and ending with a `1x1` spatial Q-head aligns Tier 1 (`0..624`) and Tier 2 (`625..1249`) Q-values directly to candidate cells, following dense spatial action-map formulations [1], [2].
* **Multi-scale catchment coverage:** Stacking dilated $3\times 3$ residual blocks (`dilation = 1, 2, 4`) with `replicate` padding yields a $17\times 17$ receptive field without downsampling or edge-clipping artifacts [3], [4].
* **Coordinate-aware convolutions:** Including spatial coordinate planes helps shared convolutional filters distinguish boundary and corridor contexts despite translation invariance [5].
* **Invalid action masking:** Masking invalid actions (`-1e9`) before selection—and zeroing continuation targets when $m_{t+1} = \mathbf{0}$—enforces zoning, capacity, and budget constraints [6].
* **Off-policy stability:** `GroupNorm` stabilizes feature normalization across variable replay batches [7], paired with experience replay and hard target-network synchronization for vanilla DQN [1].

### References (IEEE)

[1] V. Mnih *et al.*, "Human-level control through deep reinforcement learning," *Nature*, vol. 518, no. 7540, pp. 529–533, Feb. 2015.

[2] J. Wu *et al.*, "Spatial action maps for mobile manipulation," in *Proc. Robot.: Sci. Syst. (RSS)*, 2020.

[3] F. Yu and V. Koltun, "Multi-scale context aggregation by dilated convolutions," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2016.

[4] R. Furuta, N. Inoue, and T. Yamasaki, "Fully convolutional network with multi-step reinforcement learning for image processing," in *Proc. AAAI Conf. Artif. Intell.*, 2019.

[5] R. Liu *et al.*, "An intriguing failing of convolutional neural networks and the CoordConv solution," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 31, 2018.

[6] S. Huang and S. Ontañón, "A closer look at invalid action masking in policy gradient algorithms," *Proc. Int. FLAIRS Conf.*, vol. 35, 2022.

[7] Y. Wu and K. He, "Group normalization," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2018, pp. 3–19.
