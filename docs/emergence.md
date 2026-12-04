# Emergent recurrent rank

Train dense Equinox RNNs, then freeze their weights and test how much recurrent
rank each task needs. The update is `h' = h + α[−h + W tanh(h) + Ux + b]`.
Stacked layers update bottom-up at each step. A linear readout uses the final
rates of the top layer.

Each preset can train and evaluate with either of two updates. The discrete
RNN uses `α = 1` and cancels the explicit carry term. The leaky neural ODE uses
forward Euler with `α = 0.25` and four updates per held input. Both runs use
the same pulse durations, elapsed time, seeds, and optimizer budget. The
comparison retrains the weights at each step size.

| Task | Input and target | Held-out quality |
| --- | --- | --- |
| Flip-flop | One-hot pulses toggle one of `k` initially off bits. Blank steps leave the bits unchanged. Predict the final bit vector. | Exact-vector and bit accuracy |
| Inner product | Two independent Gaussian vectors arrive in separate windows. Predict their dot product. | R² and RMSE |

The flip-flop curriculum expands the window in which flips can occur during
training. Validation and testing use the full window. Inner-product inputs have
coordinate SD `k^(−1/4)`, giving targets unit variance.

## Sweeps

| Preset | Comparison | Seeds per setting |
| --- | --- | ---: |
| `pilot` | Both tasks at widths 32, 48, 64, 96, and 128, depth 1, and `k = 2` | 6 |
| `depth` | Both tasks at depths 1, 2, and 4, width 64, and `k = 2` | 6 |
| `bits` | Flip-flop at `k = 1, 2, 4, 8`, with width 64, depth 1, and eight time steps | 6 |
| `smoke` | Short workflow check at width 16 and depths 1 and 3 | 2 |

The bit sweep uses 10,000 training updates at each `k` and tests every rank
from 0 to 16, then 24, 32, 48, and 64. Its plot shows the mean and range across
qualified seeds for each `k`, with a rank-equals-`k` reference and qualification
counts. See the [run commands](../README.md#trained-recurrent-networks) and
[configuration](../config/emergence.yaml).

## Effective rank

Project each recurrent matrix onto retained output directions `Q`, giving
`S = Q(QᵀW)` and residual `R = W − S`. Fit each layer using the dense model.
Apply the same retained rank per targeted layer for joint interventions.

| Method | Retained directions |
| --- | --- |
| SVD | Leading left singular vectors of `W` |
| PCA | Leading directions of the uncentered second moment of the recurrent drive on clean calibration trajectories |

| Intervention | Recurrent weights during the rollout |
| --- | --- |
| Truncation | Keep only `S`. |
| Per-sequence shuffle | Use `S + shuffle(R)` with one permutation per sequence. |
| Per-step shuffle | Use `S + shuffle(R)` with a fresh permutation at each recurrent update, including each Euler substep. |

Each shuffle permutes entries independently within each targeted layer and
preserves the exact distribution of residual values. Comparing the shuffle
ranks tests whether keeping the same residual wiring across updates helps
the task.

For each of the six combinations, effective rank is the smallest tested rank
within 2 accuracy points or 0.05 R² of the dense baseline. Average shuffle
repeats before applying the threshold. Dense baselines qualify at 95%
exact-vector accuracy or 0.80 R². Full width is the fallback when no lower rank
passes.

## Paper figures

Run `snakemake --cores 1 paper_figures` after the sweep summaries are available.
The rule writes vector PDFs and 300 dpi PNGs to `data/emergence/paper/`.

| Figure | Comparison |
| --- | --- |
| [1. Width](../data/emergence/paper/01-width.pdf) | PCA truncation vs. per-sequence shuffle across widths at depth 1. |
| [2. Depth](../data/emergence/paper/02-depth.pdf) | PCA truncation vs. per-sequence shuffle across depths at width 64. |
| [3. Bits](../data/emergence/paper/03-bits.pdf) | Flip-flop PCA truncation rank vs. bit count at width 64 and depth 1. Bars span the seed range. |
| [4. Integration](../data/emergence/paper/04-integration.pdf) | Euler dense-baseline performance for every seed and matched Euler vs. discrete PCA truncation ranks. |

The figures use minimum structured rank per layer with all layers perturbed
jointly. Figures 1–3 use discrete runs and show qualified/total seed counts
under the x-axis ticks. Figure 4 uses the same counts above the bars and pairs
qualified runs by task, architecture, and seed at `k = 2`. The width and depth
sweeps share the `(64, 1)` architecture, counted once. Multipliers mark
coincident rank pairs.

## Sweep diagnostics

The CSVs record the step size, centered state PCA rank at 95% explained
variance, discarded weight energy, trajectory drift, and truncation storage cost
(`2Nr` values per factored matrix and `N²` per dense matrix). Both integrations
sample trajectories at the same input boundaries. The depth plot compares
effective ranks for joint and isolated interventions.

## Step-size comparison

| Sweep | Qualified at `α = 1` | Qualified at `α = 0.25` | Qualified at both |
| --- | ---: | ---: | ---: |
| Width | 49/60 | 12/60 | 10 |
| Depth | 30/36 | 24/36 | 20 |
| Bits | 23/24 | 2/24 | 2 |

At width 64, depth 4, all six flip-flop seeds qualified at both steps. PCA
deletion rank per layer stayed at 8 for four seeds and rose for two. At
depth 2, all five matched flip-flop seeds went from rank 8 to 16. In the
width sweep, three matched inner-product seeds stayed at rank 16. A seed at
width 48 rose from 16 to 32, and one at width 96 fell from 32 to 16.

### Flip-flop bit scaling

| Bits | Qualified at `α = 1` | Qualified at `α = 0.25` | PCA deletion rank on matched seeds |
| ---: | ---: | ---: | --- |
| 1 | 6/6 | 1/6 | 5 → 8 |
| 2 | 6/6 | 1/6 | 8 → 24 |
| 4 | 6/6 | 0/6 | — |
| 8 | 5/6 | 0/6 | — |

At `α = 1`, mean PCA deletion ranks were 5.0, 7.7, 8.7, and 17.8 across the
four bit counts. The smaller step produced too few qualified runs to estimate
the rank scaling under the same training recipe.

The structured-plus-random hypothesis comes from [Mastrogiuseppe & Ostojic
(2018)](https://doi.org/10.1016/j.neuron.2018.07.003).
