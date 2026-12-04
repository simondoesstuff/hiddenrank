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
| `pilot` | Both tasks at widths 32, 64, and 128, depth 1, and `k = 2` | 6 |
| `depth` | Both tasks at depths 1, 2, and 4, width 64, and `k = 2` | 6 |
| `bits` | Flip-flop at `k = 1, 2, 4, 8`, with width 64, depth 1, and eight time steps | 6 |
| `smoke` | Short workflow check at width 16 and depths 1 and 3 | 2 |

The bit sweep uses 10,000 training updates at each `k` and tests every rank
from 0 to 16, then 24, 32, 48, and 64. Its plot shows the mean and range across
qualified seeds for each `k`, with a rank-equals-`k` reference and qualification
counts. See the [run commands](../README.md#trained-recurrent-networks) and
[configuration](../config/emergence.yaml).

## Rank and perturbations

Project each recurrent matrix onto retained output directions `Q`, giving
`S = Q(QᵀW)` and residual `R = W − S`. Fit each layer using the dense model.
Apply the same retained rank per targeted layer for joint interventions.

| Method | Retained directions |
| --- | --- |
| SVD | Leading left singular vectors of `W` |
| PCA | Leading directions of the uncentered second moment of the recurrent drive on clean calibration trajectories |
| Sensitivity | Left singular vectors ordered by mean task MSE increase when 25%, 50%, and 100% of each mode is removed individually |

- **Delete** keeps `S`. **Shuffle** uses `S + shuffle(R)`, independently
  permuting entries within each targeted layer and holding them fixed during the
  rollout. Average shuffle repeats before testing the quality threshold.
- **Effective rank** is the smallest tested rank within 2 accuracy points or
  0.05 R² of the dense baseline. Dense baselines qualify at 95% exact-vector
  accuracy or 0.80 R². Full width is the fallback when no lower rank passes.
- **Gaussian noise** is drawn in the discarded output subspace at the
  shuffle-selected rank, independently per sequence or per input interval.
  Hold each draw across the Euler updates within the interval. Add it
  to `W` at the configured fractions of residual RMS, or replace `R` with
  noise at matched RMS. These tests require a qualified baseline and a
  shuffle-selected rank below full width.

The CSVs record the step size, centered state PCA rank at 95% explained
variance, discarded weight energy, trajectory drift, and deletion storage cost
(`2Nr` values per factored matrix and `N²` per dense matrix). Both integrations
sample trajectories at the same input boundaries. The depth plot compares
joint and isolated PCA interventions.

## Step-size comparison

| Sweep | Qualified at `α = 1` | Qualified at `α = 0.25` | Qualified at both |
| --- | ---: | ---: | ---: |
| Width | 30/36 | 6/36 | 6 |
| Depth | 30/36 | 24/36 | 20 |
| Bits | 23/24 | 2/24 | 2 |

At width 64, depth 4, all six flip-flop seeds qualified at both steps. PCA
deletion rank per layer stayed at 8 for four seeds and rose for two. At
depth 2, all five matched flip-flop seeds went from rank 8 to 16. Across
the width sweep, all three matched inner-product seeds stayed at rank 16.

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
