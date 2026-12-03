# Emergent recurrent rank

Train a dense Equinox RNN on each task and freeze its weights for analysis. The
update is `h' = h + α[−h + W tanh(h) + Ux + b]`, with time constant 1,
`α = 0.5`, and a linear readout of the final rates. Stacked models update
bottom-up each time step. Each upper layer receives the updated rates of the
layer below through a learned matrix. The readout uses the top layer.

| Task | Inputs | Held-out quality |
| --- | --- | --- |
| Flip-flop | A one-hot bit index toggles that bit by XOR. Blank steps do nothing. All bits start off. | Exact-vector accuracy and bit accuracy |
| Inner product | Two independent Gaussian vectors in separate time windows, with zeros elsewhere and at least one blank at the end. | R² and RMSE on the raw dot product |

The flip-flop curriculum grows the number of final steps that can contain
flips. Validation and testing use the full sequence distribution. The dot
inputs have coordinate SD `k^(−1/4)`, giving the dot product unit variance.
Training, calibration, and testing draw independent sequences.

## Splitting the frozen recurrent matrices

Each method chooses orthonormal directions `Q` for the retained recurrent
drive. The rank-`r` structured matrix is `S = Q(QᵀW)`, and the residual is
`R = W − S`. Input weights, inter-layer weights, biases, and readout stay fixed.
Fit each layer’s basis on its own recurrent drive from the same clean model
rollouts. Test interventions on one recurrent layer at a time and on all
recurrent layers together using a common rank per layer.

| Method | Retained directions |
| --- | --- |
| SVD | Top left singular vectors of `W` |
| PCA | Top eigenvectors of the uncentered second moment of `W tanh(h)` on clean calibration trajectories. This preserves the bias and minimizes squared recurrent-drive error on those trajectories. |
| Sensitivity | Left singular vectors ordered by final-output displacement when 25%, 50%, and 100% of each rank-one term is removed in turn. The rank sweep ablates multiple modes together. |

The CSVs report the number of centered state PCs explaining 95% of clean
trajectory variance in the targeted layer or across the concatenated layers
for joint interventions.

## Interventions and rank

- **Delete** replaces `W` with `S`. **Add** uses `W + E`. **Replace** uses
  `S + E`, so a generator can stand in for the stored residual.
- Draw `E` in the discarded output subspace, independently for each sequence
  or independently at every step of every sequence. Use projected Gaussian
  draws and Student t draws with five degrees of freedom and matched variance.
  A Student t draw shares a single random scale across its matrix. Each
  targeted layer gets independent draws scaled to its own residual.
- The amplitude is the ratio of noise to residual Frobenius RMS. Replacement
  matches the residual RMS. The CSV also gives absolute RMS gain
  `√E||E||²_F / √N` so noise can be compared across differing residuals.
- Qualify dense baselines at 95% exact-vector accuracy or 0.80 R². Summarize the
  smallest tested rank within 2 accuracy points or 0.05 R² of its baseline,
  averaging replacement repetitions. Count `2Nr` values per factored matrix
  plus one scale for replacement, and `N²` per dense matrix. Normalize by the
  total dense recurrent storage. Discarded weight energy is relative to the
  targeted matrices. Report trajectory drift over the targeted layers and
  over the entire stack.
- The dense Euler refinement rows repeat each held input for 2, 4, or 8
  substeps, scaling the step size by the same factor. This probes sensitivity
  to discretization at fixed elapsed time. Every stochastic test uses the
  trained step size.

The pilot varies width at depth 1. The depth preset varies depth (1, 2, 4)
at width 64 with three seeds per task. Rank estimates are bounds from a
sampled grid. The depth plot compares PCA deletion and Gaussian replacement
per step, showing mean held-out score changes across qualified seeds at the
widest width. It includes joint and isolated interventions. The summary CSV
also covers SVD, sensitivity, sequence-wise replacement, and Student t noise.
See [run commands](../README.md#trained-recurrent-networks)
and [configuration](../config/emergence.yaml).

## Depth results at width 64

All 18 baselines qualified. The table gives the range across three seeds of
the smallest tested PCA rank per layer when perturbing the whole stack.

| Task | Depth | Delete | Gaussian replacement per step |
| --- | ---: | ---: | ---: |
| Flip-flop | 1 | 16 | 32 |
| Flip-flop | 2 | 8–16 | 8–32 |
| Flip-flop | 4 | 8 | 8–16 |
| Inner product | 1 | 16 | 64 |
| Inner product | 2 | 8–16 | 32 |
| Inner product | 4 | 8 | 32 |

At depth 4, every inner-product layer tolerated Gaussian replacement on its
own by rank 8. Replacing all four residuals together required rank 32. The
experiment holds width fixed, so total parameter count grows with depth.

The structured-plus-random hypothesis comes from [Mastrogiuseppe & Ostojic
(2018)](https://doi.org/10.1016/j.neuron.2018.07.003). The saved initialization
also permits comparisons with studies of [low-rank changes during
training](https://arxiv.org/abs/2006.11036).
