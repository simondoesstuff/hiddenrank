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

## Explored variables

| Variable | Compared settings |
| --- | --- |
| Task | Flip-flop vs. inner product |
| Network width | 32, 64, and 128 at depth 1 |
| Network depth | 1, 2, and 4 at width 64 |
| Recurrent initialization gain | 0.8 vs. 1.2 in the width sweep |
| Random seed | 0, 1, and 2 per task and architecture |
| Rank decomposition | Weight SVD vs. recurrent-drive PCA vs. sensitivity-ranked SVD |
| Retained rank | Rank 0 through full width on a sampled grid, with the same rank per targeted layer |
| Intervention scope | Each recurrent layer individually vs. all layers together |
| Unstructured residual | Delete it vs. shuffle its entries, compared with the dense baseline |
| Noise intervention | Add noise to the dense matrix vs. replace the residual with noise |
| Noise distribution | Gaussian vs. Student t (5 degrees of freedom), with matched variance |
| Noise resampling | Once per sequence vs. once per time step |
| Noise amplitude | Add at 0.125, 0.25, 0.5, or 1× residual RMS in the width sweep and 0.5× in the depth sweep. Replace at 1×. |
| Euler discretization | 1, 2, 4, or 8 substeps per input step in the dense baseline |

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
| Sensitivity | Left singular vectors ordered by the mean increase in task MSE when 25%, 50%, and 100% of each rank-one term is removed in turn. The rank sweep ablates multiple modes together. |

The CSVs report the number of centered state PCs explaining 95% of clean
trajectory variance in the targeted layer or across the concatenated layers
for joint interventions.

## Rank search and perturbations

- **Delete** evaluates `S`. **Shuffle** evaluates `S + shuffle(R)`, permuting
  all residual entries within each targeted layer. Each repeat uses an
  independent permutation per layer, fixed across sequences and time.
  This preserves the residual’s entry distribution and Frobenius norm.
  Shuffled residuals can drive the retained output directions and change
  the full matrix’s norm.
- Qualify dense baselines at 95% exact-vector accuracy or 0.80 R². For each
  method and layer scope, report the smallest tested ranks within 2 accuracy
  points or 0.05 R² of the dense baseline. Average shuffle repeats before
  applying the threshold. Full width is the fallback.
- At the shuffle-selected rank, **Add** uses `W + E` and **Replace** uses
  `S + E` from the original split. Skip these tests when the baseline fails
  qualification or the selected rank is full width.
- Draw `E` in the discarded output subspace, independently for each sequence
  or independently at every step of every sequence. Use projected Gaussian
  draws and Student t draws with five degrees of freedom and matched variance.
  A Student t draw shares a single random scale across its matrix. Each
  targeted layer gets independent draws scaled to its own residual.
- The amplitude is the ratio of noise to residual Frobenius RMS. Replacement
  matches the residual RMS. The CSV also gives absolute RMS gain
  `√E||E||²_F / √N` so noise can be compared across differing residuals.
- The rank summary counts `2Nr` values per factored matrix and `N²` per
  dense matrix for deletion. Shuffle is a control using the residual matrix.
  Discarded weight energy is relative to the targeted matrices. The CSVs
  report trajectory drift over the targeted layers and the entire stack.
- The dense Euler refinement rows repeat each held input for 2, 4, or 8
  substeps, scaling the step size by the same factor. This probes sensitivity
  to discretization at fixed elapsed time. Every stochastic test uses the
  trained step size.

The pilot varies width at depth 1. The depth preset varies depth (1, 2, 4)
at width 64 with three seeds per task. Rank estimates are bounds from a
sampled grid. The depth plot compares PCA deletion and shuffling across
qualified seeds at the widest width for joint and isolated interventions.
The rank summary also covers SVD and sensitivity. The perturbation CSVs
include the follow-up noise measurements.
See [run commands](../README.md#trained-recurrent-networks)
and [configuration](../config/emergence.yaml).

## Depth results at width 64

All 18 baselines qualified. The table gives the range across three seeds of
the smallest tested PCA rank per layer when perturbing the whole stack.
Shuffling increased that rank in every case.

| Task | Depth | Delete | Shuffle |
| --- | ---: | ---: | ---: |
| Flip-flop | 1 | 16 | 64 |
| Flip-flop | 2 | 8–16 | 32–64 |
| Flip-flop | 4 | 8 | 16–32 |
| Inner product | 1 | 16 | 64 |
| Inner product | 2 | 8–16 | 64 |
| Inner product | 4 | 8 | 32–64 |

The largest tested rank below full width was 32. Entries of 64 mean that
no tested lower rank passed. Total parameter count grows with depth at
fixed width.

The structured-plus-random hypothesis comes from [Mastrogiuseppe & Ostojic
(2018)](https://doi.org/10.1016/j.neuron.2018.07.003). The saved initialization
also permits comparisons with studies of [low-rank changes during
training](https://arxiv.org/abs/2006.11036).
