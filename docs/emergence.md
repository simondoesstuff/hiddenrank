# Emergent recurrent rank

Train a dense Equinox RNN on each task and freeze its weights for analysis. The
update is `h' = h + α[−h + W tanh(h) + Ux + b]`, with time constant 1,
`α = 0.5`, and a linear readout of the final rates.

| Task | Inputs | Held-out quality |
| --- | --- | --- |
| Flip-flop | A one-hot bit index toggles that bit by XOR. Blank steps do nothing. All bits start off. | Exact-vector accuracy and bit accuracy |
| Inner product | Two independent Gaussian vectors in separate time windows, with zeros elsewhere and at least one blank at the end. | R² and RMSE on the raw dot product |

The flip-flop curriculum grows the number of final steps that can contain
flips. Validation and testing use the full sequence distribution. The dot
inputs have coordinate SD `k^(−1/4)`, giving the dot product unit variance.
Training, calibration, and testing draw independent sequences.

## Splitting the frozen recurrent matrix

Each method chooses orthonormal directions `Q` for the retained recurrent
drive. The rank-`r` structured matrix is `S = Q(QᵀW)`, and the residual is
`R = W − S`. Input weights, biases, and readout are shared.

| Method | Retained directions |
| --- | --- |
| SVD | Top left singular vectors of `W` |
| PCA | Top eigenvectors of the uncentered second moment of `W tanh(h)` on clean calibration trajectories. This preserves the bias and minimizes squared recurrent-drive error on those trajectories. |
| Sensitivity | Left singular vectors ordered by final-output displacement when 25%, 50%, and 100% of each rank-one term is removed in turn. The rank sweep ablates multiple modes together. |

The CSVs also report the number of centered state PCs explaining 95% of clean
trajectory variance. This measures activity dimension.

## Interventions and rank

- **Delete** replaces `W` with `S`. **Add** uses `W + E`. **Replace** uses
  `S + E`, so a generator can stand in for the stored residual.
- Draw `E` in the discarded output subspace, independently for each sequence
  or independently at every step of every sequence. Use projected Gaussian
  draws and Student t draws with five degrees of freedom and equal entrywise
  variance. The Student t draw shares a single random scale across the matrix.
- The amplitude is the ratio of noise to residual Frobenius RMS. Replacement
  matches the residual RMS. The CSV also gives absolute RMS gain
  `√E||E||²_F / √N` so noise can be compared across differing residuals.
- Qualify dense baselines at 95% exact-vector accuracy or 0.80 R². Summarize the
  smallest tested rank within 2 accuracy points or 0.05 R² of its baseline,
  averaging replacement repetitions. Report recurrent storage as
  `2Nr / N²` for factors, adding one scale for replacement and using dense
  storage at full rank. Report discarded weight energy and trajectory drift
  alongside task performance. A rank that preserves scores can still change
  the trajectories.
- The dense Euler refinement rows repeat each held input for 2, 4, or 8
  substeps, scaling the step size by the same factor. This probes sensitivity
  to discretization at fixed elapsed time. Every stochastic test uses the
  trained step size.

The pilot retrains across widths and seeds. Its rank estimates are bounds
from a sampled grid. The plot averages passing ranks across qualified seeds
and shows additive noise at each method’s deletion rank at the widest size.
See [run commands](../README.md#trained-recurrent-networks)
and [configuration](../config/emergence.yaml).

The structured-plus-random hypothesis comes from [Mastrogiuseppe & Ostojic
(2018)](https://doi.org/10.1016/j.neuron.2018.07.003). The saved initialization
also permits comparisons with studies of [low-rank changes during
training](https://arxiv.org/abs/2006.11036).
