# Figure 3C–E

Open with `uv run jupyter lab src/notebooks/figure3_cde.ipynb`, then run all cells.
[Notebook](../src/notebooks/figure3_cde.ipynb) · [Paper](ostojic.pdf), Eqs. 144–148, 162/165;
Methods e27–e29.

| Panel | Notebook calculation | Expected behavior |
| --- | --- | --- |
| C | Least-squares coordinates in (input, m) planes; stationary mean-field marker | Go recruits m; Nogo follows input |
| D | One-hot OLS on x; per-neuron maximal joint coefficient norm | Mixed selectivity, weak correlation |
| E | wᵀ tanh(x)/N, then ensemble mean ± SEM | Selective Go output and post-offset overshoot |

**Parameters:** preview N=512, 4 realizations; published scale N=2500, 20 realizations.
Set `size, trials` in the notebook. Independent Gaussian I_A, I_B, w have SD=2;
J=0.1χ+w I_Aᵀ/N, with χ entries N(0,1/N). Only χ changes across realizations.

**Source:** the authors' [Figure 3 simulation script](https://github.com/fmastrogiuseppe/LowRank/blob/35211877f641cd16ec239dc07330478d5b118175/3_DiscriminationTask/main_simulate.py)
sets g=0.1 and timing 5 baseline / 10 stimulus / 15 recovery. We start at zero
instead of discarding a 10-unit transient from a small random state; integration
uses RK4, dt=0.1. `g = 0.8` explores stronger random connectivity.

**Conventions:** C plots basis coefficients, not PCA scores. Only the stationary
reference is predicted; the paper's gray transient curve remains unreproduced.
D uses raw activation units per unit stimulus strength, no intercept or z-scoring;
each neuron selects one maximal joint-norm time, including recovery. E averages
the nonlinear readouts of individual networks. No seed selection or training.

## Code and artifacts

- **Notebook:** parameters, pattern sampling, realization loop, measurements,
  Equinox model, compiled RK4 integration, mean-field solver, regression, plots,
  and an optional final export cell. All code is in one notebook; no workflow or CLI.
- **`data/fig3/N<size>-trials<trials>/`:** NPZ and PNG/SVG exports. Use
  `np.load(path, allow_pickle=False)`; the `parameters` field is JSON.

Tests use testbook with test-only overrides (N=512, 4 realizations), regardless
of the notebook settings. They verify numerical results, plots, and temporary
exports in a real Jupyter kernel.

Memory: O(N² + time×N + trials×time); only the ensemble mean of full activations
and compact per-realization observables are retained.
