# Hidden rank

Reproduce Figure 3C–E from Mastrogiuseppe & Ostojic (2018), *Linking Connectivity,
Dynamics, and Computations in Low-Rank Recurrent Neural Networks*.
The paper is included at [docs/ostojic.pdf](docs/ostojic.pdf).

```sh
uv sync
uv run jupyter lab src/notebooks/figure3_cde.ipynb
```

The [notebook](src/notebooks/figure3_cde.ipynb) contains the task construction,
network model, numerical integration, simulation loop, mean-field solver,
analysis, plots, and optional artifact export. All code lives in the notebook.

- Run all cells for the preview (512 neurons, 4 realizations).
- Set `size, trials = 2500, 20` for the published population and ensemble counts.
- The final cell saves NPZ and PNG/SVG files under `data/fig3/` (ignored by Git).
- `just t`: basedpyright and pytest; `just typecheck`: test code type checks.

[Reproduction conventions](docs/figure3.md).
The optional Nix shell provides uv, just, and Snakemake. Install Python dependencies with uv.

## Trained recurrent networks

Run from the repository root with Snakemake on `PATH` (`nix develop` provides it).

```sh
uv sync
snakemake --cores 2                       # smoke test
snakemake --cores 2 --config preset=pilot  # both tasks, three widths, six seeds
snakemake --cores 4 --config preset=depth  # depths 1, 2, and 4 at width 64, six seeds
snakemake --cores 4 --config preset=bits   # flip-flop with 1, 2, 4, and 8 bits, six seeds
```

These commands use the discrete RNN (`alpha=1`). Add `integration=euler` to any
preset to retrain and evaluate at `alpha=0.25`. Euler runs hold each input for
four updates and default to `data/emergence/<preset>-euler/`.

[Experiment design and metrics](docs/emergence.md). [Presets](config/emergence.yaml).
Each run produces model checkpoints, perturbation CSVs, logs, and a rank-scaling
summary and plot under `data/emergence/<run>/`. The summary reports SVD and PCA
effective ranks for truncation, per-sequence shuffling, and per-step shuffling.
Depth runs compare isolated and joint interventions at the same rank per layer.

Use `--config preset=pilot run=pilot-custom` to give a new training
configuration its own output directory. Cases include a `k-<k>` directory.
Checkpoints are write-protected. To
intentionally regenerate one in place, first make its `model.npz` writable with
`chmod u+w`.
