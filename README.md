# Hidden rank

Reproduce Figure 3C–E from Mastrogiuseppe & Ostojic (2018), *Linking Connectivity,
Dynamics, and Computations in Low-Rank Recurrent Neural Networks*.
The paper is included at [docs/ostojic.pdf](docs/ostojic.pdf).

```sh
uv sync
uv run jupyter lab notebooks/figure3_cde.ipynb
```

The [notebook](notebooks/figure3_cde.ipynb) contains the task construction,
network model, numerical integration, simulation loop, mean-field solver,
analysis, plots, and optional artifact export. All code lives in the notebook.

- Run all cells for the preview (512 neurons, 4 realizations).
- Set `size, trials = 2500, 20` for the published population and ensemble counts.
- The final cell saves NPZ and PNG/SVG files under `data/fig3/` (ignored by Git).
- `just t`: basedpyright and pytest; `just typecheck`: test code type checks.

[Reproduction conventions](docs/figure3.md).
The optional Nix shell provides uv and just; all Python dependencies are installed by uv.
