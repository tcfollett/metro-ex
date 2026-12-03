# History

Earlier code and notes from before this repo existed, kept for context.

- `notes.typ`: Typst notes (Monte Carlo estimate of π/4 and d-ball volumes, then Metropolis for
  Gaussians, batches, overrelaxation). The figures it references (`images/*.png`) are not included.
- `mc_nd.py`: hit-or-miss Monte Carlo for the volume fraction of the unit d-ball in [0,1]^d,
  exact value π^{d/2} / (Γ(d/2+1) 2^d).

The starting point of the experiments is `../baseline/metro.py` (originally `metro_overrelx.py`).
