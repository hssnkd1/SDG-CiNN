# SDG-CiNN: Spectral-Defect-Guided Adaptive Circular Neural Networks

Research source and **recorded** numerical benchmarks for the manuscript *Spectral-Defect-Guided Adaptive Circular Neural Networks with Condition-Constrained Geometric Reconstruction for Multiscale Elliptic Problems*.

## Contents
- `basis.py`: compactly supported radial basis functions and manufactured Poisson problems.
- `run.py`: adaptive ridge/spectral selection, conditioning guard, and exchange variants.
- `compare.py`: conventional PINN and FEM supplementary comparisons.
- `results.csv`: recorded 45 SDG-CiNN-family runs (three problem labels, seeds 3–5, five methods).
- `summary.csv`: recorded aggregates of these runs.
- `comparison.csv`: recorded 12 FEM/PINN runs.
- `benchmark_summary.csv`: combined comparison means and sample standard deviations.

## Reproduction
Python 3.10+; install with `pip install -r requirements.txt`, then run `python run.py` or `python compare.py`. To limit nondeterministic BLAS timing, use `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`.

**Scope and caveats:** Results were recorded in earlier completed runs. This upload does not claim that a fresh full rerun was performed. The `ill_conditioned` label is a near-duplicate initialization of the **same 1D Poisson PDE**, not an independent manufactured PDE. SDG timings exclude shared feature dictionary construction, and thus are not end-to-end timings. Three seeds are not a definitive statistical validation; the method does not universally outperform FEM, PINNs, or adaptive ridge. FEM results are retained transparently in supplementary data. The separately proposed v1.1 geometric optimization study is **not implemented or reported** here.
