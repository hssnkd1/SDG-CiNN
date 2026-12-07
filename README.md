# SDG-CiNN

Research code and data for *Spectral-Defect-Guided Adaptive Circular Neural Networks with Condition-Constrained Geometric Reconstruction for Multiscale Elliptic Problems*.

[Revised manuscript (PDF)](manuscript/SDG_CiNN_Revised_Manuscript.pdf) · [Editable manuscript (Word)](manuscript/SDG_CiNN_Revised_Manuscript.docx) · [Download the full project](https://github.com/hssnkd1/SDG-CiNN/archive/refs/heads/main.zip)

## Files

| Path | Contents |
| --- | --- |
| [`run.py`](run.py), [`basis.py`](basis.py) | Radial-feature benchmark, manufactured Poisson problems and optional pointwise capture |
| [`compare.py`](compare.py) | Conventional PINN and finite-element baselines |
| [`results.csv`](results.csv), [`summary.csv`](summary.csv) | Historical radial-feature metrics and summary |
| [`comparison.csv`](comparison.csv), [`benchmark_summary.csv`](benchmark_summary.csv) | Historical comparator runs and combined results |
| [`replay/`](replay) | Replayed metrics, iteration history, initialization diagnostics and 45 pointwise solution files |
| [`figures/`](figures) | Five manuscript figures in 400-dpi PNG and PDF |
| [`supplementary/`](supplementary) | Historical iteration log from the second execution batch |

## Reproduce the experiments

Run from the repository root with Python 3.10 or later.

```sh
python -m pip install numpy pandas matplotlib
python run.py --output-dir reproduced --capture
python make_figures.py --replay reproduced --output reproduced_figures
```

Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` to use the same threading settings as the replay. The package versions are recorded in [`replay/environment.txt`](replay/environment.txt). To regenerate the figures from the supplied pointwise data, run `python make_figures.py --output reproduced_figures`.

The comparator requires SciPy and PyTorch in addition to NumPy and pandas. Use `python -m pip install -r requirements.txt` and `python compare.py`. The script writes `comparison.csv` beside the source.

## Benchmark scope

The 45 replayed radial fits use three seeds and five configurations. The `multiscale` and `2d` labels denote the two manufactured Poisson problems. The `ill_conditioned` label repeats the interval problem with near-duplicate features at initialization. The replay matches the recorded errors, condition numbers, feature counts, validation residuals, exchange counts and fitted parameters. Elapsed times vary with the execution environment.

The six finite-element solution errors were independently reproduced. The six PINN metrics come from the archived baseline runs. Radial timing excludes shared dictionary construction and includes final test evaluation. PINN and finite-element timing stops before test sampling.

The replay field `raw_condition` holds the condition number of the column-normalized differential matrix before regularization. The NumPy archives contain test points, exact and approximate fields, forcing, residuals, selected geometry and fitted weights.
