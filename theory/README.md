# When does unsupervised anomaly detection fail under drift?

A region-based theory of detectability for industrial monitoring (working draft).

A pointwise anomaly detector is treated as an acceptance region in signal space; latent
operating conditions vary within an operating envelope; instruments or assets degrade through
gain (multiplicative) and offset (additive) drift. The paper derives a three-level hierarchy:

- **Level 0** – degradation no method can detect (an admissible change of operating conditions reproduces the data);
- **Level 1** – degradation that changes the distribution but stays inside every symmetric convex region;
- **Level 2** – degradation that is detected, at time *reach / drift speed*.

## Contents

- `detectability.tex`, `detectability.pdf` – the manuscript
- `checks/check_dip.py` – Monte Carlo check of the initial alarm-rate dip
- `checks/lambda_table.py` – critical noncentrality values used in the paper
- `experiments/check_dip_nongaussian.py` – check of the distribution-free initial-dip theorem with log-normal operating conditions (P7)
- `experiments/run_experiments.py` – numerical validation of predictions P1–P6 (`--quick` for a fast run, `--only p1,p5` for a subset); figures in `experiments/figures`, numbers in `experiments/results.json`

## Build

    pdflatex detectability.tex && pdflatex detectability.tex

Checks need `numpy` and `scipy`; experiments also need `scikit-learn` and `matplotlib` (full run ≈ 11 min on 4 cores).

## IEEE manuscript (tii/)

`tii/manuscript.tex` is the condensed two-column version (IEEEtran journal, 7 pages) targeting
IEEE Transactions on Industrial Informatics; `detectability.tex` is the extended version and can
serve as supplementary material. Build:

    cd tii && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript
