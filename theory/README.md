# When is unsupervised anomaly detection reliable under degradation?

A region-based theory of detectability for industrial monitoring.

A pointwise anomaly detector is treated as an acceptance region in signal space; latent operating conditions vary
within an operating envelope; instruments or assets degrade through gain (multiplicative) and offset (additive) drift.

- **Level 0** – degradation no method can detect (an admissible change of operating conditions reproduces the data).
- **Level 1** – degradation that changes the distribution but stays inside every symmetric convex region.
- **Level 2** – degradation that is detected, at time *reach / drift speed*.
- **Reliability** – the residual test holds its false-alarm rate whatever the operating conditions do, detects drift
  within a time certified from calibration data, and is near-optimal among detectors with that guarantee.

## Contents

| Path | What |
|---|---|
| `tii/manuscript.tex`, `tii/manuscript.pdf` | IEEE Transactions on Industrial Informatics manuscript |
| `detectability.tex`, `detectability.pdf` | extended version (supplementary material) |
| `experiments/` | all experiments; `run_all.sh` reproduces everything |
| `checks/` | small Monte Carlo checks and the λ* table |

## Experiments

| Script | Paper | Output | Data |
|---|---|---|---|
| `run_experiments.py` | P1–P6 | `results.json` | synthetic |
| `check_dip_nongaussian.py` | P7 | `check_dip_nongaussian.json` | synthetic |
| `calibration_uncertainty.py` | P8, Proposition 3 | `calibration_uncertainty.json` | synthetic |
| `calibration_finite.py` | P10, Proposition 4 | `calibration_finite.json` | synthetic |
| `robust_synthetic.py` | P9 | `robust_synthetic.json` | synthetic |
| `case_study.py`, `robustness.py` | gas-sensor network (A–D) | `case_study.json`, `robustness/` | `../Zimmerman/Zimmerman2018.csv` (in repo) |
| `real_ageing.py` | real drift against the reference (E) | `real_ageing.json` | `../Zimmerman/Zimmerman2018.csv` |
| `tep_closed/build.sh`, `tep_closed_study.py` | closed loop (Tennessee Eastman simulator) | `tep_closed.json` | plant source downloaded by `build.sh` |
| `tep_attribution.py` | attribution: sensor drift versus kinetics drift, isolation, unmodelled valve faults (Proposition 5) | `tep_attribution.json` | Tennessee Eastman simulator |
| `sequential.py` | sequential residual tests: CUSUM delay versus the certified bound (synthetic) and a CUSUM bank on the closed-loop plant (proposition on sequential residual tests; P8 in the extended version, P11 in the manuscript) | `sequential.json` | Tennessee Eastman simulator (cached attribution runs) |
| `tep_study.py` | Tennessee Eastman | `tep/tep.json` | download (below) |
| `care_study.py`, `care_summary.py` | wind turbines | `care/care.json`, `care/summary.json` | download (below) |
| `care_regime.py` | turbine diagnosis | `care/regime.json`, `care/regime_drift.json` | download (below) |
| `certify.py` | certificates (Fig. certify) | `certify.json` | TEP and turbines |
| `make_figures.py`, `figstyle.py` | all figures | `figures/fig_*.pdf` | the JSON files above |

Every figure is drawn from the JSON results by `make_figures.py`, so figures can be regenerated without rerunning the
experiments: `cd experiments && python make_figures.py`.

### Data

- **Gas-sensor network** (Zimmerman et al., 2018): included as `Zimmerman/Zimmerman2018.csv`.
- **Tennessee Eastman** (fault-free runs of Rieth et al., 2017): Harvard Dataverse, doi:10.7910/DVN/6C3JR1, files
  `TEP_FaultFree_Training.RData` and `TEP_FaultFree_Testing.RData`. Put them in `experiments/tep/data/` and run
  `python tep_study.py --convert` once (needs `pyreadr`).
- **Closed-loop Tennessee Eastman simulator**: `experiments/tep_closed/build.sh` downloads the revised plant of Bathelt,
  Ricker and Jelali (2015) from N. L. Ricker's archive (`temexd_mod.zip`) and compiles it with gcc; the plant code is
  not redistributed. The decentralised Mode 1 control of Ricker (1996) is ported to Python in `tep_closed/tesim.py`.
- **Wind turbines** (CARE to Compare, Gück et al., 2024): Zenodo, doi:10.5281/zenodo.10958774. Extract
  `Wind Farm A.zip` so that `experiments/care/data/datasets/*.csv`, `event_info.csv` and `feature_description.csv` exist.

Downloaded data and per-dataset caches are gitignored.

### Run

    cd experiments
    bash run_all.sh            # everything, then both PDFs; skips studies whose data is missing

Tested with Python 3.13, numpy 2.5, scipy 1.18, scikit-learn 1.9, pandas 3.0, matplotlib 3.11. A full run takes a
few hours on 4 cores, mostly the turbine study and the gas-sensor robustness reruns. Random seeds are fixed;
learned detectors can differ slightly across library versions.

## Build only

    pdflatex detectability && bibtex detectability && pdflatex detectability && pdflatex detectability
    cd tii && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript

The manuscript includes the author photo `tii/photo.jpg`.
