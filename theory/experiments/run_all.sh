#!/usr/bin/env bash
# Reproduce every number and figure of the paper, then build both PDFs.
# Usage: bash run_all.sh [--quick]     (--quick: reduced synthetic runs, for a smoke test only)
# Needs the external datasets in place (see ../README.md, "Data"); steps whose data is missing are skipped.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
Q=${1:-}
step() { echo; echo "=== $*"; }

step "Synthetic validation P1-P6"                 ; python run_experiments.py $Q
step "Initial dip, log-normal conditions (P7)"    ; python check_dip_nongaussian.py
step "Estimated residual subspace (P8)"           ; python calibration_uncertainty.py
step "Finite-sample calibration (P10)"          ; python calibration_finite.py
step "Noise models and fault types (P9)"          ; python robust_synthetic.py
step "Gas-sensor network (case study A-C)"        ; python case_study.py $Q
step "Gas-sensor robustness"                      ; python robustness.py
step "Real drift against the reference"           ; python real_ageing.py
if [ -f tep/data/TEP_FaultFree_Training.npz ]; then
  step "Tennessee Eastman"                        ; python tep_study.py
else echo "skip Tennessee Eastman: tep/data/*.npz missing (run tep_study.py --convert after download)"; fi
if bash tep_closed/build.sh; then
  step "Closed loop (Tennessee Eastman simulator)"   ; python tep_closed_study.py
  step "Attribution (Tennessee Eastman simulator)"  ; python tep_attribution.py
  step "Sequential residual tests (CUSUM)"          ; python sequential.py
else echo "skip closed loop: plant source could not be downloaded or built"; fi
if [ -d care/data/datasets ]; then
  step "Wind turbines"                            ; python care_study.py && python care_summary.py
  step "Turbine diagnosis"                        ; python care_regime.py && python care_regime.py --drift
else echo "skip wind turbines: care/data missing"; fi
if [ -f tep/data/TEP_FaultFree_Training.npz ] && [ -d care/data/datasets ]; then
  step "Certificates"                             ; python certify.py tep care ncal
fi
step "Figures"                                    ; python make_figures.py
step "PDFs"
(cd .. && pdflatex -interaction=nonstopmode detectability >/dev/null && bibtex detectability >/dev/null \
  && pdflatex -interaction=nonstopmode detectability >/dev/null && pdflatex -interaction=nonstopmode detectability | tail -1)
(cd ../tii && pdflatex -interaction=nonstopmode manuscript >/dev/null && bibtex manuscript >/dev/null \
  && pdflatex -interaction=nonstopmode manuscript >/dev/null && pdflatex -interaction=nonstopmode manuscript | tail -1)
