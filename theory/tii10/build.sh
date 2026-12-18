#!/bin/sh
# Build the 10-page manuscript and its supplementary material (cross-referenced with xr).
set -e
cd "$(dirname "$0")"
for d in manuscript supplement; do pdflatex -interaction=nonstopmode $d >/dev/null || true; done
for d in manuscript supplement; do bibtex $d >/dev/null; done
for i in 1 2; do for d in manuscript supplement; do pdflatex -interaction=nonstopmode $d >/dev/null; done; done
