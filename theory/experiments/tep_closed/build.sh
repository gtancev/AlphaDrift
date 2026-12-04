#!/usr/bin/env bash
# Build the revised Tennessee Eastman plant (Bathelt, Ricker and Jelali, 2015) as a shared library for tep_closed.py.
# The plant source is downloaded from N. L. Ricker's TE archive and is not redistributed here.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p src
if [ ! -f src/temexd_mod.zip ]; then
  curl -sSf -o src/temexd_mod.zip https://depts.washington.edu/control/LARRY/TE/temexd_mod.zip
fi
(cd src && unzip -qo temexd_mod.zip)
S=src/temexd_mod/temexd_mod.c
{
  echo '#include <math.h>'
  echo '#include <stdlib.h>'
  echo '#include <string.h>'
  echo 'typedef void SimStruct;'
  echo '#include "teprob_mod.h"'
  # definitions, structures and constants (Simulink-free)
  awk '/#include "teprob_mod.h"/{f=1;next} /#if defined\(MDL_CHECK_PARAMETERS\)/{f=0} f' "$S" | grep -v 'IS_PARAM_DOUBLE\|mxIs'
  # model functions teinit, tefunc, tesub1-8
  awk '/^static int teinit\(/{f=1} /#ifdef +MATLAB_MEX_FILE/{f=0} f' "$S"
  cat te_api.c
} > te_plant.c
cp src/temexd_mod/teprob_mod.h .
gcc -O2 -fPIC -shared -w -o libteplant.so te_plant.c -lm
echo "built $(pwd)/libteplant.so"
