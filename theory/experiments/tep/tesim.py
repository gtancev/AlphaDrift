"""Python wrapper for the closed-loop Tennessee Eastman simulator built by build_tep.py."""
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXE = HERE / "te_drift"

XMEAS_NAMES = [
    "A feed", "D feed", "E feed", "A+C feed", "recycle flow", "reactor feed", "reactor pressure",
    "reactor level", "reactor temp.", "purge rate", "separator temp.", "separator level",
    "separator pressure", "separator underflow", "stripper level", "stripper pressure",
    "stripper underflow", "stripper temp.", "steam flow", "compressor work", "RCW outlet temp.",
    "CCW outlet temp."] + [f"analyser {i}" for i in range(23, 42)]
XMV_NAMES = [f"XMV{i}" for i in range(1, 12)]
NAMES = XMEAS_NAMES + XMV_NAMES
# continuous measurements used as setpoint-controlled variables by the decentralised scheme
CONTROLLED = {1, 2, 3, 4, 5, 8, 9, 10, 12, 15, 17, 18, 19, 21, 23, 26, 27, 30, 38}


def simulate(hours, seed, idv=(), t_idv=0.0, sensor=0, kind="offset", rate=0.0, t_start=0.0,
             setpoint=None):
    """Run the simulator; returns an array (hours*20, 52): XMEAS 1-41 then XMV 1-11 every 3 min.

    sensor: 1-based XMEAS index to fault (0 for none); kind 'offset' (rate in units/h) or
    'gain' (fractional sensitivity loss per hour). The fault acts inside the control loop.
    setpoint: optional (index, change, time_h).
    """
    flags = [1 if (j + 1) in set(idv) else 0 for j in range(20)]
    ksp, dsp, tsp = setpoint if setpoint else (0, 0.0, 0.0)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "out.dat"
        inp = (f"{int(hours)} {float(seed):.1f}D0 '{out}'\n"
               f"{t_idv} " + " ".join(map(str, flags)) + "\n"
               f"{sensor} {1 if kind == 'offset' else 2} {rate} {t_start}\n"
               f"{ksp} {dsp} {tsp}\n")
        subprocess.run([str(EXE)], input=inp, text=True, check=True, capture_output=True)
        return np.loadtxt(out)
