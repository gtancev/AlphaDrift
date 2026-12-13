"""ctypes interface to the revised Tennessee Eastman plant (libteplant.so, see build.sh)."""
import ctypes
from pathlib import Path

import numpy as np

_lib = ctypes.CDLL(str(Path(__file__).resolve().parent / "libteplant.so"))
_P = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_lib.te_size.restype = ctypes.c_int
_lib.te_init.argtypes = [ctypes.c_void_p, _P, ctypes.c_double]
_lib.te_deriv.argtypes = [ctypes.c_void_p, ctypes.c_double, _P, _P, _P, _P]
_lib.te_output.argtypes = [ctypes.c_void_p, ctypes.c_double, _P, _P, _P, _P]
_lib.te_output.restype = ctypes.c_double


class Plant:
    def __init__(self, seed=0.0):
        self._buf = ctypes.create_string_buffer(_lib.te_size())
        self.md = ctypes.cast(self._buf, ctypes.c_void_p)
        self.x = np.zeros(50)
        _lib.te_init(self.md, self.x, float(seed))
        self.dx = np.zeros(50)
        self.y = np.zeros(41)

    def deriv(self, t, x, xmv, idv):
        _lib.te_deriv(self.md, t, x, xmv, idv, self.dx)
        return self.dx

    def output(self, t, xmv, idv):
        """Measurements at time t; returns (xmeas copy, shutdown code)."""
        code = _lib.te_output(self.md, t, self.x, xmv, idv, self.y)
        return self.y.copy(), code
