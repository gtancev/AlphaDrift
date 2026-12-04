"""Compare a normal-operation run of the rebuilt simulator with the published Braatz test data d00_te."""
import numpy as np

from tesim import simulate, HERE

a = simulate(48, 1431655765)[160:]          # discard the first 8 h
b = np.loadtxt(HERE / "TE_process" / "d00_te.dat")
np.set_printoptions(precision=2, suppress=True, linewidth=140)
print("samples", a.shape, b.shape)
print("mean difference / sd:\n", (a.mean(0) - b.mean(0)) / b.std(0))
print("sd ratio:\n", a.std(0) / b.std(0))
