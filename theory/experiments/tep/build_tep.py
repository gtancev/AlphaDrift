"""Build a closed-loop Tennessee Eastman simulator with configurable seeds, disturbances,
set-point changes and in-loop sensor drift.

The process model and decentralised control laws are the Braatz-group closed-loop code
(temain_mod.f, teprob.f; Univ. of Illinois licence, see TE_process/readme.txt), downloaded
from https://web.mit.edu/braatzgroup/TE_process.zip. Only the main program is replaced:

* the random seed G is read from input instead of being fixed in TEINIT;
* disturbances IDV(1..20) are switched on at a given time;
* a sensor fault (offset or gain drift, linear in time) is applied to XMEAS(k) *before* the
  controllers and the logger read it, and the true value is restored before integration,
  so controllers act on the faulty reading (feedback) while the plant stays physical;
* all 41 XMEAS and the 11 XMV are written every 180 s.

Input (stdin, list-directed):
  hours  seed  outfile
  tidv   idv(1..20)
  k  type  rate  tstart        (type 1 = offset, rate in units/h; type 2 = gain, rate in 1/h)
  ksp  dsp  tsp                 (set-point index, change, time; ksp = 0 for none)
"""
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "TE_process"
URL = "https://web.mit.edu/braatzgroup/TE_process.zip"


def fetch():
    if not (SRC / "temain_mod.f.txt").exists():
        zp = HERE / "TE_process.zip"
        urllib.request.urlretrieve(URL, zp)
        with zipfile.ZipFile(zp) as z:
            z.extractall(HERE)


DECL = """
      DOUBLE PRECISION G
      COMMON/RANDSD/G
      INTEGER NHR, KS, ITYP, IDVON(20), J, KSP
      DOUBLE PRECISION RATE, TSTART, TIDV, TH, XTRUE(41), DSP, TSP
      CHARACTER*200 FOUT
"""
READ = """
      READ(*,*) NHR, G, FOUT
      READ(*,*) TIDV, (IDVON(J), J=1,20)
      READ(*,*) KS, ITYP, RATE, TSTART
      READ(*,*) KSP, DSP, TSP
"""
LOOP = """
      NPTS = NHR * 3600
      OPEN(UNIT=7, FILE=FOUT, STATUS='UNKNOWN')
      DO 1000 I = 1, NPTS
        TH = DBLE(I) / 3600.D0
        IF (TH.GE.TIDV) THEN
          DO 110 J = 1, 20
            IDV(J) = IDVON(J)
 110      CONTINUE
        ENDIF
        IF (KSP.GT.0 .AND. I.EQ.INT(TSP*3600.D0)) THEN
          SETPT(KSP) = SETPT(KSP) + DSP
        ENDIF
        DO 120 J = 1, 41
          XTRUE(J) = XMEAS(J)
 120    CONTINUE
        IF (KS.GT.0 .AND. TH.GT.TSTART) THEN
          IF (ITYP.EQ.1) THEN
            XMEAS(KS) = XMEAS(KS) + RATE * (TH - TSTART)
          ELSE
            XMEAS(KS) = XMEAS(KS) * (1.D0 - RATE * (TH - TSTART))
          ENDIF
        ENDIF
        TEST=MOD(I,3)
        IF (TEST.EQ.0) THEN
          CALL CONTRL1
          CALL CONTRL2
          CALL CONTRL3
          CALL CONTRL4
          CALL CONTRL5
          CALL CONTRL6
          CALL CONTRL7
          CALL CONTRL8
          CALL CONTRL9
          CALL CONTRL10
          CALL CONTRL11
          CALL CONTRL16
          CALL CONTRL17
          CALL CONTRL18
        ENDIF
        TEST1=MOD(I,360)
        IF (TEST1.EQ.0) THEN
          CALL CONTRL13
          CALL CONTRL14
          CALL CONTRL15
          CALL CONTRL19
        ENDIF
        TEST1=MOD(I,900)
        IF (TEST1.EQ.0) CALL CONTRL20
        TEST4=MOD(I,180)
        IF (TEST4.EQ.0) THEN
          WRITE(7,'(52(1X,E14.7))') (XMEAS(J), J=1,41), (XMV(J), J=1,11)
        ENDIF
        DO 130 J = 1, 41
          XMEAS(J) = XTRUE(J)
 130    CONTINUE
        CALL INTGTR(NN,TIME,DELTAT,YY,YP)
        CALL CONSHAND
 1000 CONTINUE
      CLOSE(UNIT=7)
      STOP
      END
"""


def build():
    fetch()
    m = (SRC / "temain_mod.f.txt").read_text(errors="replace").splitlines()
    p = (SRC / "teprob.f.txt").read_text(errors="replace").splitlines()
    i_loc = next(i for i, l in enumerate(m) if l.startswith("      DOUBLE PRECISION TIME, YY(50), YP(50)"))
    i_dist = next(i for i, l in enumerate(m) if l.startswith("C  Set all Disturbance Flags"))
    i_open = next(i for i, l in enumerate(m) if "OPEN(UNIT=111" in l)
    i_sub = next(i for i, l in enumerate(m) if l.startswith("CC      SUBROUTINE CONTRL"))
    i_out = next(i for i, l in enumerate(m) if l.startswith("      SUBROUTINE OUTPUT"))
    i_int = next(i for i, l in enumerate(m) if l.startswith("      SUBROUTINE INTGTR"))
    main = m[:i_loc + 1] + DECL.splitlines() + READ.splitlines() + m[i_loc + 1:i_open] + LOOP.splitlines()
    subs = m[i_sub:i_out] + m[i_int:]
    # the seed is set by the main program, not inside TEINIT
    p = [("C" + l[1:]) if l.strip().startswith("G=4651207995.D0") else l for p_ in [p] for l in p_]
    (HERE / "te_drift.f").write_text("\n".join(main + subs) + "\n")
    (HERE / "teprob.f").write_text("\n".join(p) + "\n")
    subprocess.run(["gfortran", "-O2", "-std=legacy", "-ffixed-line-length-none", "-w", "-o", str(HERE / "te_drift"),
                    str(HERE / "te_drift.f"), str(HERE / "teprob.f")], check=True)
    print("built", HERE / "te_drift")


if __name__ == "__main__":
    build()
