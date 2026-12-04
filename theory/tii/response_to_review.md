# Response to the review

Thank you for the careful review. Below, each point is followed by the change made. Section and equation names refer
to the revised manuscript (`manuscript.tex`); new experiments are in `experiments/calibration_uncertainty.py` and
`experiments/certify.py`, results in the corresponding JSON files.

## 3.1 Linear model; global versus local linearisation

New paragraph "Nonlinear response" (Sec. When Detection Is Reliable). A fixed projection is a global linearisation,
and curvature leaks process variation of second order in its spread into the residual. With a local linearisation
(nonlinear least-squares fit x̂, Jacobian J at x̂, residual y − h(x̂)), the residual lies to first order in σ in
range(J)^⊥, and Theorem 6 holds with P⊥(x̂) = I − JJ⁺. This is stated as a first-order result; the proof is not
written out.

The turbines test it empirically (`experiments/care_regime.py`, Sec. X). The test points are split by whether ambient
temperature, which is not monitored, lies within its calibration range. Medians over the 11 normal datasets:

| Residual model | Level inside the range | Level outside the range |
|---|---|---|
| Linear | 0.077 | 0.28 |
| Regime-wise (one linear model per power quintile) | 0.075 | 0.17 |
| Nonlinear (each signal predicted from all others by gradient boosting) | 0.039 (IQR 0.021–0.072) | 0.46 |

The nonlinear residual still detects 99.6 % of the injected drifts, with a median detection time of 15 days against 13
for the linear model. Curvature is therefore curable by a local model; extrapolation beyond the calibrated envelope is
not, by any model.

## 3.2 / Q2 Conditional guarantee; feedback control

We re-examined the feedback assumption and found it can be weakened. Theorem 6 now assumes only that the current
noise is independent of past and present operating conditions. That holds for any strictly causal controller, one
that acts on past measurements. The proof is unchanged, because conditioning on x_t remains legitimate. New paragraph
"Feedback":
- A controller moves x_t but cannot move the off-manifold displacement of offset drift, so the certificate holds in
  closed loop.
- Under gain loss, a loop that holds the drifting sensor at its set point raises |s_jᵀx| and therefore the displacement.
- Feedback hides degradation from the drifting signal itself, which is what per-variable limits watch, not from the
  residual.

**Tested in closed loop, with one correction to the claim.** We simulated the revised Tennessee Eastman plant (Bathelt,
Ricker and Jelali, 2015) under Ricker's decentralised Mode 1 control, ported from his Simulink model to Python
(`experiments/tep_closed/`, `experiments/tep_closed_study.py`). An offset ramp of 0.2 calibration sd per hour went into
each of the 22 sensors, 20 runs per case. In one variant only the monitor sees it ("outside the loop"); in the other the
controllers see it too ("inside").

| Sensors | Observed / certified time, outside | Inside |
|---|---|---|
| 9 uncontrolled (8 certified within 44 h) | 0.93–1.16 | identical |
| 8 controlled variables also seen by other sensors (pressure, flows, separator temperature) | 0.98–1.13 | 0.67–1.17 |
| 4 controlled variables seen only by their own transmitter (reactor level and temperature, separator and stripper levels) | 0.94–1.04 | **never detected** |

- Limits on the drifting signal itself are blind inside the loop for 6 of 13 controlled transmitters, and for none
  outside. This confirms that feedback hides degradation from the drifting signal.
- Where other sensors see the controlled variable, the loop moves the displacement onto them. With drift on the reactor
  pressure transmitter, the separator and stripper pressures shift by −7.4 sd each; the certificate holds.
- Where only the drifting transmitter sees the variable, the loop turns the offset into a real change of an unmeasured
  state. No measurement then shifts by more than 0.8 sd: the drift has become Level 0 (offset in range(S),
  Corollary 3). Closed-loop calibration had held that direction still, so the data-fitted certificate wrongly reported it
  detectable. This is the weak point of Proposition 3 (γ_k → 0).
- On eight further normal runs the realised level is 0.086 (0.01–0.37 per run): slow feed-composition excursions leave
  the operating range of the 16 calibration runs.

The "Feedback" paragraph, the contribution list, rule R10 and the conclusion now state the condition and the
exception. A new paragraph "Closed loop" in Section X gives the results, and the extended draft adds a per-sensor table.
Open-loop injection, the usual protocol and ours on recorded data, overstates detectability exactly where a controlled
variable has no second sensor. The simulation omits Ricker's override loops.

## 3.3 / Q3 Admissible operating-condition classes in practice

New text in "Hypotheses and practice":
- The certificate of Theorem 6 needs no prior on the operating conditions at all.
- The envelope priors of Levels 0–1 need only a support, which follows from physics and design (non-negativity, rated
  ranges, balances, actuator limits), not a fitted distribution.
- Stationarity priors need evidence and are the first to fail.

## 3.4 Scope of the optimality claim

Added after Theorem 6:
- Optimality refers to pointwise detectors with guaranteed level.
- Sequential tests on the residual (CUSUM) can detect slow drift earlier.
- Detectors with extra information (logged conditions, references) are outside the class.
- Because the healthy residuals are i.i.d. with known law (part (i)), such sequential tests can be calibrated exactly.

## Q1 / Model uncertainty: estimated residual subspace

New Proposition 3 (Estimated residual subspace), with proof in the Appendix. With the subspace estimated from N
calibration samples, an operating shift of D_k calibration standard deviations along process direction k adds a
noncentrality of E λ_leak = (r/N) Σ_k D_k² (1 + σ²/γ_k)².

Consequences:
- The level survives operating changes up to about √(N/r) calibration standard deviations.
- Directions barely excited during calibration (γ_k → 0) are the weak point. This answers the reviewer's
  "incomplete excitation" item.

Validation:

| Check | Setting | Observed | Predicted / range |
|---|---|---|---|
| Synthetic (new P8; m = 10, r = 7, shift of 10 sd, held-out threshold) | N = 300 / 1000 / 3000 / 10⁴ | level 0.173 / 0.082 / 0.060 / 0.053 | 0.170 / 0.080 / 0.059 / 0.053 |
| Tennessee Eastman, model refitted on N calibration samples, 5 draws each | N = 200 | observed/certified 0.79–0.96; level 0.03–0.07 | — |
| | N = 10⁴ | observed/certified 0.89–1.03; level 0.050–0.054 | — |

The certified time itself needs no correction. It is computed with the same estimated projection and whitening as the
test, so the drift term of the statistic is exactly κ̂vt. Estimation enters only the null law, through leakage that
makes alarms earlier, not later. This explains why observed times sit at or below certified ones on Tennessee Eastman
even for small N (new remark after Proposition 3). Calibration uncertainty beyond first order is now treated in a new Proposition 4 (Finite-sample calibration) and a
synthetic check P10 (`experiments/calibration_finite.py`, 500 calibrations per size):

- **Stationary level, exact.** With the threshold at the conformal order statistic of N_h held-out statistics, the
  level given the calibration data is Beta(N_h + 1 − k, k) distributed for any fitted model and noise law; its mean is
  at most ν. Observed 95 % quantiles: 0.069 / 0.062 / 0.056 / 0.054 for N_h = 300 / 1000 / 3000 / 10⁴, against
  0.072 / 0.062 / 0.057 / 0.054 from the Beta law. On Tennessee Eastman this explains the level spread of the
  calibration-size study.
- **Operating shift, non-asymptotic.** A relative Davis–Kahan argument bounds the leak noncentrality with probability
  1 − δ in terms of f = ‖Σ^{-1/2} Σ̂ Σ^{-1/2} − I‖, which concentrates at rate √(m/N). The bound held in all 4000 runs
  and scales in 1/N like Proposition 3, but it is 15–20 times conservative and informative only for N ≳ 3000. It is
  stated and proved in the extended draft; the manuscript mentions it in one sentence.
- **The first-order law is accurate in distribution.** λ_leak ≈ E λ_leak · χ²_r / r matches the simulated 95 %
  quantiles within 6 % from N = 300. What remains open is a tight non-asymptotic bound, not the size of the effect.

We considered bootstrap intervals for the certified time but did not add them. The certificate is computed for the
fitted model, so calibration enters only through the null law, which part (i) now controls exactly. A bootstrap would
measure how much the certificate varies from one calibration to the next, which is a different question.

## Q4 Changes of the calibration manifold

Added: sensor replacement, re-mounting or process modifications change h itself. The residual test flags them like
degradation; telling them apart needs maintenance records and a new reference after each such change.

## Q5 / Noise model, fault diversity

Added under "Hypotheses and practice", and tested in a new synthetic study (P9;
`experiments/robust_synthetic.py`). The setup is m = 10, n = 3, the true projection, and 400 runs per case; theory is in
parentheses. The full table is in the extended draft.

| Case | Effect on the guarantees | Simulation (theory) |
|---|---|---|
| AR(1) noise, coefficient 0.9 | Keeps the per-sample level and the detection time; correlates alarms, so windows must follow eq. floor. | Level 0.050 (0.05); t* 5.8 (6.06); alarm τ_int 2.63 (2.65) |
| Noise scale growing with an operating variable | Breaks part (i); local whitening repairs it. | Level 0.197 (0.196); 0.743 (0.744) after an operating shift; 0.050 with local whitening |
| Multivariate t noise, 4 degrees of freedom | Needs a held-out threshold; the certificate solved at that threshold is then slightly early. | Level 0.096 with the χ² threshold, 0.048 held out; t* 8.95, certified 8.51 |
| Offset present 30 % of the time | Follows Theorem 6(ii) conditional on the operating point. | Alarm plateau 0.333 (0.335); t*₀.₂₅ 7.2 (7.5) |
| Two sensors drifting together | Certificate with the combined direction. | t* 5.95 (6.18) |
| Gain loss | Operating-point average of Theorem 6(ii). | Alarm-curve RMS error 0.021, ensemble sd 0.025 |

## Prominence of the turbine false-alarm failure

The conclusion and rule R8 now also report the diagnosis (see 3.1): within the calibrated temperature range a nonlinear residual model restores the level; beyond it no model can.

The abstract now states "The guarantee requires stationary residual noise". The conclusion says that an unseen season
broke the guarantee on the turbines and that it must be checked on time-ordered data. Section X reports the
time-ordered level (0.10, range 0.01–0.27) next to the successful detection-time certificate.

## Real ageing against an independent reference

New paragraph E in the case study, and `experiments/real_ageing.py`. The gas-sensor data do have an independent
reference: co-located regulatory monitors for CO, NO₂ and O₃. Each sensor is regressed over the whole period on the
three reference concentrations, its temperature and humidity, a temperature-by-concentration term, and explicit
offset and gain trends. The trend terms give the real displacement from calibration.

| Finding | Value |
|---|---|
| Sensors with significant drift (\|t\| > 3) | 17 of 18 |
| NO₂ gain trend | −6 to −15 %/month (mean −10) |
| OX gain trend | −5 to −10 %/month (mean −7) |
| Mean daily alarm rate, Theorem 6(ii) with the reference-measured drift | 0.063 (max 0.098) |
| Observed | 0.024 (max 0.112); held-out calibration level 0.052 |

The ageing is large but largely common to all devices of a gas, so the network residual test barely moves: real
common-mode ageing is Level 0 (Corollary on the common baseline), as predicted. The heterogeneous remainder does not
match the consensus estimates of part C (Pearson −0.12, signs agree in 5 of 12); without a reference, part C cannot
separate ageing from temperature-dependent response, as the manuscript says. A reference model fitted on the
calibration days alone extrapolates its temperature terms and would predict a rate of 0.63. Fitting over the whole
period avoids this. Details and a figure are in the extended draft.

## Broader implication: GMP manufacturing (point 9)

We agree, and added a paragraph "Regulated manufacturing" to the extended draft (section Mapping to industrial
settings); the manuscript has no space for it.
- The theory changes the question a justification answers: not how well a model performed on historical anomalies,
  but whether the instrumentation can detect the degradation modes that matter, and within what time.
- Levels 0–1 list the drifts no monitor can see. These include, after the closed-loop study, drift of controlled
  variables that only a single transmitter measures.
- Theorem 6 gives a per-sensor detection time to set against the calibration interval (R10).
- As the reviewer says, this supplements instrument qualification and calibration; it does not replace them.

## Points not addressed experimentally

- **A tight non-asymptotic bound for operating shifts:** the bound of Proposition 4 is valid but conservative (see Q1).

## Reproducibility

All code, result files and figure scripts are in the public repository (`theory/experiments`). `make_figures.py`
regenerates every figure from the JSON results. The AI-use disclosure is unchanged.

## Length

The revision adds about two-thirds of a page; the manuscript is now 11 pages.
