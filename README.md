# Stealth FDI on AC State Estimation

**When the bad-data detector is blind.** A closed-support stealth false-data
injection attack (`a_S = h_S(x_ref + c) - h_S(x_ref)`) leaves the WLS residual
distribution (near-)invariant, so the classical chi-square / largest-normalized-
residual tests cannot see it — yet the estimated state is corrupted. This repo
builds that benchmark on IEEE 118/30-bus systems (pandapower), compares the
classical baselines against a learned detector on residual + graph-smoothness
features, and reports where detection works, where it transfers, and where it
provably cannot.

## Setup

- AC power flow operating scenarios (randomised loads/generation), IEEE 118-bus
  (main, 60 base scenarios) and IEEE 30-bus (transfer, 40 bases).
- Measurement model `h(x)` from the pandapower-derived Ybus: P/Q injections,
  voltage magnitudes, from-end P/Q flows (726 measurements on case118, free
  state dimension 181). State variables are theta at non-slack buses and Vmag
  at PQ buses only (PV/slack magnitudes are fixed setpoints, as in `runpp`).
  Angles are stored relative to the slack bus.
- AC WLS estimation by Gauss-Newton (finite-difference Jacobian, validated
  against pandapower results: P injections and flows match to <1e-9 p.u.;
  Q injections differ only at shunt buses, whose reactive injection is outside
  the branch-flow injection definition used here).
- Attack variants per base scenario (same noise realisation within a base):
  `bad_data` (single gross error), `random_fdi` (sparse 2%), `stealth_lin`
  (linearised `a = Jc`), `stealth_exact_true` (oracle, exact nonlinear),
  `stealth_exact_est` (attacker uses the clean estimate, exact nonlinear),
  `stealth_smooth` (graph-smooth bump `c`), and `stealth_feasible` (replay of
  another feasible operating point's state; held out from detector training).
- Detector: HistGradientBoosting on bus-agnostic features (whitened-residual
  quantiles/fractions per measurement type, leverage statistics, and estimated-
  state graph-smoothness/range features). Validation is grouped by base
  operating scenario (GroupKFold OOF); detection rates use a 95th-percentile
  threshold on OOF normal scores with Wilson confidence intervals
  (only 60 normal bases, so FAR calibration is coarse).
- External validation: Ruan et al. (IEEE TSG 2023) 30-bus FDI dataset
  (231,201 normal + 30,000 attacked state snapshots), smoothness features only,
  temporal block split (train first 60% of indices, test last 30%).

## Results — case118, grouped OOF (AUC; chi-square in brackets)

| Attack | ML detector | Chi-square |
|---|---|---|
| random_fdi | 1.000 | 1.000 |
| stealth_exact_est / _true | 0.890 | 0.49 / 0.50 |
| stealth_lin | 0.970 | 0.930 |
| stealth_smooth | 0.749 | 0.492 |
| stealth_feasible (held-out type) | 0.406 | 0.485 |
| bad_data (scored OOF, not trained) | 0.920 | — |

Detection rate at the OOF-normal 95% threshold: exact stealth 0.65
(95% CI 0.52-0.76), smooth 0.43 (0.32-0.56), linearised 0.92, random 1.00.
Exact-stealth chi2/dof is numerically identical to the clean value per base
pair (see `outputs/chi2_invariance.png`); separation comes from state
plausibility (graph smoothness/range), not residuals.

**Transfer is weak:** ML trained on case30 scores ~0.50 AUC on case118 exact
stealth; case118->case30 gives 0.77 (exact) but still 0.50 (smooth). Chi-square
transfers its blindness faithfully. The feasible-replay attack is
indistinguishable by construction (AUC ~0.5 everywhere): a state that is itself
a feasible power-flow solution cannot be flagged from a single snapshot without
additional priors — an identifiability limit, not a model failure.

**External (Ruan 30-bus):** smoothness-only detector AUC **0.990** on the
temporal-block test split (single best feature `vm_dev_mean` alone: 0.912).

## Limitations

- Synthetic redundant meter set (all injections + Vmag + from-end flows) with
  i.i.d. noise matched to the WLS weights; sparser/correlated real metering
  will widen the oracle-vs-realistic attacker gap.
- Exact stealth requires exact topology/model knowledge and coherent compromise
  of the closed support (mean ~7% of meters for spike attacks, ~15% for smooth).
- Spike/smooth `c` are parametric families; the detector partially learns their
  fingerprint. The feasible-replay variant bounds what snapshot-only detection
  can ever achieve.
- Calibration sample sizes are small (60 normal bases); Pd CIs are wide.
- Depends on pandapower's private `_pd2ppc` conversion (pinned <4.0).

## Layout

- `main.py` — simulation, estimator, attacks, detector, plots, report
- `external_validation.py` — Ruan et al. 30-bus external check (downloads ~108 MB)
- `outputs/` — scenario features, OOF scores, results.json, report.md, plots
- `requirements.txt`

## Reproduce

```bash
pip install -r requirements.txt
python main.py                  # ~13 min: 820 scenarios, case118 + case30
python external_validation.py   # external Ruan 30-bus check
python main.py --quick          # 3-base smoke test (~35 s)
```

## References

- Ruan et al., "Super-Resolution Perception Assisted Spatiotemporal Graph Deep
  Learning against False Data Injection Attacks in Smart Grid", IEEE Trans.
  Smart Grid, 2023. DOI 10.1109/TSG.2023.3241268. Dataset:
  github.com/ruanjiaqi01/False-Data-Injection-Attack-Dataset (no license stated;
  used here for validation only, not redistributed).
- pandapower (LIKWIND), IEEE test cases case30/case118.