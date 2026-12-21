# Stealth FDI on AC State Estimation — results

- case118: 60 base scenarios x variants + 120 calibration normals; m=726 measurements, nfree=181 (theta non-slack + V at PQ buses), rank=181, dof=545
- case30: 40 base scenarios (transfer)
- Attacks: bad_data, random_fdi, stealth_exact_true (oracle), stealth_exact_est (attacker estimate), stealth_lin (linearised), stealth_smooth (graph-smooth c)
- Calibrated threshold (95th pct of calib-normal ML scores): 0.9998; OOF normal FAR there: 0.000

## AUC by attack variant (case118, grouped OOF)

- ML detector: {
 "random_fdi": 1.0,
 "stealth_exact_est": 0.8901388888888888,
 "stealth_exact_true": 0.8901388888888888,
 "stealth_lin": 0.9697222222222222,
 "stealth_smooth": 0.7491666666666668
}
- Chi-square: {
 "random_fdi": 1.0,
 "stealth_exact_est": 0.4916666666666667,
 "stealth_exact_true": 0.49972222222222223,
 "stealth_lin": 0.9297222222222221,
 "stealth_smooth": 0.4916666666666667
}
- Max normalized residual: {
 "random_fdi": 1.0,
 "stealth_exact_est": 0.49986111111111114,
 "stealth_exact_true": 0.5029166666666667,
 "stealth_lin": 0.9480555555555555,
 "stealth_smooth": 0.4984722222222222
}
- Detection rate at calib95 threshold: {
 "random_fdi": 0.9333333333333333,
 "stealth_exact_est": 0.45,
 "stealth_exact_true": 0.45,
 "stealth_lin": 0.8166666666666667,
 "stealth_smooth": 0.2833333333333333
}

## Transfer (AUC)

- 30->118: {
 "ml": {
  "bad_data": 0.4469444444444445,
  "random_fdi": 0.6172222222222222,
  "stealth_exact_est": 0.5006944444444444,
  "stealth_exact_true": 0.5063888888888888,
  "stealth_feasible": 0.5180790960451978,
  "stealth_lin": 0.5016666666666667,
  "stealth_smooth": 0.5020833333333333
 },
 "chi2": {
  "bad_data": 0.9919444444444445,
  "random_fdi": 1.0,
  "stealth_exact_est": 0.4916666666666667,
  "stealth_exact_true": 0.49972222222222223,
  "stealth_feasible": 0.4853107344632769,
  "stealth_lin": 0.9297222222222221,
  "stealth_smooth": 0.4916666666666667
 }
}
- 118->30: {
 "ml": {
  "bad_data": 0.66875,
  "random_fdi": 0.830625,
  "stealth_exact_est": 0.768125,
  "stealth_exact_true": 0.78375,
  "stealth_feasible": 0.5096153846153846,
  "stealth_lin": 0.9412499999999999,
  "stealth_smooth": 0.5025
 },
 "chi2": {
  "bad_data": 1.0,
  "random_fdi": 0.985625,
  "stealth_exact_est": 0.48750000000000004,
  "stealth_exact_true": 0.49812500000000004,
  "stealth_feasible": 0.49423076923076925,
  "stealth_lin": 0.861875,
  "stealth_smooth": 0.48750000000000004
 }
}

## Notes

- Measurement set is a synthetic redundant meter set (all injections + all Vmag + from-end flows) with independent noise matched to WLS sigmas; injections are branch-flow sums (shunt-element reactive injection is outside this measurement definition, hence validation vs res_bus Q differs only at shunt buses).
- Exact closed-support stealth leaves residuals (near-)invariant by construction: chi2 see outputs/chi2_invariance.png. Separation must come from state plausibility (graph smoothness/range), which is why stealth_smooth is the hardest variant.
- Splits are grouped by base operating scenario; thresholds are calibrated on disjoint normal scenarios. FAR-95% is reported because the normal sample size does not support a precise 1% quantile.
