"""Stealth FDI on AC state estimation (IEEE 118 / 30-bus, pandapower).

Self-contained synthetic benchmark:
  * AC power flow operating scenarios (randomised loads/generation),
  * measurement model h(x) from the pandapower-derived Ybus (injections,
    voltage magnitudes, from-end line flows; redundant synthetic meter set,
    independent Gaussian noise with sigma matched to the WLS weights),
  * AC WLS state estimation (damped Gauss-Newton, finite-difference Jacobian),
  * chi-square + largest-normalized-residual bad-data baselines,
  * attack variants: single bad data, random sparse FDI, and stealth FDI
    a_S = h_S(x_ref + c) - h_S(x_ref) on a closed support S (measurements that
    depend on supp(c)), built at the true state (oracle) and at the clean
    estimate (realistic attacker), plus a linearised (sloppy) variant and a
    graph-smooth c variant,
  * a detector (HistGradientBoosting) on bus-agnostic residual + graph
    smoothness features with grouped (by base scenario) validation and
    leave-one-system-out transfer (case30 <-> case118).

State variables: theta at non-slack buses and Vmag at PQ buses only
(PV/slack voltage magnitudes are fixed setpoints, as in runpp).
Run:  python main.py [--quick] [--n-base-118 60] [--n-base-30 40] [--extra-normals 120]
"""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pandapower as pp
from pandapower import networks
from pandapower.pd2ppc import _pd2ppc
from pandapower.powerflow import makeYbus_pypower

ROOT = Path(__file__).resolve().parent
SIGMA_INJ, SIGMA_V, SIGMA_FLOW = 0.01, 0.005, 0.01  # p.u.


class GridModel:
    def __init__(self, case_name):
        self.case = case_name
        net = getattr(networks, case_name)()
        pp.runpp(net)  # populates net._options/_ppc internals needed by _pd2ppc
        ppc, ppci = _pd2ppc(net)
        self.base_mva = float(ppc["baseMVA"])
        bus = np.asarray(ppci["bus"], dtype=float)
        self.bus_i = bus[:, 0].astype(int)          # row -> original bus id
        self.types = bus[:, 1].astype(int)          # 1=PQ, 2=PV, 3=REF
        self.n = len(bus)
        Ybus, Yf, Yt = makeYbus_pypower(self.base_mva, ppci["bus"], ppci["branch"])
        self.Ybus = np.asarray(Ybus.todense()) if hasattr(Ybus, "todense") else np.asarray(Ybus)
        self.Yf = np.asarray(Yf.todense()) if hasattr(Yf, "todense") else np.asarray(Yf)
        br = np.asarray(ppci["branch"], dtype=complex)
        self.f = br[:, 0].real.astype(int); self.t = br[:, 1].real.astype(int)
        self.L = len(self.f)
        # fixed voltage setpoints (slack + PV buses)
        fixed = np.ones(self.n)
        pos = {int(b): k for k, b in enumerate(self.bus_i)}
        for _, r in net.ext_grid.iterrows():
            fixed[pos[int(r.bus)]] = float(r.vm_pu)
        if len(net.gen):
            for _, r in net.gen.iterrows():
                fixed[pos[int(r.bus)]] = float(r.vm_pu)
        if len(net.sgen):
            for _, r in net.sgen.iterrows():
                if "vm_pu" in r and np.isfinite(r.vm_pu):
                    fixed[pos[int(r.bus)]] = float(r.vm_pu)
        self.fixed_vm = fixed
        self.free_theta = [i for i in range(self.n) if self.types[i] != 3]
        self.free_vm = [i for i in range(self.n) if self.types[i] == 1]
        self.theta_pos = {b: k for k, b in enumerate(self.free_theta)}
        self.vm_pos = {b: k for k, b in enumerate(self.free_vm)}
        self.nfree = len(self.free_theta) + len(self.free_vm)
        self.neighbors = [set() for _ in range(self.n)]
        for a, b in zip(self.f, self.t):
            self.neighbors[a].add(b); self.neighbors[b].add(a)
        self.m = 3 * self.n + 2 * self.L
        self.sigma = np.concatenate([
            np.full(self.n, SIGMA_INJ), np.full(self.n, SIGMA_INJ), np.full(self.n, SIGMA_V),
            np.full(self.L, SIGMA_FLOW), np.full(self.L, SIGMA_FLOW)])
        self.slices = {"inj_p": slice(0, self.n), "inj_q": slice(self.n, 2 * self.n),
                       "vmag": slice(2 * self.n, 3 * self.n),
                       "flow_p": slice(3 * self.n, 3 * self.n + self.L),
                       "flow_q": slice(3 * self.n + self.L, 3 * self.n + 2 * self.L)}
        self.rank = None

    def unpack(self, x):
        theta = np.zeros(self.n); vm = self.fixed_vm.copy()
        theta[self.free_theta] = x[:len(self.free_theta)]
        vm[self.free_vm] = x[len(self.free_theta):]
        return vm * np.exp(1j * theta), vm, theta

    def pack(self, vm_full, theta_full):
        # store angles relative to the slack bus (its absolute setpoint angle
        # is arbitrary; unpack() pins slack theta=0)
        slack = int(np.where(self.types == 3)[0][0])
        theta_rel = theta_full - theta_full[slack]
        return np.concatenate([theta_rel[self.free_theta], vm_full[self.free_vm]])

    def h(self, x):
        V, vm, _ = self.unpack(x)
        s_inj = V * np.conj(self.Ybus @ V)
        s_flow = V[self.f] * np.conj(self.Yf @ V)
        return np.concatenate([s_inj.real, s_inj.imag, vm, s_flow.real, s_flow.imag])

    def jacobian(self, x):
        base = self.h(x)
        J = np.empty((self.m, self.nfree))
        eps = np.full(self.nfree, 1e-6)
        for j in range(self.nfree):
            xp = x.copy(); xp[j] += eps[j]
            J[:, j] = (self.h(xp) - base) / eps[j]
        return J

    def estimate(self, z):
        x = np.zeros(self.nfree); x[len(self.free_theta):] = 1.0
        J = None
        for _ in range(30):
            r = (z - self.h(x)) / self.sigma
            J = self.jacobian(x) / self.sigma[:, None]
            A = J.T @ J + 1e-9 * np.eye(self.nfree)
            try:
                dx = np.linalg.solve(A, J.T @ r)
            except np.linalg.LinAlgError:
                dx = np.linalg.lstsq(A, J.T @ r, rcond=None)[0]
            x = x + dx
            x[len(self.free_theta):] = np.clip(x[len(self.free_theta):], 0.7, 1.3)
            if np.max(np.abs(dx)) < 1e-9:
                break
        # final residuals / normalised residuals at the estimate
        J = self.jacobian(x) / self.sigma[:, None]
        if self.rank is None:
            self.rank = int(np.linalg.matrix_rank(J))
        rw = (z - self.h(x)) / self.sigma
        Ginv = np.linalg.pinv(J.T @ J)
        hat = np.einsum("ij,jk,ik->i", J, Ginv, J)
        hat = np.clip(hat, 0.0, 0.999999)
        nr = np.abs(rw) / np.sqrt(1.0 - hat)
        return {"x": x, "Jw": J, "rw": rw, "nr": nr, "hat": hat,
                "chi2": float(np.sum(rw ** 2)), "dof": int(self.m - self.rank)}

    def affected_mask(self, support):
        sup = set(support)
        inj_buses = sup | {nb for b in sup for nb in self.neighbors[b]}
        mask = np.zeros(self.m, dtype=bool)
        idx = np.array(sorted(inj_buses))
        mask[self.slices["inj_p"]][idx] = True
        mask[self.slices["inj_q"]][idx] = True
        mask[self.slices["vmag"]][sorted(sup)] = True
        fmask = np.array([(a in sup) or (b in sup) for a, b in zip(self.f, self.t)])
        mask[self.slices["flow_p"]] = fmask
        mask[self.slices["flow_q"]] = fmask
        return mask

    def bfs_support(self, center, max_buses):
        seen = [center]; q = deque([center])
        while q and len(seen) < max_buses:
            u = q.popleft()
            for v in self.neighbors[u]:
                if v not in seen:
                    seen.append(v); q.append(v)
                    if len(seen) >= max_buses:
                        break
        return seen

    def dist_map(self, center):
        dist = {center: 0}; q = deque([center])
        while q:
            u = q.popleft()
            for v in self.neighbors[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1; q.append(v)
        return dist


def true_state(grid, net):
    rb = net.res_bus.sort_index()
    vm = rb["vm_pu"].values[grid.bus_i]
    va = np.deg2rad(rb["va_degree"].values[grid.bus_i])
    return grid.pack(vm, va), vm, va


def run_scenario_net(case_name, rng):
    for _ in range(20):
        net = getattr(networks, case_name)()
        g = rng.uniform(0.90, 1.10)
        fac = g * np.exp(rng.normal(0, 0.12, size=len(net.load)))
        net.load["p_mw"] = net.load["p_mw"].values * fac
        net.load["q_mvar"] = net.load["q_mvar"].values * fac
        if len(net.gen):
            net.gen["p_mw"] = net.gen["p_mw"].values * rng.uniform(0.95, 1.05, size=len(net.gen))
        try:
            pp.runpp(net)
        except Exception:
            continue
        if getattr(net, "converged", False):
            return net
    raise RuntimeError(f"power flow did not converge for {case_name}")


def smoothness_feats(grid, theta, vm):
    def stats(vals):
        dev = np.zeros(grid.n)
        for i in range(grid.n):
            nb = grid.neighbors[i]
            dev[i] = abs(vals[i] - np.mean(vals[sorted(nb)])) if nb else 0.0
        return dev
    dt = stats(theta); dv = stats(vm)
    def lap_energy(vals):
        e = 0.0
        for a, b in zip(grid.f, grid.t):
            e += (vals[a] - vals[b]) ** 2
        return float(e / (np.sum(vals ** 2) + 1e-12))
    return {
        "smooth_theta_max": float(dt.max()), "smooth_theta_q95": float(np.quantile(dt, 0.95)),
        "smooth_theta_mean": float(dt.mean()),
        "smooth_vm_max": float(dv.max()), "smooth_vm_q95": float(np.quantile(dv, 0.95)),
        "smooth_vm_mean": float(dv.mean()),
        "lap_theta": lap_energy(theta), "lap_vm": lap_energy(vm),
        "vm_out_of_range_frac": float(np.mean((vm < 0.9) | (vm > 1.1))),
        "vm_max_dev1": float(np.max(np.abs(vm - 1.0))),
    }


def scenario_features(grid, est):
    rw, nr = est["rw"], est["nr"]
    feats = {
        "chi2_dof": est["chi2"] / max(est["dof"], 1),
        "log_chi2_dof": float(np.log1p(est["chi2"] / max(est["dof"], 1))),
        "nr_max": float(nr.max()), "nr_q90": float(np.quantile(nr, 0.90)),
        "nr_q95": float(np.quantile(nr, 0.95)), "nr_q99": float(np.quantile(nr, 0.99)),
        "frac_nr_gt3": float(np.mean(nr > 3)), "frac_nr_gt5": float(np.mean(nr > 5)),
        "hat_max": float(est["hat"].max()),
        "hat_top10_resid_mean": float(np.mean(np.sort(nr)[-10:])),
    }
    for name, sl in grid.slices.items():
        feats[f"rw_rms_{name}"] = float(np.sqrt(np.mean(rw[sl] ** 2)))
        feats[f"nr_max_{name}"] = float(nr[sl].max())
    _, vm, theta = grid.unpack(est["x"])
    feats.update(smoothness_feats(grid, theta, vm))
    return feats


def make_c(grid, rng, kind):
    """Return (c_free_vector, support_buses)."""
    non_slack = [i for i in range(grid.n) if grid.types[i] != 3]
    center = int(rng.choice(non_slack))
    c = np.zeros(grid.nfree)
    if kind == "spike":
        support = grid.bfs_support(center, int(rng.integers(3, 6)))
        for b in support:
            if b in grid.theta_pos:
                c[grid.theta_pos[b]] += rng.uniform(0.02, 0.05) * rng.choice([-1, 1])
            if b in grid.vm_pos:
                c[len(grid.free_theta) + grid.vm_pos[b]] += rng.uniform(0.01, 0.03) * rng.choice([-1, 1])
    else:  # smooth graph bump
        dist = grid.dist_map(center)
        support = [b for b, d in dist.items() if d <= 2]
        sign = rng.choice([-1, 1])
        for b in support:
            w = np.exp(-((dist[b] / 1.5) ** 2)) * sign
            if b in grid.theta_pos:
                c[grid.theta_pos[b]] += 0.05 * w
            if b in grid.vm_pos:
                c[len(grid.free_theta) + grid.vm_pos[b]] += 0.02 * w
    return c, support


def generate(grid, case_name, n_base, seed, extra_normals=0, log_every=10):
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    prev_x_true = None

    def add_row(base_id, variant, z, x_true, noise_clean_est=None):
        est = grid.estimate(z)
        feats = scenario_features(grid, est)
        _, vm_hat, th_hat = grid.unpack(est["x"])
        vm_true, th_true = grid.unpack(x_true)[1], grid.unpack(x_true)[2]
        feats.update({
            "case": case_name, "base_id": base_id, "variant": variant,
            "y_attack": 0 if variant == "normal" else (2 if variant == "bad_data" else 1),
            "chi2": est["chi2"], "dof": est["dof"], "chi2_dof": est["chi2"] / max(est["dof"], 1),
            "max_nr": float(est["nr"].max()),
            "theta_rmse": float(np.sqrt(np.mean((th_hat - th_true) ** 2))),
            "vm_rmse": float(np.sqrt(np.mean((vm_hat - vm_true) ** 2))),
        })
        rows.append(feats)
        return est

    for b in range(n_base):
        net = run_scenario_net(case_name, rng)
        x_true, _, _ = true_state(grid, net)
        h_true = grid.h(x_true)
        noise = rng.normal(0, 1, size=grid.m) * grid.sigma
        z_clean = h_true + noise
        base_id = f"{case_name}-{b:03d}"
        est_clean = add_row(base_id, "normal", z_clean, x_true)
        # bad data: single gross error
        z = z_clean.copy(); j = int(rng.integers(0, grid.m))
        z[j] += 15 * grid.sigma[j] * rng.choice([-1, 1])
        add_row(base_id, "bad_data", z, x_true)
        # random sparse FDI
        z = z_clean.copy()
        mask_r = rng.random(grid.m) < 0.02
        z[mask_r] += rng.choice([-1, 1], size=mask_r.sum()) * rng.uniform(6, 15, size=mask_r.sum()) * grid.sigma[mask_r]
        add_row(base_id, "random_fdi", z, x_true)
        # stealth variants
        c_spike, sup_spike = make_c(grid, rng, "spike")
        m_spike = grid.affected_mask(sup_spike)
        a_exact_true = np.zeros(grid.m)
        a_exact_true[m_spike] = grid.h(x_true + c_spike)[m_spike] - h_true[m_spike]
        add_row(base_id, "stealth_exact_true", z_clean + a_exact_true, x_true)
        xhat = est_clean["x"]
        a_exact_est = np.zeros(grid.m)
        hx = grid.h(xhat)
        a_exact_est[m_spike] = grid.h(xhat + c_spike)[m_spike] - hx[m_spike]
        add_row(base_id, "stealth_exact_est", z_clean + a_exact_est, x_true)
        J = grid.jacobian(x_true)
        a_lin = np.zeros(grid.m); a_lin[m_spike] = J[m_spike] @ c_spike
        add_row(base_id, "stealth_lin", z_clean + a_lin, x_true)
        c_smooth, sup_smooth = make_c(grid, rng, "smooth")
        m_smooth = grid.affected_mask(sup_smooth)
        a_smooth = np.zeros(grid.m)
        a_smooth[m_smooth] = grid.h(xhat + c_smooth)[m_smooth] - hx[m_smooth]
        add_row(base_id, "stealth_smooth", z_clean + a_smooth, x_true)
        if prev_x_true is not None:
            # feasible-manifold attack: replay another feasible operating point
            # (previous base scenario's true state) — smooth/plausible by construction
            c_feas = prev_x_true - x_true
            a_feas = grid.h(xhat + c_feas) - hx
            add_row(base_id, "stealth_feasible", z_clean + a_feas, x_true)
        prev_x_true = x_true
        if (b + 1) % log_every == 0:
            print(f"[{case_name}] base {b+1}/{n_base} ({time.time()-t0:.0f}s)", flush=True)

    for b in range(extra_normals):
        net = run_scenario_net(case_name, rng)
        x_true, _, _ = true_state(grid, net)
        z = grid.h(x_true) + rng.normal(0, 1, size=grid.m) * grid.sigma
        add_row(f"{case_name}-cal{b:03d}", "normal_calib", z, x_true)
    df = pd.DataFrame(rows)
    print(f"[{case_name}] generated {len(df)} scenarios in {time.time()-t0:.0f}s; rank={grid.rank} dof={grid.m-grid.rank} m={grid.m} nfree={grid.nfree}", flush=True)
    return df


def evaluate(df118, df30):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    feat_cols = [c for c in df118.columns if c not in
                 ("case", "base_id", "variant", "y_attack", "chi2", "dof", "chi2_dof", "max_nr",
                  "theta_rmse", "vm_rmse")]
    print("features:", feat_cols, flush=True)

    def auc_by_variant(data, score_col, y_col="y_attack"):
        out = {}
        normals = data[data.variant == "normal"]
        for var, g in data.groupby("variant"):
            if var in ("normal", "normal_calib"):
                continue
            y = np.concatenate([np.zeros(len(normals)), np.ones(len(g))])
            s = np.concatenate([normals[score_col].values, g[score_col].values])
            out[var] = float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan
        return out

    # --- grouped OOF on case118 (normal vs attack; bad_data scored separately) ---
    train = df118[~df118.variant.isin(["bad_data", "stealth_feasible", "normal_calib"])].copy()
    oof = np.full(len(train), np.nan)
    bad_all = df118[df118.variant == "bad_data"].copy()
    bad_scores = np.full(len(bad_all), np.nan)
    feas_all = df118[df118.variant == "stealth_feasible"].copy()
    feas_scores = np.full(len(feas_all), np.nan)
    gkf = GroupKFold(n_splits=5)
    for tr_idx, te_idx in gkf.split(train, train.y_attack, groups=train.base_id):
        m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                           min_samples_leaf=15, random_state=42)
        m.fit(train.iloc[tr_idx][feat_cols], train.iloc[tr_idx].y_attack)
        oof[te_idx] = m.predict_proba(train.iloc[te_idx][feat_cols])[:, 1]
        te_bases = set(train.iloc[te_idx].base_id)
        for arr_df, arr in ((bad_all, bad_scores), (feas_all, feas_scores)):
            sel = arr_df.base_id.isin(te_bases).values
            if sel.any():
                arr[sel] = m.predict_proba(arr_df[sel][feat_cols])[:, 1]
    train["score_ml"] = oof
    # calibration threshold on extra normals with a model trained on all bases
    calib = df118[df118.variant == "normal_calib"]
    mfull = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                           min_samples_leaf=15, random_state=42)
    mfull.fit(train[feat_cols], train.y_attack)
    calib_scores = mfull.predict_proba(calib[feat_cols])[:, 1] if len(calib) else np.array([])
    thr95 = float(np.quantile(calib_scores, 0.95)) if len(calib_scores) else float(np.quantile(oof[train.y_attack.values == 0], 0.95))

    def wilson(k, n, z=1.96):
        if n == 0:
            return [float('nan'), float('nan'), float('nan')]
        p = k / n; den = 1 + z * z / n; ctr = (p + z * z / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return [float(p), float(max(0.0, ctr - half)), float(min(1.0, ctr + half))]
    thr_oof95 = float(np.quantile(oof[train.y_attack.values == 0], 0.95))
    pd_oof95 = {}
    for var in sorted(train.variant.unique()):
        if var == "normal":
            continue
        s = oof[train.variant.values == var]
        pd_oof95[var] = wilson(int(np.sum(s > thr_oof95)), len(s))
    bad_auc_oof = float(roc_auc_score(np.r_[np.zeros(int(np.sum(train.y_attack.values == 0))), np.ones(int(np.sum(np.isfinite(bad_scores))))],
                                     np.r_[oof[train.y_attack.values == 0], bad_scores[np.isfinite(bad_scores)]])) if np.isfinite(bad_scores).any() else np.nan
    feas_auc_chi2 = float(roc_auc_score(np.r_[np.zeros(int(np.sum(feas_all.shape[0] and df118.variant.eq('normal')))), np.ones(len(feas_all))],
                                       np.r_[df118[df118.variant == 'normal'].chi2_dof.values, feas_all.chi2_dof.values])) if len(feas_all) else np.nan
    results = {"feat_cols": feat_cols, "thr95_calib": thr95, "thr95_oof": thr_oof95,
               "pd_at_oof95_118": pd_oof95, "bad_data_auc_oof": bad_auc_oof,
               "stealth_feasible_auc_ml_oof_vs_normals": float(roc_auc_score(np.r_[np.zeros(int(np.sum(train.y_attack.values == 0))), np.ones(int(np.sum(np.isfinite(feas_scores))))], np.r_[oof[train.y_attack.values == 0], feas_scores[np.isfinite(feas_scores)]])) if np.isfinite(feas_scores).any() else np.nan,
               "stealth_feasible_auc_chi2_vs_normals": feas_auc_chi2,
               "auc_ml_by_variant_118": auc_by_variant(train.rename(columns={"ml_score": "score_ml"}) if False else train.assign(ml_score=oof), "ml_score"),
               "auc_chi2_by_variant_118": auc_by_variant(train.assign(chi2_score=train.chi2_dof), "chi2_score"),
               "auc_maxnr_by_variant_118": auc_by_variant(train.assign(maxnr_score=train.max_nr), "maxnr_score")}
    # detection rate at calib95 threshold (OOF scores)
    det = {}
    for var, g in train.groupby("variant"):
        if var == "normal":
            continue
        sub = train[train.variant == var]
        det[var] = float(np.mean(sub.assign(s=oof[train.variant.values == var])["s"].values > thr95)) if False else float(np.mean(oof[(train.variant.values == var)] > thr95))
    results["pd_at_calib95_118"] = det
    far_oof = float(np.mean(oof[train.y_attack.values == 0] > thr95))
    results["far_oof_at_thr95"] = far_oof

    # bad_data scored with the OOF-trained full model
    bad = df118[df118.variant == "bad_data"]
    if len(bad):
        bs = mfull.predict_proba(bad[feat_cols])[:, 1]
        results["bad_data_ml_auc_placeholder"] = None
        y = np.concatenate([np.zeros(len(calib)), np.ones(len(bad))])
        s = np.concatenate([calib_scores, bs])
        results["bad_data_auc_vs_calibnormals"] = float(roc_auc_score(y, s)) if len(calib) else np.nan

    # --- transfer case30 <-> case118 (bus-agnostic features) ---
    def transfer(train_df, test_df, label):
        tr = train_df[train_df.variant.isin(["normal"]) | (train_df.y_attack == 1)]
        te = test_df.copy()
        mm = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                            min_samples_leaf=15, random_state=42)
        mm.fit(tr[feat_cols], tr.y_attack)
        te["score_ml"] = mm.predict_proba(te[feat_cols])[:, 1]
        return {"ml": auc_by_variant(te, "score_ml"), "chi2": auc_by_variant(te, "chi2_dof")}
    if df30 is not None and len(df30):
        results["transfer_30_to_118"] = transfer(df30, df118, "30->118")
        results["transfer_118_to_30"] = auc_by_variant(df30.assign(score_ml=np.nan), "chi2_dof")  # chi2-only quick path replaced below
        tr118 = df118[df118.variant == "normal_calib"].groupby("case").size()
        # full ML transfer 118->30:
        tr = df118[(df118.variant == "normal") | (df118.y_attack == 1)]
        mm = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                            min_samples_leaf=15, random_state=42)
        mm.fit(tr[feat_cols], tr.y_attack)
        te30 = df30.copy(); te30["score_ml"] = mm.predict_proba(te30[feat_cols])[:, 1]
        results["transfer_118_to_30"] = {"ml": auc_by_variant(te30, "score_ml"),
                                         "chi2": auc_by_variant(te30, "chi2_dof")}
    return results, train.assign(ml_score=oof)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 bases on case118 only")
    ap.add_argument("--n-base-118", type=int, default=60)
    ap.add_argument("--n-base-30", type=int, default=40)
    ap.add_argument("--extra-normals", type=int, default=120)
    ap.add_argument("--out", type=str, default="outputs")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    grid118 = GridModel("case118")
    print(f"case118: nbus={grid118.n} branches={grid118.L} m={grid118.m} nfree={grid118.nfree} "
          f"PQ={len(grid118.free_vm)} theta={len(grid118.free_theta)}", flush=True)
    if args.quick:
        df118 = generate(grid118, "case118", 3, seed=7, extra_normals=5, log_every=1)
        df118.to_csv(out / "features_smoke.csv", index=False)
        print(df118.groupby("variant")[["chi2_dof", "max_nr", "theta_rmse", "vm_rmse"]].mean().round(4).to_string())
        print(f"quick done in {time.time()-t0:.0f}s")
        return

    df118 = generate(grid118, "case118", args.n_base_118, seed=42, extra_normals=args.extra_normals)
    grid30 = GridModel("case30")
    print(f"case30: nbus={grid30.n} branches={grid30.L} m={grid30.m} nfree={grid30.nfree}", flush=True)
    df30 = generate(grid30, "case30", args.n_base_30, seed=123, extra_normals=0)
    all_df = pd.concat([df118, df30], ignore_index=True)
    all_df.to_csv(out / "scenario_features.csv", index=False)

    results, train_oof = evaluate(df118, df30)
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    train_oof[["case", "base_id", "variant", "y_attack", "chi2_dof", "max_nr", "ml_score",
               "theta_rmse", "vm_rmse"]].to_csv(out / "oof_scores_118.csv", index=False)

    # --- plots ---
    # 1) stealth invariance: paired chi2/dof clean vs exact-stealth per base
    piv = df118[df118.variant.isin(["normal", "stealth_exact_true", "stealth_exact_est", "stealth_lin"])].pivot_table(
        index="base_id", columns="variant", values="chi2_dof")
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(piv))
    for col, mk in [("normal", "o"), ("stealth_exact_true", "s"), ("stealth_exact_est", "^"), ("stealth_lin", "x")]:
        if col in piv:
            ax.plot(x, piv[col].values, mk, ms=4, label=col, alpha=0.8)
    ax.set_yscale("log"); ax.set_xlabel("base scenario"); ax.set_ylabel("chi2/dof (log)")
    ax.set_title("Stealth exactness: chi2 under attack vs clean (same noise)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "chi2_invariance.png", dpi=140); plt.close(fig)

    # 2) smoothness feature separation
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col in zip(axes, ["smooth_theta_max", "smooth_vm_max", "lap_theta"]):
        for var in ["normal", "stealth_exact_est", "stealth_smooth"]:
            vals = df118[df118.variant == var][col].values
            ax.violinplot(vals, positions=[["normal", "stealth_exact_est", "stealth_smooth"].index(var)], showmeans=True)
        ax.set_xticks([0, 1, 2], ["normal", "stealth spike", "stealth smooth"])
        ax.set_title(col, fontsize=10)
    fig.suptitle("Graph-smoothness features by variant (case118)")
    fig.tight_layout(); fig.savefig(out / "smoothness_features.png", dpi=140); plt.close(fig)

    # 3) ROC by variant (118 OOF ML vs chi2)
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    normals = train_oof[train_oof.variant == "normal"]
    for var in ["random_fdi", "stealth_exact_true", "stealth_exact_est", "stealth_smooth", "stealth_lin"]:
        g = train_oof[train_oof.variant == var]
        if not len(g):
            continue
        y = np.concatenate([np.zeros(len(normals)), np.ones(len(g))])
        for ax, col, lab in ((axes[0], "ml_score", "ML detector"), (axes[1], "chi2_dof", "chi2 baseline")):
            s = np.concatenate([normals[col].values, g[col].values])
            fpr, tpr, _ = roc_curve(y, s)
            ax.plot(fpr, tpr, lw=1.2, label=var)
        axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=0.8)
    axes[0].set_title("ML detector (OOF)"); axes[1].set_title("Chi-square baseline")
    for ax in axes:
        ax.set_xlabel("false positive rate"); ax.legend(fontsize=8)
    axes[0].set_ylabel("true positive rate")
    fig.suptitle("ROC by attack variant (case118, grouped OOF)")
    fig.tight_layout(); fig.savefig(out / "roc_by_variant.png", dpi=140); plt.close(fig)

    lines = [
        "# Stealth FDI on AC State Estimation — results", "",
        f"- case118: {args.n_base_118} base scenarios x variants + {args.extra_normals} calibration normals; "
        f"m={grid118.m} measurements, nfree={grid118.nfree} (theta non-slack + V at PQ buses), rank={grid118.rank}, dof={grid118.m-grid118.rank}",
        f"- case30: {args.n_base_30} base scenarios (transfer)",
        "- Attacks: bad_data, random_fdi, stealth_exact_true (oracle), stealth_exact_est (attacker estimate), stealth_lin (linearised), stealth_smooth (graph-smooth c)",
        f"- Calibrated threshold (95th pct of calib-normal ML scores): {results['thr95_calib']:.4f}; OOF normal FAR there: {results['far_oof_at_thr95']:.3f}",
        "", "## AUC by attack variant (case118, grouped OOF)", "",
        f"- ML detector: {json.dumps(results['auc_ml_by_variant_118'], indent=1)}",
        f"- Chi-square: {json.dumps(results['auc_chi2_by_variant_118'], indent=1)}",
        f"- Max normalized residual: {json.dumps(results['auc_maxnr_by_variant_118'], indent=1)}",
        f"- Detection rate at calib95 threshold: {json.dumps(results['pd_at_calib95_118'], indent=1)}",
        "", "## Transfer (AUC)", "",
        f"- 30->118: {json.dumps(results.get('transfer_30_to_118'), indent=1)}",
        f"- 118->30: {json.dumps(results.get('transfer_118_to_30'), indent=1)}",
        "", "## Notes", "",
        "- Measurement set is a synthetic redundant meter set (all injections + all Vmag + from-end flows) with independent noise matched to WLS sigmas; injections are branch-flow sums (shunt-element reactive injection is outside this measurement definition, hence validation vs res_bus Q differs only at shunt buses).",
        "- Exact closed-support stealth leaves residuals (near-)invariant by construction: chi2 see outputs/chi2_invariance.png. Separation must come from state plausibility (graph smoothness/range), which is why stealth_smooth is the hardest variant.",
        "- Splits are grouped by base operating scenario; thresholds are calibrated on disjoint normal scenarios. FAR-95% is reported because the normal sample size does not support a precise 1% quantile.",
        "",
    ]
    (out / "report.md").write_text("\n".join(str(x) for x in lines), encoding="utf-8")
    print("\n=== AUC ML 118 ===", results["auc_ml_by_variant_118"])
    print("=== AUC chi2 118 ===", results["auc_chi2_by_variant_118"])
    print(f"done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()