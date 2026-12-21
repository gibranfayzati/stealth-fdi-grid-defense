"""External validation on the Ruan et al. (IEEE TSG 2023) FDI dataset, 30-bus part.

Downloads the split ZIP volumes from GitHub (Wang/Ruan repo
ruanjiaqi01/False-Data-Injection-Attack-Dataset), extracts the .mat files and
tests whether graph-smoothness features of the *estimated state sequences*
separate attacked from normal snapshots, with a temporal block split
(train = first 60% of indices, test = last 30%) to avoid adjacency leakage.
Angles in the dataset are in degrees (values of order a few degrees).
"""
import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
EXT = ROOT / "data" / "external"
BASE = "https://raw.githubusercontent.com/ruanjiaqi01/False-Data-Injection-Attack-Dataset/main/30-bus/"
PARTS = ["30-bus-dataset.z01", "30-bus-dataset.z02", "30-bus-dataset.z03",
         "30-bus-dataset.z04", "30-bus-dataset.zip"]
SIZES = [25600000, 25600000, 25600000, 25600000, 5397840]


def download_parts():
    EXT.mkdir(parents=True, exist_ok=True)
    for fn, exp in zip(PARTS, SIZES):
        dest = EXT / fn
        if dest.exists() and dest.stat().st_size == exp:
            print("exists", fn, flush=True)
            continue
        print("downloading", fn, flush=True)
        req = urllib.request.Request(BASE + fn, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        if dest.stat().st_size != exp:
            raise RuntimeError(f"{fn}: size {dest.stat().st_size} != expected {exp}")


def extract():
    merged = EXT / "30bus_dataset_full.zip"
    if not merged.exists():
        with open(merged, "wb") as out:
            for fn in PARTS:
                with open(EXT / fn, "rb") as f:
                    while True:
                        chunk = f.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
    outdir = EXT / "extracted"
    outdir.mkdir(exist_ok=True)
    try:
        with zipfile.ZipFile(EXT / PARTS[-1]) as z:  # spanned ZIP: open last volume
            z.extractall(outdir)
        print("extracted via zipfile spanned archive")
    except Exception as e:
        print("zipfile spanned read failed, trying tar:", type(e).__name__, str(e)[:200])
        import shutil, subprocess
        tar = shutil.which("tar")
        if tar:
            subprocess.run([tar, "-xf", str(merged), "-C", str(outdir)], check=True, timeout=600)
        else:
            tools_dir = EXT / "tools"; tools_dir.mkdir(exist_ok=True)
            zr = tools_dir / "7zr.exe"
            if not zr.exists():
                req = urllib.request.Request("https://www.7-zip.org/a/7zr.exe", headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=180) as r, open(zr, "wb") as f:
                    f.write(r.read())
            subprocess.run([str(zr), "x", "-y", f"-o{outdir}", str(merged)], check=True, timeout=600)
    mats = sorted(outdir.rglob("*.mat"))
    print("extracted:", [str(m.name) for m in mats])
    return mats


def cell_matrices(path, key):
    mat = loadmat(path, squeeze_me=True)
    arr = mat[key]
    rows_vm, rows_va = [], []
    arr = np.asarray(arr, dtype=object)
    if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] != 2:
        arr = arr.T
    for vm_cell, va_cell in arr.reshape(-1, arr.shape[-1])[:,:2]:
        rows_vm.append(np.asarray(vm_cell, dtype=float).ravel())
        rows_va.append(np.asarray(va_cell, dtype=float).ravel())
    return np.stack(rows_vm), np.stack(rows_va)


def attack_matrices(path):
    mat = loadmat(path, squeeze_me=True)
    arr = np.asarray(mat["total_attack"], dtype=object)
    vms, vas, sids = [], [], []
    for sid in range(arr.shape[0]):
        cell = arr[sid]
        vm = np.asarray(cell[1], dtype=float)
        va = np.asarray(cell[2], dtype=float)
        for s in range(vm.shape[0]):
            vms.append(vm[s]); vas.append(va[s]); sids.append(sid)
    return np.stack(vms), np.stack(vas), np.array(sids)


def smoothness_features(vm, va_deg, branches):
    import pandapower as pp
    from pandapower import networks
    net = networks.case30()
    n = len(net.bus)
    A = np.zeros((n, n))
    for a, b in branches:
        A[a, b] = 1.0; A[b, a] = 1.0
    A_norm = A / np.maximum(A.sum(axis=1, keepdims=True), 1)
    va = np.deg2rad(va_deg)
    def feats(X):
        dev = np.abs(X - X @ A_norm.T)
        f = np.stack([dev.max(axis=1), np.quantile(dev, 0.95, axis=1), dev.mean(axis=1)], axis=1)
        return f
    f_vm = feats(vm); f_va = feats(va)
    bi = np.array([a for a, _ in branches]); bj = np.array([b for _, b in branches])
    lap_vm = np.sum((vm[:, bi] - vm[:, bj]) ** 2, axis=1) / (np.sum(vm ** 2, axis=1) + 1e-12)
    lap_va = np.sum((va[:, bi] - va[:, bj]) ** 2, axis=1) / (np.sum(va ** 2, axis=1) + 1e-12)
    cols = ["vm_dev_max", "vm_dev_q95", "vm_dev_mean", "va_dev_max", "va_dev_q95", "va_dev_mean"]
    X = pd.DataFrame(np.hstack([f_vm, f_va]), columns=cols)
    X["lap_vm"] = lap_vm; X["lap_va"] = lap_va
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    if not args.skip_download:
        download_parts()
    mats = extract()
    by_name = {m.name: m for m in mats}
    normal_path = next(p for n, p in by_name.items() if "normal" in n.lower())
    attack_path = next(p for n, p in by_name.items() if "attack" in n.lower())
    print("loading normal states...", flush=True)
    vm_n, va_n = cell_matrices(normal_path, "outputvoltage")
    print("normal snapshots:", vm_n.shape)
    print("loading attack states...", flush=True)
    vm_a, va_a, sids = attack_matrices(attack_path)
    print("attack snapshots:", vm_a.shape)
    import pandapower as pp
    from pandapower import networks
    net = networks.case30()
    branches = [(int(r.from_bus), int(r.to_bus)) for _, r in net.line.iterrows()]
    if len(net.trafo):
        branches += [(int(r.hv_bus), int(r.lv_bus)) for _, r in net.trafo.iterrows()]
    print("computing smoothness features...", flush=True)
    Xn = smoothness_features(vm_n, va_n, branches)
    Xa = smoothness_features(vm_a, va_a, branches)
    n_n = len(Xn)
    tr_n = np.arange(int(0.6 * n_n)); te_n = np.arange(int(0.7 * n_n), n_n)
    tr_a = np.where(sids < int(0.6 * 10000))[0]; te_a = np.where(sids >= int(0.7 * 10000))[0]
    Xtr = pd.concat([Xn.iloc[tr_n], Xa.iloc[tr_a]]); ytr = np.r_[np.zeros(len(tr_n)), np.ones(len(tr_a))]
    Xte = pd.concat([Xn.iloc[te_n], Xa.iloc[te_a]]); yte = np.r_[np.zeros(len(te_n)), np.ones(len(te_a))]
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.07, random_state=42)
    clf.fit(Xtr, ytr)
    auc_ml = float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
    single = {}
    for col in Xte.columns:
        single[col] = float(roc_auc_score(yte, Xte[col].values))
    out = ROOT / "outputs"; out.mkdir(exist_ok=True)
    res = {"dataset": "Ruan et al. FDI 30-bus (GitHub split ZIP)", "normal_snapshots": int(n_n),
           "attack_snapshots": int(len(Xa)), "auc_ml_temporal_block_test": auc_ml,
           "auc_single_feature": single}
    (out / "external_validation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()