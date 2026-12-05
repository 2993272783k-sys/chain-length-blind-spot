"""
Series-grouped five-fold sensitivity analysis for the q-RASAR case study.

The randomization in the main q-RASAR audit (KFold with shuffle=True) can place
members of the same homologous series in both training and test folds.  This
script repeats the audit with GroupKFold, where groups are connected components
of a formula-homology graph (CH2, CF2, C2H4O and CHCl repeat-unit edges).  The
grouping is deliberately conservative: it keeps all formula-homologous isomers
together, so a test fold contains no member of a series represented in training.

Outputs
-------
results/qrasar_grouped_cv.csv
    Global and degenerate-subset Q2/MAE for Binary Morgan r=2 and Count Morgan
    r=2 under series-grouped five-fold CV, plus group counts.
"""

import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_qrasar_audit import compute_qrasar_features, dicts_to_csr

RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8")

GEN_M2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def parse_formula(formula):
    counts = defaultdict(int)
    for elem, num in re.findall(r"([A-Z][a-z]?)(\d*)", str(formula)):
        counts[elem] += int(num) if num else 1
    return counts


def homologous_delta_units(f1_str, f2_str):
    c1 = parse_formula(f1_str)
    c2 = parse_formula(f2_str)
    elems = set(c1) | set(c2)
    diff = {e: c2[e] - c1[e] for e in elems if c2[e] - c1[e] != 0}
    if not diff:
        return None, 0
    vals = list(diff.values())
    if all(v < 0 for v in vals):
        diff = {k: -v for k, v in diff.items()}
    elif not all(v > 0 for v in vals):
        return None, 0
    if set(diff) == {"C", "H"} and diff["H"] == 2 * diff["C"]:
        return "CH2", diff["C"]
    if set(diff) == {"C", "F"} and diff["F"] == 2 * diff["C"]:
        return "CF2", diff["C"]
    if set(diff) == {"C", "H", "O"} and diff["C"] == 2 * diff["O"] and diff["H"] == 4 * diff["O"]:
        return "C2H4O", diff["O"]
    if set(diff) == {"C", "H", "Cl"} and diff["C"] == diff["H"] == diff["Cl"]:
        return "CHCl", diff["C"]
    return None, 0


def formula_homology_groups(formulas):
    """Connected components of the formula-homology graph."""
    n = len(formulas)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            unit, _ = homologous_delta_units(formulas[i], formulas[j])
            if unit is not None:
                union(i, j)

    labels = np.empty(n, dtype=int)
    root_to_id = {}
    for i in range(n):
        r = find(i)
        if r not in root_to_id:
            root_to_id[r] = len(root_to_id)
        labels[i] = root_to_id[r]
    return labels


def run_grouped_case(ds_name):
    df = pd.read_csv(f"data/processed/{ds_name}.csv")
    preds = pd.read_csv(f"results/predictions/{ds_name}_loo_preds.csv")
    degen_mask = preds["is_degen"].values.astype(bool)
    y = df["y"].values.astype(np.float64)
    mols = [Chem.MolFromSmiles(s) for s in df["smiles"]]

    m2_dicts = [GEN_M2.GetSparseCountFingerprint(m).GetNonzeroElements() for m in mols]
    X_bin = dicts_to_csr(m2_dicts, binary=True)
    X_cnt = dicts_to_csr(m2_dicts, binary=False)

    X_base = np.column_stack([
        [Descriptors.TPSA(m) for m in mols],
        [Descriptors.NumHDonors(m) for m in mols],
        [Descriptors.NumHAcceptors(m) for m in mols],
        [Descriptors.NumRotatableBonds(m) for m in mols],
        [Descriptors.RingCount(m) for m in mols],
        [m.GetNumHeavyAtoms() for m in mols],
    ])

    groups = formula_homology_groups(df["formula"].astype(str).tolist())
    n_groups = int(len(np.unique(groups)))
    largest_group = int(pd.Series(groups).value_counts().iloc[0])
    gkf = GroupKFold(n_splits=5)

    rows = []
    for rep_name, X_fp, is_bin in [("Binary_Morgan_r2", X_bin, True), ("Count_Morgan_r2", X_cnt, False)]:
        oof_ridge = np.zeros(len(y))
        oof_rf = np.zeros(len(y))
        oof_cvsim = np.zeros(len(y))
        for tr_idx, te_idx in gkf.split(X_base, y, groups):
            f_tr = compute_qrasar_features(X_fp[tr_idx], y[tr_idx], X_fp[tr_idx], binary=is_bin, k=5, is_loo=True)
            f_te = compute_qrasar_features(X_fp[tr_idx], y[tr_idx], X_fp[te_idx], binary=is_bin, k=5, is_loo=False)
            oof_cvsim[te_idx] = f_te[:, 3]

            Z_tr = np.hstack([X_base[tr_idx], f_tr])
            Z_te = np.hstack([X_base[te_idx], f_te])
            sc = StandardScaler()
            Z_tr_s = sc.fit_transform(Z_tr)
            Z_te_s = sc.transform(Z_te)

            oof_ridge[te_idx] = Ridge(alpha=1.0).fit(Z_tr_s, y[tr_idx]).predict(Z_te_s)
            rf = RandomForestRegressor(
                n_estimators=150, max_depth=12, random_state=2026, n_jobs=-1
            ).fit(Z_tr, y[tr_idx])
            oof_rf[te_idx] = rf.predict(Z_te)

        pct_zero_cvsim = float(np.mean(oof_cvsim[degen_mask] < 1e-6) * 100.0)
        for model_name, oof in [("qRASAR_Ridge", oof_ridge), ("qRASAR_RF", oof_rf)]:
            rows.append({
                "dataset": ds_name,
                "grouping": "formula_homology",
                "n_groups": n_groups,
                "largest_group": largest_group,
                "similarity_kernel": rep_name,
                "model": model_name,
                "Global_Q2": round(float(r2_score(y, oof)), 4),
                "Global_MAE": round(float(mean_absolute_error(y, oof)), 4),
                "Degen_Q2": round(float(r2_score(y[degen_mask], oof[degen_mask])), 4),
                "Degen_MAE": round(float(mean_absolute_error(y[degen_mask], oof[degen_mask])), 4),
                "Degen_Pct_CVsim_Zero": round(pct_zero_cvsim, 1),
            })
    return rows


if __name__ == "__main__":
    all_rows = []
    for ds in ["OPERA_VP", "BCF_Curated", "EnviroTox_INVERT"]:
        print(f"[GROUPED CV] {ds}")
        all_rows.extend(run_grouped_case(ds))
    out = pd.DataFrame(all_rows)
    os.makedirs("results", exist_ok=True)
    out.to_csv("results/qrasar_grouped_cv.csv", index=False)
    print(out.to_string(index=False))
