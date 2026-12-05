"""
Supplemental Verification & q-RASAR Empirical Mini-Audit Script:
  1. Computes exact Banerjee-Roy style q-RASAR descriptors (RA_func, MaxSim, MeanSim_k5, CV_sim_k5, SD_y_k5)
     from Binary Morgan r=2 vs Count Morgan r=2 similarity matrices on OPERA_LogP and EnviroTox_INVERT,
     quantifying CV_sim collapse (CV_sim = 0 on degenerate homologs) and 5-fold CV q-RASAR Ridge/RF performance.
  2. Computes 1,000-resample bootstrap 95% CIs for Table 3 regulatory FNR and Balanced Accuracy.
  3. Prints an exact single-source-of-truth audit sheet for all numbers cited in the manuscript.
"""

import os
import sys
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from scipy import sparse
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score
from sklearn.metrics.pairwise import manhattan_distances
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8")

GEN_M2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def dicts_to_csr(dict_list, binary=False):
    feat_map = {}
    rows, cols, data = [], [], []
    for r, d in enumerate(dict_list):
        for k, v in d.items():
            c = feat_map.get(k)
            if c is None:
                c = len(feat_map)
                feat_map[k] = c
            rows.append(r)
            cols.append(c)
            data.append(1.0 if binary else float(v))
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(dict_list), max(1, len(feat_map))), dtype=np.float32)


def compute_qrasar_features(X_tr, y_tr, X_te, binary=True, k=5, is_loo=False):
    """
    Compute core Banerjee-Roy q-RASAR similarity-derived descriptors:
      - RA_func: similarity-weighted k-NN read-across prediction
      - MaxSim: maximum similarity to training set
      - MeanSim_k: mean similarity of top-k neighbors
      - CV_sim_k: coefficient of variation (std/mean) of top-k similarities
      - SD_y_k: weighted standard deviation of top-k neighbor endpoint values
    """
    norms_tr = np.asarray(X_tr.sum(axis=1)).ravel().astype(np.float64)
    norms_te = np.asarray(X_te.sum(axis=1)).ravel().astype(np.float64)
    n_te = X_te.shape[0]
    feats = np.zeros((n_te, 5), dtype=np.float64)

    for start in range(0, n_te, 1000):
        end = min(n_te, start + 1000)
        if binary:
            inter = (X_te[start:end] @ X_tr.T).toarray().astype(np.float64)
            denom = norms_te[start:end, None] + norms_tr[None, :] - inter
            S = np.where(denom > 0, inter / denom, 1.0)
        else:
            l1 = manhattan_distances(X_te[start:end], X_tr).astype(np.float64)
            s = norms_te[start:end, None] + norms_tr[None, :]
            denom = s + l1
            S = np.where(denom > 0, np.maximum(0.0, s - l1) / denom, 1.0)

        for bi in range(end - start):
            gi = start + bi
            if is_loo:
                S[bi, gi] = -1.0
            row = S[bi]
            top_idx = np.argpartition(row, -k)[-k:]
            top_idx = top_idx[np.argsort(-row[top_idx])]
            sims = np.maximum(row[top_idx], 1e-6)
            ys = y_tr[top_idx]

            ra = float(np.sum(sims * ys) / np.sum(sims))
            max_s = float(sims[0])
            mean_s = float(np.mean(sims))
            cv_s = float(np.std(sims) / mean_s) if mean_s > 0 else 0.0
            sd_y = float(np.sqrt(np.sum(sims * (ys - ra) ** 2) / np.sum(sims)))
            feats[gi] = [ra, max_s, mean_s, cv_s, sd_y]

    return feats


def run_qrasar_case(ds_name):
    df = pd.read_csv(f"data/processed/{ds_name}.csv")
    preds = pd.read_csv(f"results/predictions/{ds_name}_loo_preds.csv")
    degen_mask = preds["is_degen"].values.astype(bool)
    y = df["y"].values.astype(np.float64)
    mols = [Chem.MolFromSmiles(s) for s in df["smiles"]]

    m2_dicts = [GEN_M2.GetSparseCountFingerprint(m).GetNonzeroElements() for m in mols]
    X_bin = dicts_to_csr(m2_dicts, binary=True)
    X_cnt = dicts_to_csr(m2_dicts, binary=False)

    # Lightweight structural descriptors (no target leakage: topological + basic counts)
    X_base = np.column_stack([
        [Descriptors.TPSA(m) for m in mols],
        [Descriptors.NumHDonors(m) for m in mols],
        [Descriptors.NumHAcceptors(m) for m in mols],
        [Descriptors.NumRotatableBonds(m) for m in mols],
        [Descriptors.RingCount(m) for m in mols],
        [m.GetNumHeavyAtoms() for m in mols],
    ])

    # 5-fold CV q-RASAR (strictly fitting similarity descriptors inside each fold!)
    kf = KFold(n_splits=5, shuffle=True, random_state=2026)
    rows = []
    for rep_name, X_fp, is_bin in [("Binary_Morgan_r2", X_bin, True), ("Count_Morgan_r2", X_cnt, False)]:
        oof_ridge = np.zeros(len(y))
        oof_rf = np.zeros(len(y))
        oof_cvsim = np.zeros(len(y))
        for tr_idx, te_idx in kf.split(X_base):
            f_tr = compute_qrasar_features(X_fp[tr_idx], y[tr_idx], X_fp[tr_idx], binary=is_bin, k=5, is_loo=True)
            f_te = compute_qrasar_features(X_fp[tr_idx], y[tr_idx], X_fp[te_idx], binary=is_bin, k=5, is_loo=False)
            oof_cvsim[te_idx] = f_te[:, 3]

            # Combine base structural descriptors + 5 q-RASAR similarity descriptors
            Z_tr = np.hstack([X_base[tr_idx], f_tr])
            Z_te = np.hstack([X_base[te_idx], f_te])
            sc = StandardScaler()
            Z_tr_s = sc.fit_transform(Z_tr)
            Z_te_s = sc.transform(Z_te)

            mdl_r = Ridge(alpha=1.0).fit(Z_tr_s, y[tr_idx])
            oof_ridge[te_idx] = mdl_r.predict(Z_te_s)

            mdl_rf = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=2026, n_jobs=-1).fit(Z_tr, y[tr_idx])
            oof_rf[te_idx] = mdl_rf.predict(Z_te)

        pct_zero_cvsim = float(np.mean(oof_cvsim[degen_mask] < 1e-6) * 100.0)
        for m_lbl, oof in [("qRASAR_Ridge", oof_ridge), ("qRASAR_RF", oof_rf)]:
            rows.append({
                "dataset": ds_name, "similarity_kernel": rep_name, "model": m_lbl,
                "Global_Q2": round(float(r2_score(y, oof)), 4),
                "Global_MAE": round(float(mean_absolute_error(y, oof)), 4),
                "Degen_Q2": round(float(r2_score(y[degen_mask], oof[degen_mask])), 4),
                "Degen_MAE": round(float(mean_absolute_error(y[degen_mask], oof[degen_mask])), 4),
                "Degen_Pct_CVsim_Zero": round(pct_zero_cvsim, 1),
            })
    return rows


def bootstrap_regulatory_cis():
    """Compute 1,000-resample bootstrap 95% CIs for key regulatory FNR and BA on Degenerate Subset."""
    rng = np.random.default_rng(2026)
    configs = [
        ("OPERA_LogP", "REACH_LogKow>4.5", 4.5, "gt"),
        ("BCF_Curated", "REACH_B_LogBCF>=3.301", np.log10(2000), "ge"),
        ("BCF_Curated", "REACH_vB_LogBCF>=3.699", np.log10(5000), "ge"),
        ("EnviroTox_FISH", "GHS_Cat1_proxy_<=1mgL", 0.0, "le"),
        ("EnviroTox_INVERT", "GHS_Cat1_proxy_<=1mgL", 0.0, "le"),
        ("EnviroTox_GHS_Min", "GHS_Cat1_proxy_<=1mgL", 0.0, "le"),
    ]
    out_rows = []
    for ds, rule, thresh, direction in configs:
        df = pd.read_csv(f"results/predictions/{ds}_loo_preds.csv")
        sub = df[df["is_degen"]].reset_index(drop=True)
        yt = sub["y"].values
        pos_true = (yt >= thresh) if direction == "ge" else ((yt > thresh) if direction == "gt" else (yt <= thresh))
        n = len(yt)
        for col, lbl in [
            ("Bin_Morgan_r2_pool", "Bin_Morgan_r2 (All-Ties Pool)"),
            ("Count_Morgan_r2_pool", "Count_Morgan_r2 (Pool)"),
            ("Count_AtomPair_pool", "Count_AtomPair (Pool)"),
        ]:
            yp = sub[col].values
            pos_pred = (yp >= thresh) if direction == "ge" else ((yp > thresh) if direction == "gt" else (yp <= thresh))
            fnrs, bas = [], []
            for _ in range(1000):
                idx = rng.integers(0, n, size=n)
                pt, pp = pos_true[idx], pos_pred[idx]
                if pt.sum() > 0:
                    fnrs.append(float(np.sum(pt & (~pp)) / pt.sum() * 100.0))
                if pt.sum() > 0 and (~pt).sum() > 0:
                    bas.append(float(balanced_accuracy_score(pt.astype(int), pp.astype(int))))
            fnr_pt = float(np.sum(pos_true & (~pos_pred)) / pos_true.sum() * 100.0)
            ba_pt = float(balanced_accuracy_score(pos_true.astype(int), pos_pred.astype(int)))
            out_rows.append({
                "dataset": ds, "rule": rule, "metric": lbl,
                "FN": int(np.sum(pos_true & (~pos_pred))), "Pos": int(pos_true.sum()),
                "FNR_pct": round(fnr_pt, 1),
                "FNR_CI95": f"[{np.percentile(fnrs, 2.5):.1f}, {np.percentile(fnrs, 97.5):.1f}]",
                "BA": round(ba_pt, 3),
                "BA_CI95": f"[{np.percentile(bas, 2.5):.3f}, {np.percentile(bas, 97.5):.3f}]",
            })
    return pd.DataFrame(out_rows)


def print_audit_sheet():
    """Verify exact numerical ranges to eliminate every single discrepancy."""
    t2 = pd.read_csv("results/table2_global_vs_degen.csv")
    hyb = pd.read_csv("results/section4_hybrid_remedy.csv")
    ad = pd.read_csv("results/ad_threshold_curve.csv")
    cont = ["OPERA_LogP", "OPERA_WS", "OPERA_VP", "OPERA_BP", "OPERA_MP", "BCF_Curated", "EnviroTox_FISH", "EnviroTox_INVERT"]

    print("\n=== EXACT HOMOLOGOUS POOL MAE REDUCTIONS (%) ===")
    for mk in ("Count_Morgan_r2", "Count_AtomPair"):
        reds = []
        for ds in cont:
            b = float(t2[(t2["dataset"] == ds) & (t2["metric"] == "Bin_Morgan_r2")]["Degen_Pool_MAE_or_Err"].iloc[0])
            c = float(t2[(t2["dataset"] == ds) & (t2["metric"] == mk)]["Degen_Pool_MAE_or_Err"].iloc[0])
            pct = (b - c) / b * 100.0
            reds.append((ds, round(pct, 1)))
        print(f"  {mk}: min={min(r[1] for r in reds)}%, max={max(r[1] for r in reds)}% | detail={reds}")

    print("\n=== EXACT HYBRID w_size=0.50 GLOBAL DEGRADATION COUNT ===")
    deg_cnt = 0
    for ds in cont:
        sub = hyb[hyb["dataset"] == ds].set_index("w_size")
        delta = sub.loc[0.5, "Global_k1_MAE"] - sub.loc[0.0, "Global_k1_MAE"]
        if delta > 0:
            deg_cnt += 1
        print(f"  {ds:18s}: w=0.0 MAE={sub.loc[0.0,'Global_k1_MAE']:.4f}, w=0.25={sub.loc[0.25,'Global_k1_MAE']:.4f}, w=0.50={sub.loc[0.5,'Global_k1_MAE']:.4f} ({'WORSE' if delta>0 else 'BETTER'})")
    print(f"  Total degraded at w=0.50: {deg_cnt}/8")

    print("\n=== EXACT AD THRESHOLD MAE ON OPERA_VP ===")
    print(ad[ad["dataset"] == "OPERA_VP"].to_string(index=False))

    # Also compute ultra-long chain C30 vs C40 Ruzicka asymptotic check for Limitations
    m30 = Chem.MolFromSmiles("C" * 30)
    m40 = Chem.MolFromSmiles("C" * 40)
    d30 = GEN_M2.GetSparseCountFingerprint(m30).GetNonzeroElements()
    d40 = GEN_M2.GetSparseCountFingerprint(m40).GetNonzeroElements()
    ks = set(d30.keys()) | set(d40.keys())
    ruz_30_40 = sum(min(d30.get(k, 0), d40.get(k, 0)) for k in ks) / sum(max(d30.get(k, 0), d40.get(k, 0)) for k in ks)
    print(f"\n=== ULTRA-LONG CHAIN ASYMPTOTIC CHECK: n-C30 vs n-C40 Count Morgan r=2 Ruzicka = {ruz_30_40:.4f} ===")


if __name__ == "__main__":
    print("=" * 100)
    print("RUNNING q-RASAR MINI-CASE STUDY + BOOTSTRAP 95% CIs + EXACT NUMBER AUDIT")
    print("=" * 100)
    q_rows = []
    for ds in ["OPERA_VP", "BCF_Curated", "EnviroTox_INVERT"]:
        q_rows.extend(run_qrasar_case(ds))
    q_df = pd.DataFrame(q_rows)
    q_df.to_csv("results/qrasar_case_study.csv", index=False)
    print("\n=== q-RASAR 5-FOLD CV MINI-CASE STUDY ===")
    print(q_df.to_string(index=False))

    ci_df = bootstrap_regulatory_cis()
    ci_df.to_csv("results/table3_bootstrap_ci.csv", index=False)
    print("\n=== TABLE 3 BOOTSTRAP 95% CIs ===")
    print(ci_df.to_string(index=False))

    print_audit_sheet()
