"""
Full Main Experimental Pipeline for:
  "The Chain-Length Blind Spot: Auditing Binary Fingerprint Degeneracy and Read-Across Failure
   Across Homologous Environmental Contaminants" (Molecular Diversity Special Issue)

Implements all 5 experimental modules across 10 curated datasets (9 main + GHS_Min):
  Module A: Table 1 - Degeneracy coverage (unfolded vs folded-2048, linear vs macrocycle, classes, |Delta y|)
  Module B: Table 2 - 10 Pure-Structure Metrics x All Endpoints (Global AND Degenerate Subset,
                      Strict top-k (k=1,3,5), All-Ties Pooling, 10-shuffle Tie-Breaking Jitter)
  Module C: Table 3 - Regulatory Hazard Misclassification Audit (exact FN/Positives for REACH B/vB,
                      REACH logKow>4.5 screening, GHS threshold-screening proxy <=1 mg/L, RBioDeg flips)
  Module D: Long-Chain Neighbor Selection Fidelity, BCF Inverted-U Chain Segments, and AD Threshold Audit
  Module E: Section 4 Practical Hybrid Remedy (Count Morgan + Size/Chain-Length Hybrid)

Uses exact vectorized sparse matrix ops & L1-based Ruzicka/MinMax Tanimoto identity:
  T_Ruzicka(u, v) = (||u||_1 + ||v||_1 - ||u - v||_1) / (||u||_1 + ||v||_1 + ||u - v||_1)
so full Global LOO across N=14,000 molecules runs in seconds on CPU with exact unfolded fingerprints.
"""

import os
import re
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from scipy import sparse
from sklearn.metrics import balanced_accuracy_score, f1_score, r2_score
from sklearn.metrics.pairwise import manhattan_distances

RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8")

DATASETS = [
    ("OPERA_LogP", "reg"),
    ("OPERA_WS", "reg"),
    ("OPERA_VP", "reg"),
    ("OPERA_BP", "reg"),
    ("OPERA_MP", "reg"),
    ("OPERA_RBioDeg", "cls"),
    ("BCF_Curated", "reg"),
    ("EnviroTox_FISH", "reg"),
    ("EnviroTox_INVERT", "reg"),
    ("EnviroTox_GHS_Min", "reg_ghs"),
]

GEN_M2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
GEN_M3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
GEN_AP = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
GEN_TT = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)
GEN_RDK = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)


def parse_formula(formula):
    counts = defaultdict(int)
    for elem, num in re.findall(r"([A-Z][a-z]?)(\d*)", str(formula)):
        counts[elem] += int(num) if num else 1
    return counts


def homologous_delta_units(f1_str, f2_str):
    c1 = parse_formula(f1_str)
    c2 = parse_formula(f2_str)
    elems = set(c1.keys()) | set(c2.keys())
    diff = {e: c2[e] - c1[e] for e in elems if c2[e] - c1[e] != 0}
    if not diff:
        return None, 0
    vals = list(diff.values())
    if all(v < 0 for v in vals):
        diff = {k: -v for k, v in diff.items()}
    elif not all(v > 0 for v in vals):
        return None, 0

    if set(diff.keys()) == {"C", "H"} and diff["H"] == 2 * diff["C"]:
        return "CH2", diff["C"]
    if set(diff.keys()) == {"C", "F"} and diff["F"] == 2 * diff["C"]:
        return "CF2", diff["C"]
    if set(diff.keys()) == {"C", "H", "O"} and diff["C"] == 2 * diff["O"] and diff["H"] == 4 * diff["O"]:
        return "C2H4O", diff["O"]
    if set(diff.keys()) == {"C", "H", "Cl"} and diff["C"] == diff["H"] == diff["Cl"]:
        return "CHCl", diff["C"]
    return None, 0


def is_macrocycle_homolog(mol):
    """Returns True if molecule contains a ring of size >= 6 with >= 4 aliphatic CH2 ring atoms."""
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if len(ring) >= 6:
            ch2_cnt = sum(
                1 for idx in ring
                if mol.GetAtomWithIdx(idx).GetAtomicNum() == 6
                and not mol.GetAtomWithIdx(idx).GetIsAromatic()
                and mol.GetAtomWithIdx(idx).GetTotalNumHs() == 2
            )
            if ch2_cnt >= 4:
                return True
    return False


def dicts_to_csr(dict_list, binary=False):
    """Convert list of sparse feature dicts {hash: count} into exact collision-free CSR matrix."""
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


def bitvects_to_csr(bv_list):
    n = len(bv_list)
    nbits = bv_list[0].GetNumBits()
    rows, cols = [], []
    for r, bv in enumerate(bv_list):
        on = list(bv.GetOnBits())
        rows.extend([r] * len(on))
        cols.extend(on)
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, nbits), dtype=np.float32)


def extract_all_representations(mols):
    """Extract all sparse feature matrices for the 10 pure-structure metrics."""
    m2_dicts, m3_dicts, ap_dicts, tt_dicts = [], [], [], []
    maccs_bvs, rdk_bvs, m2_fold_strs = [], [], []

    for mol in mols:
        m2_dicts.append(GEN_M2.GetSparseCountFingerprint(mol).GetNonzeroElements())
        m3_dicts.append(GEN_M3.GetSparseCountFingerprint(mol).GetNonzeroElements())
        ap_dicts.append(GEN_AP.GetSparseCountFingerprint(mol).GetNonzeroElements())
        tt_dicts.append(GEN_TT.GetSparseCountFingerprint(mol).GetNonzeroElements())
        maccs_bvs.append(MACCSkeys.GenMACCSKeys(mol))
        rdk_bvs.append(GEN_RDK.GetFingerprint(mol))
        m2_fold_strs.append(GEN_M2.GetFingerprint(mol).ToBitString())

    reps = {
        # Binary representations (information-collapsing)
        "Bin_Morgan_r2": ("bin_tan", dicts_to_csr(m2_dicts, binary=True)),
        "Bin_Morgan_r3": ("bin_tan", dicts_to_csr(m3_dicts, binary=True)),
        "Bin_MACCS": ("bin_tan", bitvects_to_csr(maccs_bvs)),
        "Bin_RDKit": ("bin_tan", bitvects_to_csr(rdk_bvs)),
        "Bin_Morgan_r2_Tversky": ("bin_tversky", dicts_to_csr(m2_dicts, binary=True)),
        # Count / size-sensitive representations
        "Count_Morgan_r2": ("cnt_ruzicka", dicts_to_csr(m2_dicts, binary=False)),
        "Count_Morgan_r3": ("cnt_ruzicka", dicts_to_csr(m3_dicts, binary=False)),
        "Count_AtomPair": ("cnt_ruzicka", dicts_to_csr(ap_dicts, binary=False)),
        "Count_Torsion": ("cnt_ruzicka", dicts_to_csr(tt_dicts, binary=False)),
        "Count_Morgan_r2_Tversky": ("cnt_tversky", dicts_to_csr(m2_dicts, binary=False)),
    }
    return reps, m2_dicts, m2_fold_strs


def compute_sim_batch(mode, X_q, X_all, norms_q, norms_all, alpha=0.9, beta=0.1):
    """Compute exact similarity matrix (len(q) x len(all)) in float64."""
    if mode == "bin_tan":
        inter = (X_q @ X_all.T).toarray().astype(np.float64)
        denom = norms_q[:, None] + norms_all[None, :] - inter
        return np.where(denom > 0, inter / denom, 1.0)
    elif mode == "bin_tversky":
        inter = (X_q @ X_all.T).toarray().astype(np.float64)
        diff_q = np.maximum(0.0, norms_q[:, None] - inter)
        diff_a = np.maximum(0.0, norms_all[None, :] - inter)
        denom = inter + alpha * diff_q + beta * diff_a
        return np.where(denom > 0, inter / denom, 1.0)
    elif mode == "cnt_ruzicka":
        l1 = manhattan_distances(X_q, X_all).astype(np.float64)
        s = norms_q[:, None] + norms_all[None, :]
        denom = s + l1
        return np.where(denom > 0, np.maximum(0.0, s - l1) / denom, 1.0)
    elif mode == "cnt_tversky":
        l1 = manhattan_distances(X_q, X_all).astype(np.float64)
        s = norms_q[:, None] + norms_all[None, :]
        inter = np.maximum(0.0, 0.5 * (s - l1))
        diff_q = np.maximum(0.0, norms_q[:, None] - inter)
        diff_a = np.maximum(0.0, norms_all[None, :] - inter)
        denom = inter + alpha * diff_q + beta * diff_a
        return np.where(denom > 0, inter / denom, 1.0)
    else:
        raise ValueError(mode)


def eval_loo_metric(mode, X, y, degen_mask, task_type="reg", batch_size=1000, n_shuffles=10):
    """
    Exact Leave-One-Out Read-Across evaluation for one metric across all N molecules.
    Computes:
      - Strict top-k (k=1, 3, 5) similarity-weighted predictions (default index order)
      - All-Ties Pooling at top-1 (equal-weight mean of all neighbors achieving max similarity within 1e-9)
      - Threshold Pooling (T >= 0.85 similarity-weighted mean)
      - 10-shuffle tie-breaking sensitivity on degen_mask for Strict k=1, 3, 5
      - Max neighbor similarity per molecule (for AD analysis)
    """
    n = len(y)
    norms = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)

    pred_k1 = np.zeros(n)
    pred_k3 = np.zeros(n)
    pred_k5 = np.zeros(n)
    pred_pool = np.zeros(n)
    pred_t85 = np.full(n, np.nan)
    max_sim = np.zeros(n)
    n_top_ties = np.zeros(n, dtype=int)

    # Pre-generate 10 global random tie-breaking rank arrays (fixed seed for reproducibility)
    rng = np.random.default_rng(2026)
    shuffle_ranks = [rng.permutation(n) for _ in range(n_shuffles)]
    degen_indices = np.where(degen_mask)[0]
    degen_pos = {idx: p for p, idx in enumerate(degen_indices)}
    shuf_k1 = np.zeros((len(degen_indices), n_shuffles))
    shuf_k3 = np.zeros((len(degen_indices), n_shuffles))
    shuf_k5 = np.zeros((len(degen_indices), n_shuffles))

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        S = compute_sim_batch(mode, X[start:end], X, norms[start:end], norms)
        # Mask self-similarity for strict LOO
        for bi in range(end - start):
            S[bi, start + bi] = -1.0

        for bi in range(end - start):
            gi = start + bi
            row = S[bi]
            m_val = float(np.max(row))
            max_sim[gi] = m_val

            # Top-5 indices in deterministic default order (stable sort descending)
            # Use argpartition to grab top 50 candidates fast, then stable sort
            cand_k = min(n - 1, 50)
            cand = np.argpartition(row, -cand_k)[-cand_k:]
            # Exact stable sort: (-sim, index)
            order = sorted(cand, key=lambda j: (-round(float(row[j]), 10), int(j)))

            # Strict top-1, 3, 5 (similarity-weighted)
            pred_k1[gi] = y[order[0]]
            for k, arr in ((3, pred_k3), (5, pred_k5)):
                top_idx = order[:k]
                w = np.maximum(row[top_idx], 1e-6)
                arr[gi] = float(np.sum(w * y[top_idx]) / np.sum(w))

            # All-Ties Pooling at max similarity (within 1e-9)
            ties = np.where(row >= m_val - 1e-9)[0]
            n_top_ties[gi] = len(ties)
            pred_pool[gi] = float(np.mean(y[ties]))

            # Threshold Pooling T >= 0.85
            t85_idx = np.where(row >= 0.85 - 1e-9)[0]
            if len(t85_idx) > 0:
                w85 = np.maximum(row[t85_idx], 1e-6)
                pred_t85[gi] = float(np.sum(w85 * y[t85_idx]) / np.sum(w85))

            # 10-shuffle tie-breaking sensitivity on degenerate subset
            if degen_mask[gi]:
                dp = degen_pos[gi]
                # Grab all neighbors with sim >= 5th highest sim - 1e-9
                k5_thresh = float(row[order[min(4, len(order) - 1)]]) - 1e-9
                tie_cands = np.where(row >= k5_thresh)[0]
                for s_i in range(n_shuffles):
                    rk = shuffle_ranks[s_i]
                    s_order = sorted(tie_cands, key=lambda j: (-round(float(row[j]), 10), int(rk[j])))
                    shuf_k1[dp, s_i] = y[s_order[0]]
                    for k, s_arr in ((3, shuf_k3), (5, shuf_k5)):
                        top_idx = s_order[:k]
                        w = np.maximum(row[top_idx], 1e-6)
                        s_arr[dp, s_i] = float(np.sum(w * y[top_idx]) / np.sum(w))

    return {
        "pred_k1": pred_k1,
        "pred_k3": pred_k3,
        "pred_k5": pred_k5,
        "pred_pool": pred_pool,
        "pred_t85": pred_t85,
        "max_sim": max_sim,
        "n_top_ties": n_top_ties,
        "shuf_k1": shuf_k1,
        "shuf_k3": shuf_k3,
        "shuf_k5": shuf_k5,
    }


def reg_metrics(y_true, y_pred):
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    q2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 and np.std(y_true) > 0 else np.nan
    return q2, rmse, mae


def cls_metrics(y_true, y_score, thresh=0.5):
    y_bin = (y_score >= thresh).astype(int)
    yt = y_true.astype(int)
    ba = float(balanced_accuracy_score(yt, y_bin)) if len(np.unique(yt)) == 2 else np.nan
    f1 = float(f1_score(yt, y_bin, zero_division=0))
    err_rate = float(np.mean(y_bin != yt))
    return ba, f1, err_rate


def reg_threshold_audit(y_true, y_pred, thresh, direction="ge"):
    """
    direction='ge': positive hazard if y >= thresh (REACH B/vB logBCF >= 3.301 / 3.699)
    direction='gt': positive hazard if y > thresh (REACH Annex XIII logKow > 4.5;
                    ECHA guidance uses a strict boundary, so the two exact 4.5 values
                    are not counted as positives)
    direction='le': positive hazard if y <= thresh (GHS threshold-screening proxy
                    <= 0.0 i.e. <= 1 mg/L; not a formal Acute Category 1 classification)
    """
    if direction == "ge":
        pos_true = y_true >= thresh
        pos_pred = y_pred >= thresh
    elif direction == "gt":
        pos_true = y_true > thresh
        pos_pred = y_pred > thresh
    else:
        pos_true = y_true <= thresh
        pos_pred = y_pred <= thresh
    n_pos = int(np.sum(pos_true))
    n_neg = int(np.sum(~pos_true))
    fn = int(np.sum(pos_true & (~pos_pred)))
    fp = int(np.sum((~pos_true) & pos_pred))
    fnr = (fn / n_pos * 100.0) if n_pos > 0 else np.nan
    fpr = (fp / n_neg * 100.0) if n_neg > 0 else np.nan
    ba = float(balanced_accuracy_score(pos_true.astype(int), pos_pred.astype(int))) if (n_pos > 0 and n_neg > 0) else np.nan
    return {"FN": fn, "Pos": n_pos, "FNR_pct": round(fnr, 2) if not np.isnan(fnr) else np.nan,
            "FP": fp, "Neg": n_neg, "FPR_pct": round(fpr, 2) if not np.isnan(fpr) else np.nan,
            "BA": round(ba, 4) if not np.isnan(ba) else np.nan}


def main():
    t0 = time.time()
    os.makedirs("results", exist_ok=True)
    os.makedirs("results/predictions", exist_ok=True)

    table1_rows = []
    table2_rows = []
    table3_rows = []
    extrap_rows = []
    ad_rows = []
    bcf_seg_rows = []
    hybrid_rows = []

    print("=" * 115)
    print("RUNNING FULL MAIN EXPERIMENTAL PIPELINE (10 CURATED DATASETS x 10 PURE-STRUCTURE METRICS + REGULATORY & HYBRID)")
    print("=" * 115)

    for ds_name, task_type in DATASETS:
        ds_t0 = time.time()
        df = pd.read_csv(os.path.join("data", "processed", f"{ds_name}.csv"))
        mols = [Chem.MolFromSmiles(s) for s in df["smiles"]]
        y = df["y"].values.astype(np.float64)
        n = len(df)

        reps, m2_dicts, m2_fold_strs = extract_all_representations(mols)
        unfolded_keys = [frozenset(d.keys()) for d in m2_dicts]
        macro_flags = [is_macrocycle_homolog(m) for m in mols]

        # ---- MODULE A: Table 1 Exact Degeneracy Coverage ----
        u_groups = defaultdict(list)
        f_groups = defaultdict(list)
        for i in range(n):
            u_groups[unfolded_keys[i]].append(i)
            f_groups[m2_fold_strs[i]].append(i)

        degen_series_ge2 = 0
        degen_series_ge3 = 0
        degen_mols_dn1 = set()
        degen_mols_dn2 = set()
        hom_groups_ge3 = []  # For long-chain extrapolation audit
        pairs_dn2 = []
        class_counts = Counter()
        unit_counts = Counter()
        linear_pairs = 0
        macro_pairs = 0

        for bits, idxs in u_groups.items():
            if len(idxs) < 2:
                continue
            hom_mols_g = set()
            for i, j in combinations(idxs, 2):
                unit, dk = homologous_delta_units(df.at[i, "formula"], df.at[j, "formula"])
                if unit is not None and dk >= 1:
                    hom_mols_g.add(i)
                    hom_mols_g.add(j)
                    degen_mols_dn1.add(i)
                    degen_mols_dn1.add(j)
                    if dk >= 2:
                        degen_mols_dn2.add(i)
                        degen_mols_dn2.add(j)
                        dy = abs(y[i] - y[j])
                        cls = df.at[i, "chem_class"] if df.at[i, "chem_class"] != "Other" else df.at[j, "chem_class"]
                        class_counts[cls] += 1
                        unit_counts[unit] += 1
                        if macro_flags[i] and macro_flags[j]:
                            macro_pairs += 1
                        else:
                            linear_pairs += 1
                        pairs_dn2.append({
                            "i": i, "j": j, "dk": dk, "unit": unit, "dy": dy, "chem_class": cls,
                            "name_i": df.at[i, "name"], "name_j": df.at[j, "name"],
                            "formula_i": df.at[i, "formula"], "formula_j": df.at[j, "formula"],
                            "y_i": y[i], "y_j": y[j],
                        })
            if len(hom_mols_g) >= 2:
                degen_series_ge2 += 1
            if len(hom_mols_g) >= 3:
                degen_series_ge3 += 1
                # Keep one representative per distinct heavy-atom count for clean extrapolation audit
                by_heavy = defaultdict(list)
                for idx in hom_mols_g:
                    by_heavy[int(df.at[idx, "n_heavy"])].append(idx)
                if len(by_heavy) >= 3:
                    hom_groups_ge3.append(sorted(hom_mols_g, key=lambda idx: int(df.at[idx, "n_heavy"])))

        extra_fold2048 = 0
        for fb, idxs in f_groups.items():
            if len(idxs) >= 2:
                for i, j in combinations(idxs, 2):
                    if unfolded_keys[i] != unfolded_keys[j]:
                        extra_fold2048 += 1

        dys = np.array([p["dy"] for p in pairs_dn2]) if pairs_dn2 else np.array([np.nan])
        table1_rows.append({
            "dataset": ds_name,
            "task": task_type,
            "N": n,
            "degen_series_ge2": degen_series_ge2,
            "degen_series_ge3": degen_series_ge3,
            "degen_mols_dn1": len(degen_mols_dn1),
            "degen_mols_dn2": len(degen_mols_dn2),
            "pairs_dn2": len(pairs_dn2),
            "linear_pairs": linear_pairs,
            "macrocycle_pairs": macro_pairs,
            "extra_fold2048_collisions": extra_fold2048,
            "classes": dict(class_counts),
            "units": dict(unit_counts),
            "dy_median": round(float(np.nanmedian(dys)), 3) if pairs_dn2 else np.nan,
            "dy_p90": round(float(np.nanpercentile(dys, 90)), 3) if pairs_dn2 else np.nan,
            "dy_max": round(float(np.nanmax(dys)), 3) if pairs_dn2 else np.nan,
            "label_disagree_pct": round(float(np.mean(dys > 0) * 100.0), 2) if (task_type == "cls" and pairs_dn2) else np.nan,
        })

        # Save degenerate pairs CSV for plotting Fig. 1 & Fig. 2
        if pairs_dn2:
            pd.DataFrame(pairs_dn2).to_csv(f"results/predictions/{ds_name}_degen_pairs.csv", index=False)

        degen_mask = np.zeros(n, dtype=bool)
        for idx in degen_mols_dn1:
            degen_mask[idx] = True

        # ---- MODULE B: Table 2 - 10 Pure-Structure Metrics (Global & Degenerate Subset) ----
        metric_outputs = {}
        for m_name, (mode, X) in reps.items():
            rep_family = "Binary" if mode.startswith("bin_") else "Count"
            out = eval_loo_metric(mode, X, y, degen_mask, task_type=task_type)
            metric_outputs[m_name] = out

            if task_type == "cls":
                g_ba1, g_f11, g_err1 = cls_metrics(y, out["pred_k1"])
                g_ba3, g_f13, g_err3 = cls_metrics(y, out["pred_k3"])
                g_bap, g_f1p, g_errp = cls_metrics(y, out["pred_pool"])
                d_ba1, d_f11, d_err1 = cls_metrics(y[degen_mask], out["pred_k1"][degen_mask])
                d_bap, d_f1p, d_errp = cls_metrics(y[degen_mask], out["pred_pool"][degen_mask])
                # 10-shuffle error rate range on degen subset
                s_errs = [float(np.mean((out["shuf_k1"][:, s] >= 0.5).astype(int) != y[degen_mask].astype(int))) for s in range(10)]
                jitters = np.max(out["shuf_k1"], axis=1) - np.min(out["shuf_k1"], axis=1)
                table2_rows.append({
                    "dataset": ds_name, "metric": m_name, "family": rep_family,
                    "Global_k1_Q2_or_BA": round(g_ba1, 4), "Global_k1_RMSE_or_F1": round(g_f11, 4), "Global_k1_MAE_or_Err": round(g_err1, 4),
                    "Global_k3_MAE_or_Err": round(g_err3, 4), "Global_Pool_MAE_or_Err": round(g_errp, 4),
                    "Degen_N": int(np.sum(degen_mask)),
                    "Degen_k1_Q2_or_BA": round(d_ba1, 4), "Degen_k1_RMSE_or_F1": round(d_f11, 4), "Degen_k1_MAE_or_Err": round(d_err1, 4),
                    "Degen_k3_MAE_or_Err": round(float(np.mean((out["pred_k3"][degen_mask] >= 0.5).astype(int) != y[degen_mask].astype(int))), 4),
                    "Degen_k5_MAE_or_Err": round(float(np.mean((out["pred_k5"][degen_mask] >= 0.5).astype(int) != y[degen_mask].astype(int))), 4),
                    "Degen_Pool_MAE_or_Err": round(d_errp, 4),
                    "Degen_Shuf_k1_MAE_min": round(min(s_errs), 4), "Degen_Shuf_k1_MAE_max": round(max(s_errs), 4),
                    "Degen_Jitter_k1_med": round(float(np.median(jitters)), 4),
                    "Degen_Jitter_k1_p90": round(float(np.percentile(jitters, 90)), 4),
                    "Degen_Jitter_k1_max": round(float(np.max(jitters)), 4),
                    "Degen_Pct_ExactTies": round(float(np.mean(out["n_top_ties"][degen_mask] >= 2) * 100.0), 1),
                })
            else:
                g_q1, g_r1, g_m1 = reg_metrics(y, out["pred_k1"])
                g_q3, g_r3, g_m3 = reg_metrics(y, out["pred_k3"])
                g_qp, g_rp, g_mp = reg_metrics(y, out["pred_pool"])
                d_q1, d_r1, d_m1 = reg_metrics(y[degen_mask], out["pred_k1"][degen_mask])
                _, _, d_m3 = reg_metrics(y[degen_mask], out["pred_k3"][degen_mask])
                _, _, d_m5 = reg_metrics(y[degen_mask], out["pred_k5"][degen_mask])
                d_qp, d_rp, d_mp = reg_metrics(y[degen_mask], out["pred_pool"][degen_mask])

                yt_d = y[degen_mask]
                s_maes_k1 = [float(np.mean(np.abs(out["shuf_k1"][:, s] - yt_d))) for s in range(10)]
                s_maes_k3 = [float(np.mean(np.abs(out["shuf_k3"][:, s] - yt_d))) for s in range(10)]
                jitters_k1 = np.max(out["shuf_k1"], axis=1) - np.min(out["shuf_k1"], axis=1)
                jitters_k3 = np.max(out["shuf_k3"], axis=1) - np.min(out["shuf_k3"], axis=1)

                table2_rows.append({
                    "dataset": ds_name, "metric": m_name, "family": rep_family,
                    "Global_k1_Q2_or_BA": round(g_q1, 4), "Global_k1_RMSE_or_F1": round(g_r1, 4), "Global_k1_MAE_or_Err": round(g_m1, 4),
                    "Global_k3_MAE_or_Err": round(g_m3, 4), "Global_Pool_MAE_or_Err": round(g_mp, 4),
                    "Degen_N": int(np.sum(degen_mask)),
                    "Degen_k1_Q2_or_BA": round(d_q1, 4), "Degen_k1_RMSE_or_F1": round(d_r1, 4), "Degen_k1_MAE_or_Err": round(d_m1, 4),
                    "Degen_k3_MAE_or_Err": round(d_m3, 4), "Degen_k5_MAE_or_Err": round(d_m5, 4),
                    "Degen_Pool_MAE_or_Err": round(d_mp, 4),
                    "Degen_Shuf_k1_MAE_min": round(min(s_maes_k1), 4), "Degen_Shuf_k1_MAE_max": round(max(s_maes_k1), 4),
                    "Degen_Shuf_k3_MAE_min": round(min(s_maes_k3), 4), "Degen_Shuf_k3_MAE_max": round(max(s_maes_k3), 4),
                    "Degen_Jitter_k1_med": round(float(np.median(jitters_k1)), 4),
                    "Degen_Jitter_k1_p90": round(float(np.percentile(jitters_k1, 90)), 4),
                    "Degen_Jitter_k1_max": round(float(np.max(jitters_k1)), 4),
                    "Degen_Jitter_k3_med": round(float(np.median(jitters_k3)), 4),
                    "Degen_Pct_ExactTies": round(float(np.mean(out["n_top_ties"][degen_mask] >= 2) * 100.0), 1),
                })

            # AD Threshold Audit for key metrics on continuous endpoints
            if task_type == "reg" and m_name in ("Bin_Morgan_r2", "Count_Morgan_r2", "Count_AtomPair"):
                for th in (0.70, 0.80, 0.85, 0.90, 0.95, 1.00):
                    sel = degen_mask & (out["max_sim"] >= th - 1e-9)
                    cov = float(np.sum(sel) / max(1, np.sum(degen_mask)) * 100.0)
                    mae_th = float(np.mean(np.abs(out["pred_pool"][sel] - y[sel]))) if np.sum(sel) > 0 else np.nan
                    ad_rows.append({
                        "dataset": ds_name, "metric": m_name, "AD_thresh": th,
                        "n_covered": int(np.sum(sel)), "cov_pct": round(cov, 1),
                        "MAE_pool": round(mae_th, 4) if not np.isnan(mae_th) else np.nan,
                    })

        # Save per-molecule predictions for plotting (Bin_Morgan_r2, Count_Morgan_r2, Count_AtomPair)
        pred_df = df[["smiles", "name", "cas", "y", "formula", "n_heavy", "chem_class"]].copy()
        pred_df["is_degen"] = degen_mask
        for km in ("Bin_Morgan_r2", "Count_Morgan_r2", "Count_AtomPair"):
            pred_df[f"{km}_k1"] = metric_outputs[km]["pred_k1"]
            pred_df[f"{km}_pool"] = metric_outputs[km]["pred_pool"]
            pred_df[f"{km}_k3"] = metric_outputs[km]["pred_k3"]
            pred_df[f"{km}_maxsim"] = metric_outputs[km]["max_sim"]
        pred_df.to_csv(f"results/predictions/{ds_name}_loo_preds.csv", index=False)

        # ---- MODULE C: Table 3 - Regulatory Hazard Misclassification Audit ----
        reg_rules = []
        if ds_name == "OPERA_LogP":
            reg_rules.append(("REACH_AnnexXIII_LogKow>4.5", 4.5, "gt"))
        elif ds_name == "BCF_Curated":
            reg_rules.append(("REACH_B_LogBCF>=3.301", np.log10(2000), "ge"))
            reg_rules.append(("REACH_vB_LogBCF>=3.699", np.log10(5000), "ge"))
        elif ds_name in ("EnviroTox_FISH", "EnviroTox_INVERT", "EnviroTox_GHS_Min"):
            reg_rules.append(("GHS_Cat1_proxy_<=1mgL", 0.0, "le"))
        elif ds_name == "OPERA_RBioDeg":
            reg_rules.append(("REACH_P_NotReadyBiodeg(0)", 0.5, "le"))

        for rule_name, thresh, direction in reg_rules:
            for m_name in ("Bin_Morgan_r2", "Bin_Morgan_r2_Tversky", "Count_Morgan_r2", "Count_AtomPair"):
                out = metric_outputs[m_name]
                for scope_name, mask in (("Global", np.ones(n, dtype=bool)), ("Degenerate", degen_mask)):
                    for mode_label, pred_vec in (
                        ("Strict_1NN", out["pred_k1"]),
                        ("AllTies_Pool", out["pred_pool"]),
                        ("Strict_3NN", out["pred_k3"]),
                    ):
                        stats = reg_threshold_audit(y[mask], pred_vec[mask], thresh, direction=direction)
                        row_entry = {
                            "dataset": ds_name, "rule": rule_name, "scope": scope_name,
                            "metric": m_name, "tie_mode": mode_label, **stats
                        }
                        # For Degenerate Strict_1NN, also attach min..max FN across 10 shuffles
                        if scope_name == "Degenerate" and mode_label == "Strict_1NN":
                            shuf_fns = [reg_threshold_audit(y[mask], out["shuf_k1"][:, s], thresh, direction=direction)["FN"] for s in range(10)]
                            row_entry["Shuf10_FN_min"] = min(shuf_fns)
                            row_entry["Shuf10_FN_max"] = max(shuf_fns)
                        table3_rows.append(row_entry)

        # ---- MODULE D1: Long-Chain Neighbor Selection Fidelity (Hold out longest member of each series >=3) ----
        if task_type == "reg" and len(hom_groups_ge3) >= 3:
            # Query = longest member(s) in each homologous series >= 3; Train = all shorter members in same series + rest of dataset
            longest_idxs = []
            for grp in hom_groups_ge3:
                max_h = max(int(df.at[idx, "n_heavy"]) for idx in grp)
                longest_idxs.extend([idx for idx in grp if int(df.at[idx, "n_heavy"]) == max_h])
            longest_idxs = sorted(set(longest_idxs))
            train_mask = np.ones(n, dtype=bool)
            train_mask[longest_idxs] = False
            train_idxs = np.where(train_mask)[0]

            for m_name in ("Bin_Morgan_r2", "Count_Morgan_r2", "Count_AtomPair", "Count_Torsion"):
                mode, X = reps[m_name]
                norms = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
                S = compute_sim_batch(mode, X[longest_idxs], X[train_idxs], norms[longest_idxs], norms[train_idxs])
                dn_nn_pool, errs_pool, errs_s1 = [], [], []
                for qi, q_idx in enumerate(longest_idxs):
                    row = S[qi]
                    m_val = float(np.max(row))
                    ties = np.where(row >= m_val - 1e-9)[0]
                    # Average heavy atom gap & average y across tied top-1 neighbors
                    tie_orig = train_idxs[ties]
                    dn_nn_pool.append(float(np.mean(np.abs(df.loc[tie_orig, "n_heavy"].values - df.at[q_idx, "n_heavy"]))))
                    errs_pool.append(abs(float(np.mean(y[tie_orig])) - y[q_idx]))
                    errs_s1.append(abs(float(y[tie_orig[0]]) - y[q_idx]))
                extrap_rows.append({
                    "dataset": ds_name, "metric": m_name, "n_longest_queries": len(longest_idxs),
                    "mean_Delta_HeavyAtoms_NN": round(float(np.mean(dn_nn_pool)), 2),
                    "median_Delta_HeavyAtoms_NN": round(float(np.median(dn_nn_pool)), 2),
                    "MAE_AllTiesPool": round(float(np.mean(errs_pool)), 4),
                    "MAE_Strict1NN": round(float(np.mean(errs_s1)), 4),
                })

        # ---- MODULE D2: BCF Inverted-U Chain-Length Segments ----
        if ds_name == "BCF_Curated":
            # Segment degenerate homologs by carbon count (C6-C8, C9-C12, C13+)
            c_counts = np.array([parse_formula(f).get("C", 0) for f in df["formula"]])
            for seg_name, lo, hi in (("C6-C8", 6, 8), ("C9-C12", 9, 12), ("C13+", 13, 100)):
                smask = degen_mask & (c_counts >= lo) & (c_counts <= hi)
                if np.sum(smask) > 0:
                    for km in ("Bin_Morgan_r2", "Count_Morgan_r2", "Count_AtomPair"):
                        out = metric_outputs[km]
                        bcf_seg_rows.append({
                            "segment": seg_name, "n_mols": int(np.sum(smask)),
                            "mean_true_logBCF": round(float(np.mean(y[smask])), 3),
                            "metric": km,
                            "MAE_AllTiesPool": round(float(np.mean(np.abs(out["pred_pool"][smask] - y[smask]))), 4),
                            "MAE_Strict1NN": round(float(np.mean(np.abs(out["pred_k1"][smask] - y[smask]))), 4),
                        })

        # ---- MODULE E: Section 4 Practical Hybrid Remedy (Count Morgan + Pure-Topological Heavy-Atom Size Kernel) ----
        if task_type == "reg":
            mode, X_cnt = reps["Count_Morgan_r2"]
            norms_cnt = np.asarray(X_cnt.sum(axis=1)).ravel().astype(np.float64)
            nh = df["n_heavy"].values.astype(np.float64)
            # Test w = 0.0 (pure Count_Morgan_r2), 0.25, 0.50 with size kernel exp(-|Delta n_heavy|/5.0)
            for w_size in (0.0, 0.25, 0.50):
                pred_h1 = np.zeros(n)
                pred_h3 = np.zeros(n)
                for start in range(0, n, 1000):
                    end = min(n, start + 1000)
                    S_c = compute_sim_batch(mode, X_cnt[start:end], X_cnt, norms_cnt[start:end], norms_cnt)
                    if w_size > 0:
                        S_sz = np.exp(-np.abs(nh[start:end, None] - nh[None, :]) / 5.0)
                        S_h = (1.0 - w_size) * S_c + w_size * S_sz
                    else:
                        S_h = S_c
                    for bi in range(end - start):
                        S_h[bi, start + bi] = -1.0
                        row = S_h[bi]
                        top3 = np.argpartition(row, -3)[-3:]
                        top3 = top3[np.argsort(-row[top3])]
                        pred_h1[start + bi] = y[top3[0]]
                        wt = np.maximum(row[top3], 1e-6)
                        pred_h3[start + bi] = float(np.sum(wt * y[top3]) / np.sum(wt))
                gq1, gr1, gm1 = reg_metrics(y, pred_h1)
                dq1, dr1, dm1 = reg_metrics(y[degen_mask], pred_h1[degen_mask])
                _, _, gm3 = reg_metrics(y, pred_h3)
                _, _, dm3 = reg_metrics(y[degen_mask], pred_h3[degen_mask])
                hybrid_rows.append({
                    "dataset": ds_name, "w_size": w_size,
                    "Global_k1_Q2": round(gq1, 4), "Global_k1_MAE": round(gm1, 4), "Global_k3_MAE": round(gm3, 4),
                    "Degen_k1_Q2": round(dq1, 4), "Degen_k1_MAE": round(dm1, 4), "Degen_k3_MAE": round(dm3, 4),
                })

        print(f"[DONE] {ds_name:20s} N={n:6d} | DegenMols={int(np.sum(degen_mask)):4d} | Pairs(Δn>=2)={len(pairs_dn2):4d} | {time.time()-ds_t0:.1f}s")

    # Save all CSV tables
    pd.DataFrame(table1_rows).to_csv("results/table1_coverage.csv", index=False)
    pd.DataFrame(table2_rows).to_csv("results/table2_global_vs_degen.csv", index=False)
    pd.DataFrame(table3_rows).to_csv("results/table3_regulatory_audit.csv", index=False)
    pd.DataFrame(extrap_rows).to_csv("results/extrapolation_and_ad.csv", index=False)
    pd.DataFrame(ad_rows).to_csv("results/ad_threshold_curve.csv", index=False)
    pd.DataFrame(bcf_seg_rows).to_csv("results/bcf_chain_segments.csv", index=False)
    pd.DataFrame(hybrid_rows).to_csv("results/section4_hybrid_remedy.csv", index=False)

    print(f"\nALL EXPERIMENTS COMPLETED IN {time.time()-t0:.1f}s! All CSV tables saved in results/.")


if __name__ == "__main__":
    main()
