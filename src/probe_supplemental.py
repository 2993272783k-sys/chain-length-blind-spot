"""
5-Minute Supplemental Go/No-Go Probe:
  1. EnviroTox Acute Aquatic Toxicity (Fish, Invertebrate, Algae, and GHS-Min across trophic levels)
  2. Curated BCF_1672 (FF-DMPNN_BCFpredictor / Arnot-Gobas+VEGA compiled logBCF)
Includes:
  - Explicit LargestFragmentChooser single-component salt-stripping
  - Exact unfolded vs folded-2048 Morgan (r=2) degeneracy stats
  - Property spread |Delta y| on exact-degenerate homologous pairs (Delta_n >= 2)
  - BOTH tie-handling modes: Strict 1-NN (10 row shuffles) AND All-Ties Pooling vs Count Morgan 1-NN.
"""

import os
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8")

MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
LFC = rdMolStandardize.LargestFragmentChooser()

SMARTS_PFAS = Chem.MolFromSmarts("[CX4](F)(F)[CX4](F)(F)")
SMARTS_ETHOX = Chem.MolFromSmarts("OCCOCCO")
SMARTS_QUAT = Chem.MolFromSmarts("[N+;X4]")
SMARTS_SULF = Chem.MolFromSmarts("[SX4](=O)(=O)[O,O-]")
SMARTS_HALO_ALIPH = Chem.MolFromSmarts("[CX4][Cl,Br,I]")
SMARTS_CH2_CHAIN = Chem.MolFromSmarts("[CH2][CH2][CH2][CH2]")


def standardize_smiles(smi):
    if not isinstance(smi, str) or not smi.strip():
        return None, None
    mol = Chem.MolFromSmiles(smi.strip())
    if mol is None:
        return None, None
    mol = LFC.choose(mol)
    if mol is None or mol.GetNumHeavyAtoms() < 2:
        return None, None
    # Require organic (contains carbon)
    if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
        return None, None
    can_smi = Chem.MolToSmiles(mol, canonical=True)
    return can_smi, mol


def classify_mol(mol):
    if mol.HasSubstructMatch(SMARTS_PFAS):
        return "PFAS"
    if mol.HasSubstructMatch(SMARTS_ETHOX) or mol.HasSubstructMatch(SMARTS_QUAT) or mol.HasSubstructMatch(SMARTS_SULF):
        return "Surfactant_Ethox_Sulf"
    if mol.HasSubstructMatch(SMARTS_HALO_ALIPH):
        return "Halogenated_Aliph"
    if mol.HasSubstructMatch(SMARTS_CH2_CHAIN):
        return "Alkyl_Aliphatic"
    return "Other"


def parse_formula(formula):
    counts = defaultdict(int)
    for elem, num in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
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


def count_tanimoto(d1, d2):
    keys = set(d1.keys()) | set(d2.keys())
    num = sum(min(d1.get(k, 0), d2.get(k, 0)) for k in keys)
    den = sum(max(d1.get(k, 0), d2.get(k, 0)) for k in keys)
    return num / den if den > 0 else 1.0


def build_feature_df(smiles_y_name_list):
    rows = []
    for can_smi, mol, y, name in smiles_y_name_list:
        sfp = MORGAN_GEN.GetSparseCountFingerprint(mol)
        nz = sfp.GetNonzeroElements()
        rows.append({
            "smiles": can_smi,
            "name": name,
            "y": float(y),
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "n_heavy": mol.GetNumHeavyAtoms(),
            "chem_class": classify_mol(mol),
            "unfolded_bits": frozenset(nz.keys()),
            "folded_bits": MORGAN_GEN.GetFingerprint(mol).ToBitString(),
            "count_dict": nz,
        })
    return pd.DataFrame(rows)


def audit_dataset(label, df):
    n_total = len(df)
    unfolded_groups = defaultdict(list)
    folded_groups = defaultdict(list)
    for idx, row in df.iterrows():
        unfolded_groups[row["unfolded_bits"]].append(idx)
        folded_groups[row["folded_bits"]].append(idx)

    degen_series_ge2 = 0
    degen_series_ge3 = 0
    degen_mols_dn1 = set()
    degen_mols_dn2 = set()
    pairs_dn2 = []
    class_pair_counts = Counter()
    unit_pair_counts = Counter()

    for bits, idxs in unfolded_groups.items():
        if len(idxs) < 2:
            continue
        hom_mols_in_group = set()
        for i, j in combinations(idxs, 2):
            unit, dk = homologous_delta_units(df.at[i, "formula"], df.at[j, "formula"])
            if unit is not None and dk >= 1:
                hom_mols_in_group.add(i)
                hom_mols_in_group.add(j)
                degen_mols_dn1.add(i)
                degen_mols_dn1.add(j)
                if dk >= 2:
                    degen_mols_dn2.add(i)
                    degen_mols_dn2.add(j)
                    dy = abs(df.at[i, "y"] - df.at[j, "y"])
                    t_cnt = count_tanimoto(df.at[i, "count_dict"], df.at[j, "count_dict"])
                    cls = df.at[i, "chem_class"] if df.at[i, "chem_class"] != "Other" else df.at[j, "chem_class"]
                    class_pair_counts[cls] += 1
                    unit_pair_counts[unit] += 1
                    pairs_dn2.append({
                        "name_i": df.at[i, "name"], "name_j": df.at[j, "name"],
                        "formula_i": df.at[i, "formula"], "formula_j": df.at[j, "formula"],
                        "unit": unit, "dk": dk, "chem_class": cls,
                        "y_i": df.at[i, "y"], "y_j": df.at[j, "y"], "dy": dy,
                        "t_count": t_cnt,
                    })
        if len(hom_mols_in_group) >= 2:
            degen_series_ge2 += 1
        if len(hom_mols_in_group) >= 3:
            degen_series_ge3 += 1

    extra_collision_pairs = 0
    for fbits, idxs in folded_groups.items():
        if len(idxs) < 2:
            continue
        for i, j in combinations(idxs, 2):
            if df.at[i, "unfolded_bits"] != df.at[j, "unfolded_bits"]:
                extra_collision_pairs += 1

    dys = np.array([p["dy"] for p in pairs_dn2]) if pairs_dn2 else np.array([])
    spread_str = f"med={np.median(dys):.3f}, p90={np.percentile(dys, 90):.3f}, max={np.max(dys):.3f}" if len(dys) else "N/A"

    # Tie-breaking sensitivity (BOTH Strict 1-NN AND All-Ties Pooling vs Count 1-NN)
    tie_queries = []
    for bits, idxs in unfolded_groups.items():
        if len(idxs) >= 3:
            unique_formulas = {df.at[i, "formula"] for i in idxs}
            if len(unique_formulas) >= 3:
                for q in idxs:
                    nbrs = [j for j in idxs if j != q and df.at[j, "formula"] != df.at[q, "formula"]]
                    if len(nbrs) >= 2:
                        tie_queries.append((q, nbrs))

    tie_summary = "N/A (0 tie queries)"
    if tie_queries:
        rng = np.random.default_rng(42)
        n_shuffles = 10
        preds_matrix = np.zeros((len(tie_queries), n_shuffles))
        y_true = np.array([df.at[q, "y"] for q, _ in tie_queries])
        pool_preds = np.zeros(len(tie_queries))
        count_preds = np.zeros(len(tie_queries))

        for qi, (q, nbrs) in enumerate(tie_queries):
            pool_preds[qi] = float(np.mean([df.at[j, "y"] for j in nbrs]))
            scores = [count_tanimoto(df.at[q, "count_dict"], df.at[j, "count_dict"]) for j in nbrs]
            best_j = nbrs[int(np.argmax(scores))]
            count_preds[qi] = df.at[best_j, "y"]

        all_idx = np.arange(n_total)
        maes_shuf = []
        for s in range(n_shuffles):
            perm = rng.permutation(all_idx)
            rank = {idx: r for r, idx in enumerate(perm)}
            for qi, (q, nbrs) in enumerate(tie_queries):
                winner = min(nbrs, key=lambda j: rank[j])
                preds_matrix[qi, s] = df.at[winner, "y"]
            maes_shuf.append(float(np.mean(np.abs(preds_matrix[:, s] - y_true))))

        jitters = np.max(preds_matrix, axis=1) - np.min(preds_matrix, axis=1)
        mae_pool = float(np.mean(np.abs(pool_preds - y_true)))
        mae_count = float(np.mean(np.abs(count_preds - y_true)))
        tie_summary = (
            f"n_q={len(tie_queries)} | "
            f"Strict1NN_MAE=[{min(maes_shuf):.3f}..{max(maes_shuf):.3f}] (Δ={max(maes_shuf)-min(maes_shuf):.3f}) | "
            f"Jitter(med/p90/max)={np.median(jitters):.3f}/{np.percentile(jitters,90):.3f}/{np.max(jitters):.3f} | "
            f"AllTiesPool_MAE={mae_pool:.3f} | Count1NN_MAE={mae_count:.3f}"
        )

    print(
        f"\n[{label}] N={n_total} | DegenSeries(>=2/>=3)={degen_series_ge2}/{degen_series_ge3} | "
        f"DegenMols(Δn>=1/Δn>=2)={len(degen_mols_dn1)}/{len(degen_mols_dn2)} | "
        f"Pairs(Δn>=2)={len(pairs_dn2)} | ExtraFold2048={extra_collision_pairs}"
    )
    print(f"  Classes (Δn>=2 pairs): {dict(class_pair_counts)} | Units: {dict(unit_pair_counts)}")
    print(f"  Property Spread |Δy| (T_bin=1.000, Δn>=2): {spread_str}")
    print(f"  Tie-Handling Audit: {tie_summary}")
    for p in sorted(pairs_dn2, key=lambda x: x["dy"], reverse=True)[:3]:
        print(
            f"    - {p['name_i']} ({p['formula_i']}, y={p['y_i']:.2f}) vs "
            f"{p['name_j']} ({p['formula_j']}, y={p['y_j']:.2f}) | "
            f"Δ={p['dk']}x{p['unit']} | |Δy|={p['dy']:.2f} | T_count={p['t_count']:.3f}"
        )


def probe_envirotox():
    print("Loading EnviroTox Excel workbook...")
    sub_df = pd.read_excel("data/envirotox/repo/data-raw/envirotox.xlsx", sheet_name="substance")
    test_df = pd.read_excel("data/envirotox/repo/data-raw/envirotox.xlsx", sheet_name="test")

    # Standardize substance SMILES
    cas_to_mol = {}
    for _, row in sub_df.iterrows():
        cas = row["CAS"]
        smi = row.get("Desalted Canonical SMILES")
        if pd.isna(smi) or not str(smi).strip():
            smi = row.get("Canonical SMILES")
        can_smi, mol = standardize_smiles(str(smi) if not pd.isna(smi) else "")
        if can_smi is not None:
            cas_to_mol[cas] = (can_smi, mol, str(row.get("Chemical name") or cas))

    # Filter Acute tests, valid mg/L, not 5x above water solubility
    acute = test_df[
        (test_df["Test type"].astype(str).str.upper() == "A")
        & (test_df["Unit"].astype(str).str.strip().str.lower() == "mg/l")
        & (pd.to_numeric(test_df["Effect value"], errors="coerce") > 0)
    ].copy()
    if "Effect is 5X above water solubility" in acute.columns:
        acute = acute[acute["Effect is 5X above water solubility"] != 1]

    acute["log10_mgL"] = np.log10(pd.to_numeric(acute["Effect value"], errors="coerce"))
    acute = acute[acute["CAS"].isin(cas_to_mol.keys())].copy()
    acute["can_smi"] = acute["CAS"].map(lambda c: cas_to_mol[c][0])

    # Build per-trophic-level geometric mean (mean of log10)
    smi_to_mol_name = {v[0]: (v[1], v[2]) for v in cas_to_mol.values()}

    trophic_map = {}
    for tl in ["FISH", "INVERT", "ALGAE"]:
        sub = acute[acute["Trophic Level"].astype(str).str.upper().str.strip() == tl]
        agg = sub.groupby("can_smi")["log10_mgL"].mean()
        trophic_map[tl] = agg
        items = [(smi, smi_to_mol_name[smi][0], val, smi_to_mol_name[smi][1]) for smi, val in agg.items()]
        df = build_feature_df(items)
        audit_dataset(f"EnviroTox_Acute_{tl} (log10 mg/L)", df)

    # GHS Regulatory Acute Aquatic Toxicity: minimum EC50/LC50 across available trophic levels
    ghs_df = pd.DataFrame(trophic_map).min(axis=1).dropna()
    items = [(smi, smi_to_mol_name[smi][0], val, smi_to_mol_name[smi][1]) for smi, val in ghs_df.items()]
    df = build_feature_df(items)
    audit_dataset("EnviroTox_Acute_GHS_Min (log10 mg/L)", df)


def probe_bcf():
    print("\nLoading Curated BCF_model_dataset.csv (N=1672)...")
    raw = pd.read_csv("data/bcf/repo/data/BCF_model_dataset.csv")
    smi_vals = defaultdict(list)
    smi_meta = {}
    for _, row in raw.iterrows():
        can_smi, mol = standardize_smiles(str(row["SMILES"]))
        val = pd.to_numeric(row["logBCF"], errors="coerce")
        if can_smi is not None and not pd.isna(val):
            smi_vals[can_smi].append(float(val))
            if can_smi not in smi_meta:
                smi_meta[can_smi] = (mol, str(row.get("CAS") or row.get("Chem ID") or can_smi))
    items = [(smi, smi_meta[smi][0], float(np.mean(vals)), smi_meta[smi][1]) for smi, vals in smi_vals.items()]
    df = build_feature_df(items)
    audit_dataset("Curated_BCF_1672 (logBCF)", df)


if __name__ == "__main__":
    print("=" * 110)
    print("5-MINUTE SUPPLEMENTAL GO/NO-GO PROBE: ENVIROTOX ACUTE TOXICITY & CURATED BCF_1672")
    print("=" * 110)
    probe_envirotox()
    probe_bcf()
