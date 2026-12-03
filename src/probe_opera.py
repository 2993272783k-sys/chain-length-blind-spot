"""
10-Minute Go/No-Go Feasibility Probe on Official US EPA OPERA Datasets.
Measures:
  1. Homologous series & exact binary Morgan (r=2) degeneracy coverage by endpoint and chemical class
  2. Real property spread |Delta y| across exact-degenerate homologous pairs (T_unfolded = 1.000, Delta_n >= 2)
  3. Order-dependent tie-breaking sensitivity (10 random row shuffles of 1-NN Read-Across on tie-affected queries)
     compared against Count Morgan (r=2) Ruzicka/MinMax Tanimoto.
"""

import glob
import os
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8")

ENDPOINT_TARGETS = {
    "OPERA_LogP": ("LogP", "reg"),
    "OPERA_WS": ("LogMolar", "reg"),
    "OPERA_VP": ("LogVP", "reg"),
    "OPERA_BP": ("BP", "reg"),
    "OPERA_MP": ("MP", "reg"),
    "OPERA_RBioDeg": ("Ready_Biodeg", "cls"),
    "OPERA_KOC": ("LogKOC", "reg"),
    "OPERA_BCF": ("LogBCF", "reg"),
    "OPERA_HL": ("LogHL", "reg"),
    "OPERA_KM": ("LogKmHL", "reg"),
    "OPERA_KOA": ("LogKOA", "reg"),
    "OPERA_AOH": ("LogOH", "reg"),
}

MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

SMARTS_PFAS = Chem.MolFromSmarts("[CX4](F)(F)[CX4](F)(F)")
SMARTS_ETHOX = Chem.MolFromSmarts("OCCOCCO")
SMARTS_QUAT = Chem.MolFromSmarts("[N+;X4]")
SMARTS_SULF = Chem.MolFromSmarts("[SX4](=O)(=O)[O,O-]")
SMARTS_HALO_ALIPH = Chem.MolFromSmarts("[CX4][Cl,Br,I]")
SMARTS_CH2_CHAIN = Chem.MolFromSmarts("[CH2][CH2][CH2][CH2]")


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
    """
    Check if two molecular formulas differ strictly by an integer multiple k >= 1
    of CH2, CF2, C2H4O (ethoxylate), or CHCl.
    Returns (unit_type, delta_k) or (None, 0).
    """
    c1 = parse_formula(f1_str)
    c2 = parse_formula(f2_str)
    elems = set(c1.keys()) | set(c2.keys())
    diff = {e: c2[e] - c1[e] for e in elems if c2[e] - c1[e] != 0}
    if not diff:
        return None, 0
    # Ensure same sign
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
    """Ruzicka / MinMax Tanimoto on sparse count dicts."""
    keys = set(d1.keys()) | set(d2.keys())
    num = sum(min(d1.get(k, 0), d2.get(k, 0)) for k in keys)
    den = sum(max(d1.get(k, 0), d2.get(k, 0)) for k in keys)
    return num / den if den > 0 else 1.0


def load_endpoint(folder, target_col):
    records = []
    seen_smiles = set()
    for prefix in ("TR_", "TST_"):
        sdfs = sorted(glob.glob(os.path.join(folder, f"{prefix}*.sdf")))
        for sdf in sdfs:
            suppl = Chem.SDMolSupplier(sdf, sanitize=True)
            for mol in suppl:
                if mol is None:
                    continue
                props = mol.GetPropsAsDict()
                smi = props.get("Canonical_QSARr") or props.get("SMILES")
                if not smi or smi in seen_smiles:
                    continue
                val = props.get(target_col)
                if val is None or val == "":
                    continue
                try:
                    y = float(val)
                except ValueError:
                    continue
                if np.isnan(y):
                    continue
                # Re-parse canonical QSAR-ready SMILES so salt-stripped structure is used
                cmol = Chem.MolFromSmiles(str(smi))
                if cmol is None:
                    cmol = mol
                can_smi = Chem.MolToSmiles(cmol, canonical=True)
                if can_smi in seen_smiles:
                    continue
                seen_smiles.add(can_smi)

                sfp = MORGAN_GEN.GetSparseCountFingerprint(cmol)
                nz = sfp.GetNonzeroElements()
                unfolded_bits = frozenset(nz.keys())
                folded_bits = MORGAN_GEN.GetFingerprint(cmol).ToBitString()
                formula = rdMolDescriptors.CalcMolFormula(cmol)
                name = str(props.get("preferred_name") or props.get("NAME") or props.get("CAS") or can_smi)
                records.append({
                    "smiles": can_smi,
                    "name": name,
                    "split": "TR" if prefix == "TR_" else "TST",
                    "y": y,
                    "formula": formula,
                    "n_heavy": cmol.GetNumHeavyAtoms(),
                    "chem_class": classify_mol(cmol),
                    "unfolded_bits": unfolded_bits,
                    "folded_bits": folded_bits,
                    "count_dict": nz,
                })
    return pd.DataFrame(records)


def analyze_endpoint(ep_name, target_col, task_type):
    folder = os.path.join("data", "opera", "extracted", ep_name)
    df = load_endpoint(folder, target_col)
    n_total = len(df)

    # Group by exact unfolded binary Morgan r=2 bits
    unfolded_groups = defaultdict(list)
    folded_groups = defaultdict(list)
    for idx, row in df.iterrows():
        unfolded_groups[row["unfolded_bits"]].append(idx)
        folded_groups[row["folded_bits"]].append(idx)

    # Homologous exact-degenerate series & pairs (unfolded T = 1.000)
    degen_series_ge3 = 0
    degen_series_ge2 = 0
    degen_mols_dn1 = set()
    degen_mols_dn2 = set()
    pairs_dn2 = []
    class_pair_counts = Counter()
    unit_pair_counts = Counter()

    for bits, idxs in unfolded_groups.items():
        if len(idxs) < 2:
            continue
        # Check pairwise homologous relation inside this exact-degenerate group
        hom_pairs_in_group = []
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
                        "i": i, "j": j,
                        "name_i": df.at[i, "name"], "name_j": df.at[j, "name"],
                        "formula_i": df.at[i, "formula"], "formula_j": df.at[j, "formula"],
                        "unit": unit, "dk": dk, "chem_class": cls,
                        "y_i": df.at[i, "y"], "y_j": df.at[j, "y"], "dy": dy,
                        "t_count": t_cnt,
                    })
                hom_pairs_in_group.append((i, j))
        if len(hom_mols_in_group) >= 2:
            degen_series_ge2 += 1
        if len(hom_mols_in_group) >= 3:
            degen_series_ge3 += 1

    # Additional bit-collision pairs in 2048-bit folded fingerprint (folded T=1.000 but unfolded T<1.000)
    extra_collision_pairs = 0
    for fbits, idxs in folded_groups.items():
        if len(idxs) < 2:
            continue
        for i, j in combinations(idxs, 2):
            if df.at[i, "unfolded_bits"] != df.at[j, "unfolded_bits"]:
                extra_collision_pairs += 1

    # Output 2: Property spread on exact-degenerate pairs (Delta_n >= 2)
    dys = np.array([p["dy"] for p in pairs_dn2]) if pairs_dn2 else np.array([])
    if len(dys) > 0:
        if task_type == "reg":
            spread_str = f"med={np.median(dys):.3f}, p90={np.percentile(dys, 90):.3f}, max={np.max(dys):.3f}"
        else:
            disagree = np.mean(dys > 0) * 100.0
            spread_str = f"label_disagree={disagree:.1f}% ({int(np.sum(dys > 0))}/{len(dys)})"
    else:
        spread_str = "N/A"

    # Output 3: Order-dependent tie-breaking sensitivity (10 random shuffles of 1-NN LOO)
    # Queries that have >= 2 distinct homologous exact-degenerate neighbors in the dataset
    tie_queries = []
    for bits, idxs in unfolded_groups.items():
        if len(idxs) >= 3:
            # Verify they are homologous (not stereoisomers with identical formula)
            unique_formulas = {df.at[i, "formula"] for i in idxs}
            if len(unique_formulas) >= 3:
                for q in idxs:
                    # neighbors with different formula
                    nbrs = [j for j in idxs if j != q and df.at[j, "formula"] != df.at[q, "formula"]]
                    if len(nbrs) >= 2:
                        tie_queries.append((q, nbrs))

    tie_summary = "N/A (0 tie queries)"
    if len(tie_queries) > 0:
        rng = np.random.default_rng(42)
        n_shuffles = 10
        preds_matrix = np.zeros((len(tie_queries), n_shuffles))
        y_true = np.array([df.at[q, "y"] for q, _ in tie_queries])
        count_preds = np.zeros(len(tie_queries))

        for qi, (q, nbrs) in enumerate(tie_queries):
            # Count Morgan 1-NN (choose highest count Tanimoto among same-group neighbors)
            scores = [count_tanimoto(df.at[q, "count_dict"], df.at[j, "count_dict"]) for j in nbrs]
            best_j = nbrs[int(np.argmax(scores))]
            count_preds[qi] = df.at[best_j, "y"]

        # 10 random global orderings of dataset indices
        all_idx = np.arange(n_total)
        maes_shuf = []
        for s in range(n_shuffles):
            perm = rng.permutation(all_idx)
            rank = {idx: r for r, idx in enumerate(perm)}
            for qi, (q, nbrs) in enumerate(tie_queries):
                # Under binary T=1.000, all nbrs tie at sim=1.000; first in row order wins!
                winner = min(nbrs, key=lambda j: rank[j])
                preds_matrix[qi, s] = df.at[winner, "y"]
            maes_shuf.append(float(np.mean(np.abs(preds_matrix[:, s] - y_true))))

        jitters = np.max(preds_matrix, axis=1) - np.min(preds_matrix, axis=1)
        mae_count = float(np.mean(np.abs(count_preds - y_true)))
        tie_summary = (
            f"n_q={len(tie_queries)} | "
            f"Bin1NN_MAE=[{min(maes_shuf):.3f}..{max(maes_shuf):.3f}] (Δ={max(maes_shuf)-min(maes_shuf):.3f}) | "
            f"Jitter(med/p90/max)={np.median(jitters):.3f}/{np.percentile(jitters,90):.3f}/{np.max(jitters):.3f} | "
            f"Count1NN_MAE={mae_count:.3f}"
        )

    return {
        "endpoint": ep_name,
        "N": n_total,
        "series_ge2": degen_series_ge2,
        "series_ge3": degen_series_ge3,
        "mols_dn1": len(degen_mols_dn1),
        "mols_dn2": len(degen_mols_dn2),
        "pairs_dn2": len(pairs_dn2),
        "extra_fold2048_pairs": extra_collision_pairs,
        "classes": dict(class_pair_counts),
        "units": dict(unit_pair_counts),
        "spread": spread_str,
        "tie_summary": tie_summary,
        "top_pairs": sorted(pairs_dn2, key=lambda x: x["dy"], reverse=True)[:3],
    }


def main():
    results = []
    print("=" * 110)
    print("10-MINUTE GO/NO-GO FEASIBILITY PROBE: OFFICIAL US EPA OPERA DATASETS (Morgan r=2 Unfolded vs Folded-2048)")
    print("=" * 110)

    for ep_name, (target_col, task_type) in ENDPOINT_TARGETS.items():
        res = analyze_endpoint(ep_name, target_col, task_type)
        results.append(res)
        print(
            f"\n[{ep_name}] N={res['N']} | DegenSeries(>=2/>=3)={res['series_ge2']}/{res['series_ge3']} | "
            f"DegenMols(Δn>=1/Δn>=2)={res['mols_dn1']}/{res['mols_dn2']} | "
            f"Pairs(Δn>=2)={res['pairs_dn2']} | ExtraFold2048={res['extra_fold2048_pairs']}"
        )
        print(f"  Classes (Δn>=2 pairs): {res['classes']} | Units: {res['units']}")
        print(f"  Property Spread |Δy| (T_bin=1.000, Δn>=2): {res['spread']}")
        print(f"  Tie-Breaking Sensitivity (10 shuffles):   {res['tie_summary']}")
        if res["top_pairs"]:
            print("  Top degenerate pairs (T_unfolded=1.000):")
            for p in res["top_pairs"]:
                print(
                    f"    - {p['name_i']} ({p['formula_i']}, y={p['y_i']:.2f}) vs "
                    f"{p['name_j']} ({p['formula_j']}, y={p['y_j']:.2f}) | "
                    f"Δ={p['dk']}x{p['unit']} | |Δy|={p['dy']:.2f} | T_count={p['t_count']:.3f}"
                )

    summary_df = pd.DataFrame([
        {k: v for k, v in r.items() if k != "top_pairs"} for r in results
    ])
    os.makedirs("results", exist_ok=True)
    summary_df.to_csv("results/opera_probe_summary.csv", index=False)
    print("\nSaved summary to results/opera_probe_summary.csv")


if __name__ == "__main__":
    main()
