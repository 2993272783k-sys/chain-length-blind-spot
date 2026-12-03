"""
Standardized QSAR-Ready Data Curation Pipeline for All Benchmark Endpoints.
Enforces:
  1. Strict pre-desalting heavy-metal / organometallic exclusion (prevents heavy-metal salts
     such as Cadmium stearate from being stripped into organic fatty-acid anions).
  2. Single-component standardization via RDKit LargestFragmentChooser + canonical SMILES.
  3. Organic filter (>= 2 heavy atoms, contains carbon).
  4. Duplicate aggregation by canonical desalted SMILES (mean for continuous; majority/drop-conflict for binary).
  5. EnviroTox curation: Acute tests ('A'), Unit == 'mg/L', Effect value > 0, exclude 5x > water solubility,
     exclude Heavy Metals == 1, species-level geometric mean then median across species (robust to single-record outliers).

Outputs clean CSV files into data/processed/ and a curation log in results/curation_audit.csv.
"""

import glob
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8")

LFC = rdMolStandardize.LargestFragmentChooser()

# Permitted atomic numbers BEFORE salt-stripping:
# Organic elements (H, C, N, O, F, P, S, Cl, Br, I, B, Si) + benign alkali/alkaline-earth counterions (Li, Na, K, Mg, Ca)
ALLOWED_ATOMIC_NUMS_RAW = {1, 5, 6, 7, 8, 9, 11, 12, 14, 15, 16, 17, 19, 20, 35, 53}
# Permitted atomic numbers AFTER LargestFragmentChooser (pure organic fragment)
ALLOWED_ATOMIC_NUMS_ORG = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}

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


def standardize_organic_mol(raw_smi, fallback_mol=None):
    """
    Returns (can_smi, mol, reject_reason).
    Rejects heavy-metal/organometallic salts BEFORE desalting.
    """
    mol = None
    if isinstance(raw_smi, str) and raw_smi.strip():
        mol = Chem.MolFromSmiles(raw_smi.strip())
    if mol is None and fallback_mol is not None:
        mol = fallback_mol
    if mol is None:
        return None, None, "invalid_smiles"

    # Pre-desalting check: reject if ANY atom is a heavy metal / non-benign metal
    raw_z = {a.GetAtomicNum() for a in mol.GetAtoms()}
    if not raw_z.issubset(ALLOWED_ATOMIC_NUMS_RAW):
        return None, None, "heavy_metal_or_organometallic"

    # Single-component desalting
    mol = LFC.choose(mol)
    if mol is None:
        return None, None, "lfc_failed"

    # Post-desalting organic check
    org_z = {a.GetAtomicNum() for a in mol.GetAtoms()}
    if not org_z.issubset(ALLOWED_ATOMIC_NUMS_ORG):
        return None, None, "inorganic_after_lfc"
    if 6 not in org_z or mol.GetNumHeavyAtoms() < 2:
        return None, None, "non_organic_or_too_small"

    can_smi = Chem.MolToSmiles(mol, canonical=True)
    return can_smi, mol, None


def aggregate_records(raw_items, task_type="reg"):
    """
    raw_items: list of (can_smi, mol, y, name, cas)
    Returns DataFrame with unique canonical SMILES.
    """
    grouped = defaultdict(list)
    meta = {}
    for can_smi, mol, y, name, cas in raw_items:
        grouped[can_smi].append(float(y))
        if can_smi not in meta:
            meta[can_smi] = (mol, name, cas)

    rows = []
    n_conflicts = 0
    for can_smi, vals in grouped.items():
        mol, name, cas = meta[can_smi]
        if task_type == "cls":
            uvals = set(int(round(v)) for v in vals)
            if len(uvals) > 1:
                n_conflicts += 1
                continue
            y_agg = float(next(iter(uvals)))
        else:
            y_agg = float(np.median(vals)) if len(vals) >= 3 else float(np.mean(vals))

        rows.append({
            "smiles": can_smi,
            "name": name,
            "cas": cas,
            "y": y_agg,
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "n_heavy": mol.GetNumHeavyAtoms(),
            "mw": round(Descriptors.MolWt(mol), 3),
            "xlogp": round(Descriptors.MolLogP(mol), 3),
            "chem_class": classify_mol(mol),
        })
    return pd.DataFrame(rows), n_conflicts


def curate_opera():
    opera_specs = [
        ("OPERA_LogP", "LogP", "reg"),
        ("OPERA_WS", "LogMolar", "reg"),
        ("OPERA_VP", "LogVP", "reg"),
        ("OPERA_BP", "BP", "reg"),
        ("OPERA_MP", "MP", "reg"),
        ("OPERA_RBioDeg", "Ready_Biodeg", "cls"),
    ]
    logs = []
    for ep, col, task_type in opera_specs:
        folder = os.path.join("data", "opera", "extracted", ep)
        raw_count = 0
        rejects = defaultdict(int)
        items = []
        for prefix in ("TR_", "TST_"):
            for sdf in sorted(glob.glob(os.path.join(folder, f"{prefix}*.sdf"))):
                for mol in Chem.SDMolSupplier(sdf, sanitize=True):
                    raw_count += 1
                    if mol is None:
                        rejects["invalid_sdf"] += 1
                        continue
                    props = mol.GetPropsAsDict()
                    val = props.get(col)
                    if val is None or val == "":
                        rejects["missing_y"] += 1
                        continue
                    try:
                        y = float(val)
                    except ValueError:
                        rejects["non_numeric_y"] += 1
                        continue
                    if np.isnan(y):
                        rejects["nan_y"] += 1
                        continue
                    # Check raw SMILES first to catch heavy-metal salts before Canonical_QSARr
                    raw_smi = str(props.get("SMILES") or "")
                    qsar_smi = str(props.get("Canonical_QSARr") or "")
                    # Pre-check raw SMILES for heavy metals if present
                    if raw_smi:
                        rm = Chem.MolFromSmiles(raw_smi)
                        if rm is not None:
                            rz = {a.GetAtomicNum() for a in rm.GetAtoms()}
                            if not rz.issubset(ALLOWED_ATOMIC_NUMS_RAW):
                                rejects["heavy_metal_or_organometallic"] += 1
                                continue
                    can_smi, cmol, reason = standardize_organic_mol(qsar_smi or raw_smi, fallback_mol=mol)
                    if reason is not None:
                        rejects[reason] += 1
                        continue
                    name = str(props.get("preferred_name") or props.get("NAME") or props.get("CAS") or can_smi)
                    cas = str(props.get("CAS") or "")
                    items.append((can_smi, cmol, y, name, cas))

        df, n_conf = aggregate_records(items, task_type=task_type)
        out_path = os.path.join("data", "processed", f"{ep}.csv")
        df.to_csv(out_path, index=False)
        logs.append({
            "dataset": ep,
            "task": task_type,
            "raw_records": raw_count,
            "rejected_heavy_metal": rejects["heavy_metal_or_organometallic"],
            "rejected_other": sum(v for k, v in rejects.items() if k != "heavy_metal_or_organometallic"),
            "label_conflicts": n_conf,
            "final_unique": len(df),
            "source": "US EPA OPERA S1 (Mansouri et al., 2018)",
        })
        print(f"[CURATED] {ep:20s} raw={raw_count:6d} | heavy_metal_rm={rejects['heavy_metal_or_organometallic']:4d} | final_unique={len(df):6d}")
    return logs


def curate_bcf():
    raw1 = pd.read_csv("data/bcf/repo/data/BCF_model_dataset.csv")
    raw2 = pd.read_csv("data/bcf/repo/data/External_dataset.csv")
    raw_count = len(raw1) + len(raw2)
    rejects = defaultdict(int)
    items = []

    for _, row in raw1.iterrows():
        val = pd.to_numeric(row["logBCF"], errors="coerce")
        if pd.isna(val):
            rejects["missing_y"] += 1
            continue
        can_smi, cmol, reason = standardize_organic_mol(str(row["SMILES"]))
        if reason is not None:
            rejects[reason] += 1
            continue
        cas = str(row.get("CAS") or row.get("Chem ID") or "")
        items.append((can_smi, cmol, float(val), cas, cas))

    for idx, row in raw2.iterrows():
        val = pd.to_numeric(row["logBCF"], errors="coerce")
        if pd.isna(val):
            rejects["missing_y"] += 1
            continue
        can_smi, cmol, reason = standardize_organic_mol(str(row["SMILES"]))
        if reason is not None:
            rejects[reason] += 1
            continue
        items.append((can_smi, cmol, float(val), f"ExtPFAS_{idx+1}", ""))

    df, n_conf = aggregate_records(items, task_type="reg")
    out_path = os.path.join("data", "processed", "BCF_Curated.csv")
    df.to_csv(out_path, index=False)
    print(f"[CURATED] {'BCF_Curated':20s} raw={raw_count:6d} | heavy_metal_rm={rejects['heavy_metal_or_organometallic']:4d} | final_unique={len(df):6d}")
    return [{
        "dataset": "BCF_Curated",
        "task": "reg",
        "raw_records": raw_count,
        "rejected_heavy_metal": rejects["heavy_metal_or_organometallic"],
        "rejected_other": sum(v for k, v in rejects.items() if k != "heavy_metal_or_organometallic"),
        "label_conflicts": n_conf,
        "final_unique": len(df),
        "source": "FF-DMPNN BCF compiled experimental set + 18 PFAS external (Zhao et al.)",
    }]


def curate_envirotox():
    sub_df = pd.read_excel("data/envirotox/repo/data-raw/envirotox.xlsx", sheet_name="substance")
    test_df = pd.read_excel("data/envirotox/repo/data-raw/envirotox.xlsx", sheet_name="test")

    cas_to_info = {}
    heavy_metal_rm = 0
    other_rm = 0
    for _, row in sub_df.iterrows():
        cas = row["CAS"]
        # Native EnviroTox Heavy Metals flag
        hm_flag = row.get("Heavy Metals")
        if pd.notna(hm_flag) and (str(hm_flag).strip() in ("1", "1.0", "True", "TRUE", "Yes")):
            heavy_metal_rm += 1
            continue
        # Check raw Canonical SMILES first to catch heavy-metal salts
        raw_smi = row.get("Canonical SMILES")
        desalt_smi = row.get("Desalted Canonical SMILES")
        if pd.notna(raw_smi) and str(raw_smi).strip():
            rm = Chem.MolFromSmiles(str(raw_smi).strip())
            if rm is not None:
                rz = {a.GetAtomicNum() for a in rm.GetAtoms()}
                if not rz.issubset(ALLOWED_ATOMIC_NUMS_RAW):
                    heavy_metal_rm += 1
                    continue
        use_smi = str(desalt_smi) if (pd.notna(desalt_smi) and str(desalt_smi).strip()) else (str(raw_smi) if pd.notna(raw_smi) else "")
        can_smi, cmol, reason = standardize_organic_mol(use_smi)
        if reason is not None:
            if reason == "heavy_metal_or_organometallic":
                heavy_metal_rm += 1
            else:
                other_rm += 1
            continue
        name = str(row.get("Chemical name") or cas)
        cas_to_info[cas] = (can_smi, cmol, name, str(cas))

    # Acute records, mg/L, > 0, not 5x above water solubility
    acute = test_df[
        (test_df["Test type"].astype(str).str.upper() == "A")
        & (test_df["Unit"].astype(str).str.strip().str.lower() == "mg/l")
        & (pd.to_numeric(test_df["Effect value"], errors="coerce") > 0)
    ].copy()
    if "Effect is 5X above water solubility" in acute.columns:
        acute = acute[acute["Effect is 5X above water solubility"] != 1]

    acute["log10_mgL"] = np.log10(pd.to_numeric(acute["Effect value"], errors="coerce"))
    acute = acute[acute["CAS"].isin(cas_to_info.keys())].copy()
    acute["can_smi"] = acute["CAS"].map(lambda c: cas_to_info[c][0])

    smi_meta = {v[0]: (v[1], v[2], v[3]) for v in cas_to_info.values()}

    logs = []
    trophic_series = {}
    for tl in ["FISH", "INVERT", "ALGAE"]:
        sub = acute[acute["Trophic Level"].astype(str).str.upper().str.strip() == tl]
        # Geometric mean per (chemical, species), then median across species (robust to single-record outliers)
        sp_gm = sub.groupby(["can_smi", "Latin name"])["log10_mgL"].mean().reset_index()
        chem_agg = sp_gm.groupby("can_smi")["log10_mgL"].median()
        trophic_series[tl] = chem_agg

        if tl in ("FISH", "INVERT"):
            ep_name = f"EnviroTox_{tl}"
            rows = []
            for smi, y in chem_agg.items():
                mol, name, cas = smi_meta[smi]
                rows.append({
                    "smiles": smi,
                    "name": name,
                    "cas": cas,
                    "y": float(y),
                    "formula": rdMolDescriptors.CalcMolFormula(mol),
                    "n_heavy": mol.GetNumHeavyAtoms(),
                    "mw": round(Descriptors.MolWt(mol), 3),
                    "xlogp": round(Descriptors.MolLogP(mol), 3),
                    "chem_class": classify_mol(mol),
                })
            df = pd.DataFrame(rows)
            df.to_csv(os.path.join("data", "processed", f"{ep_name}.csv"), index=False)
            logs.append({
                "dataset": ep_name,
                "task": "reg",
                "raw_records": len(sub),
                "rejected_heavy_metal": heavy_metal_rm,
                "rejected_other": other_rm,
                "label_conflicts": 0,
                "final_unique": len(df),
                "source": "HESI EnviroTox v2.0.0 Acute (Connors et al., 2019)",
            })
            print(f"[CURATED] {ep_name:20s} raw_tests={len(sub):6d} | heavy_metal_sub_rm={heavy_metal_rm:4d} | final_unique={len(df):6d}")

    # GHS Regulatory Minimum across FISH, INVERT, ALGAE
    ghs_min = pd.DataFrame(trophic_series).min(axis=1).dropna()
    rows = []
    for smi, y in ghs_min.items():
        mol, name, cas = smi_meta[smi]
        rows.append({
            "smiles": smi,
            "name": name,
            "cas": cas,
            "y": float(y),
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "n_heavy": mol.GetNumHeavyAtoms(),
            "mw": round(Descriptors.MolWt(mol), 3),
            "xlogp": round(Descriptors.MolLogP(mol), 3),
            "chem_class": classify_mol(mol),
        })
    df_ghs = pd.DataFrame(rows)
    df_ghs.to_csv(os.path.join("data", "processed", "EnviroTox_GHS_Min.csv"), index=False)
    logs.append({
        "dataset": "EnviroTox_GHS_Min",
        "task": "reg_ghs",
        "raw_records": len(acute),
        "rejected_heavy_metal": heavy_metal_rm,
        "rejected_other": other_rm,
        "label_conflicts": 0,
        "final_unique": len(df_ghs),
        "source": "HESI EnviroTox v2.0.0 Acute Min(Fish,Invert,Algae)",
    })
    print(f"[CURATED] {'EnviroTox_GHS_Min':20s} raw_tests={len(acute):6d} | heavy_metal_sub_rm={heavy_metal_rm:4d} | final_unique={len(df_ghs):6d}")
    return logs


def main():
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    os.makedirs("results", exist_ok=True)
    print("=" * 100)
    print("RUNNING STANDARDIZED DATA CURATION PIPELINE (PRE-DESALTING HEAVY-METAL FILTER + LFC)")
    print("=" * 100)
    all_logs = []
    all_logs.extend(curate_opera())
    all_logs.extend(curate_bcf())
    all_logs.extend(curate_envirotox())
    log_df = pd.DataFrame(all_logs)
    log_df.to_csv(os.path.join("results", "curation_audit.csv"), index=False)
    print("\nSaved curation log to results/curation_audit.csv")


if __name__ == "__main__":
    main()
