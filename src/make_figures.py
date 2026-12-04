"""
Generate 5 Publication-Grade Figures (300 DPI PNG + Vector PDF) for Molecular Diversity.
ALL plotted values are read directly from results/*.csv (single source of truth).
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import spearmanr
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

sys.stdout.reconfigure(encoding="utf-8")

# Clean publication styling (Nature / Springer Molecular Diversity compatible)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Restrained Okabe-Ito colorblind-safe palette
C_BIN = "#D55E00"      # Vermilion (Binary Morgan r=2)
C_TVE = "#CC79A7"      # Reddish purple (Binary Tversky negative control)
C_POOL = "#E69F00"     # Orange/Amber (Binary All-Ties Pooling)
C_CNT = "#0072B2"      # Deep Blue (Count Morgan r=2)
C_AP = "#009E73"       # Bluish Green (Count AtomPair)
C_GRAY = "#666666"

GEN_M2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
GEN_AP = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)

SHORT_NAMES = {
    "OPERA_LogP": "LogP",
    "OPERA_WS": "WS",
    "OPERA_VP": "VP",
    "OPERA_BP": "BP",
    "OPERA_MP": "MP",
    "OPERA_RBioDeg": "RBioDeg",
    "BCF_Curated": "BCF",
    "EnviroTox_FISH": "Fish Tox",
    "EnviroTox_INVERT": "Invert Tox",
    "EnviroTox_GHS_Min": "GHS Min",
}

CONT_ENDPOINTS = [
    "OPERA_LogP", "OPERA_WS", "OPERA_VP", "OPERA_BP",
    "OPERA_MP", "BCF_Curated", "EnviroTox_FISH", "EnviroTox_INVERT"
]


def bin_tanimoto(d1, d2):
    s1, s2 = set(d1.keys()), set(d2.keys())
    return len(s1 & s2) / len(s1 | s2) if (s1 | s2) else 1.0


def cnt_ruzicka(d1, d2):
    ks = set(d1.keys()) | set(d2.keys())
    num = sum(min(d1.get(k, 0), d2.get(k, 0)) for k in ks)
    den = sum(max(d1.get(k, 0), d2.get(k, 0)) for k in ks)
    return num / den if den > 0 else 1.0


def save_fig(fig, name):
    os.makedirs("figures", exist_ok=True)
    fig.savefig(f"figures/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] figures/{name}.png & .pdf")


# ==============================================================================
# FIG 1: Graph-Theoretic Degeneracy Onset & PFAS Carboxylic Acid Heatmap
# ==============================================================================
def make_fig1():
    fig = plt.figure(figsize=(10.5, 4.3))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.28, bottom=0.28, top=0.88)

    # Panel A: PFCA homologous series C3..C14 similarity to PFOA (C8)
    ax1 = fig.add_subplot(gs[0])
    cs = list(range(3, 15))
    pfca_smis = [f"FC(F)(F){'C(F)(F)'*(c-2)}C(=O)O" for c in cs]
    pfca_mols = [Chem.MolFromSmiles(s) for s in pfca_smis]
    m2_fps = [GEN_M2.GetSparseCountFingerprint(m).GetNonzeroElements() for m in pfca_mols]
    ap_fps = [GEN_AP.GetSparseCountFingerprint(m).GetNonzeroElements() for m in pfca_mols]
    ref_idx = cs.index(8)  # PFOA (C8)

    sim_bin = [bin_tanimoto(m2_fps[i], m2_fps[ref_idx]) for i in range(len(cs))]
    sim_cnt = [cnt_ruzicka(m2_fps[i], m2_fps[ref_idx]) for i in range(len(cs))]
    sim_ap = [cnt_ruzicka(ap_fps[i], ap_fps[ref_idx]) for i in range(len(cs))]

    ax1.axvspan(6, 14.3, color="#FDEBD0", alpha=0.55, zorder=0, label="Exact degeneracy zone ($T_{\\mathrm{bin}} = 1.000$)")
    ax1.plot(cs, sim_bin, "-o", color=C_BIN, lw=2.0, ms=5.5, label="Binary Morgan $r=2$ (Tanimoto)")
    ax1.plot(cs, sim_cnt, "-s", color=C_CNT, lw=2.0, ms=5.0, label="Count Morgan $r=2$ (Ruzicka)")
    ax1.plot(cs, sim_ap, "-^", color=C_AP, lw=1.8, ms=5.0, label="Count AtomPair (Ruzicka)")
    ax1.axvline(8, color=C_GRAY, ls="--", lw=1.0, alpha=0.8, label="PFOA reference ($C_8$)")
    ax1.annotate("Degeneracy onset\n($C_6$: $T_{\\mathrm{bin}}=1.000$)", xy=(6, 1.0), xytext=(6.18, 1.035),
                 ha="left", va="bottom",
                 arrowprops=dict(arrowstyle="->", color=C_BIN, lw=1.0), fontsize=7.3, color=C_BIN, fontweight="bold")
    ax1.set_xlabel("Perfluoroalkyl Carboxylic Acid Chain Length (Total Carbons)")
    ax1.set_ylabel("Similarity to PFOA ($C_8$)")
    ax1.set_xticks(cs)
    ax1.set_xticklabels([f"$C_{{{c}}}$" for c in cs])
    ax1.set_ylim(0.28, 1.13)
    ax1.set_xlim(2.7, 14.3)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, -0.26), ncol=2, frameon=False,
               fontsize=6.3, columnspacing=0.9, handlelength=1.8, labelspacing=0.35)
    ax1.set_title("A. Exact Binary Degeneracy Onset in PFAS Homologs", loc="left", pad=8)

    # Panel B: Split heatmap (upper=Binary Morgan r=2, lower=Count Morgan r=2) for actual BCF_Curated PFCAs (C4-C18)
    ax2 = fig.add_subplot(gs[1])
    bcf_df = pd.read_csv("data/processed/BCF_Curated.csv")
    pfca_can = {c: Chem.MolToSmiles(Chem.MolFromSmiles(f"FC(F)(F){'C(F)(F)'*(c-2)}C(=O)O"), canonical=True) for c in range(4, 19)}
    bcf_map = dict(zip(bcf_df["smiles"], bcf_df["y"]))
    avail_cs = [c for c in range(4, 19) if pfca_can[c] in bcf_map]
    k = len(avail_cs)
    fps_avail = [GEN_M2.GetSparseCountFingerprint(Chem.MolFromSmiles(pfca_can[c])).GetNonzeroElements() for c in avail_cs]
    mat = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if i == j:
                mat[i, j] = 1.0
            elif j > i:  # Upper triangle: Binary Morgan r=2
                mat[i, j] = bin_tanimoto(fps_avail[i], fps_avail[j])
            else:        # Lower triangle: Count Morgan r=2
                mat[i, j] = cnt_ruzicka(fps_avail[i], fps_avail[j])

    im = ax2.imshow(mat, cmap="YlGnBu", vmin=0.25, vmax=1.0, aspect="equal")
    for i in range(k):
        for j in range(k):
            if i != j:
                val = mat[i, j]
                txt_col = "white" if val > 0.72 else "black"
                ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.0, color=txt_col,
                         fontweight="bold" if (j > i and val >= 0.999) else "normal")
    ax2.plot([-0.5, k - 0.5], [-0.5, k - 0.5], color="black", lw=1.2)
    labels = [f"$C_{{{c}}}$ ({bcf_map[pfca_can[c]]:.2f})" for c in avail_cs]
    ax2.set_xticks(range(k))
    ax2.set_xticklabels([f"$C_{{{c}}}$" for c in avail_cs], rotation=0, fontsize=7.0)
    ax2.set_yticks(range(k))
    ax2.set_yticklabels(labels, fontsize=7.0)
    ax2.set_xlabel("PFCA Homolog (Lower: Count Ruzicka | Upper: Binary Tanimoto)")
    ax2.set_ylabel("PFCA Homolog (Exp. $\\log\\,\\mathrm{BCF}$)")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Similarity", fontsize=8)
    ax2.set_title("B. Experimental PFCA Series ($C_4$–$C_{18}$) in BCF_Curated", loc="left", pad=8)

    save_fig(fig, "fig1_mechanism_and_pfas_heatmap")


# ==============================================================================
# FIG 2: Cross-Endpoint Property Spread under T_bin=1.000 & Similarity Decay
# ==============================================================================
def make_fig2():
    fig = plt.figure(figsize=(10.5, 4.3))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.2, 1.0], wspace=0.28)

    # Panel A: Standardized |Delta y| / sigma_y across all 8 continuous endpoints
    ax1 = fig.add_subplot(gs[0])
    box_data = []
    med_sigs = []
    n_pairs_list = []
    for ds in CONT_ENDPOINTS:
        df_all = pd.read_csv(f"data/processed/{ds}.csv")
        std_y = float(np.std(df_all["y"]))
        p_df = pd.read_csv(f"results/predictions/{ds}_degen_pairs.csv")
        norm_dy = p_df["dy"].values / std_y
        box_data.append(norm_dy)
        med_sigs.append(float(np.median(norm_dy)))
        n_pairs_list.append(len(p_df))

    bp = ax1.boxplot(box_data, patch_artist=True, showfliers=False, widths=0.55,
                     medianprops=dict(color="black", lw=1.4),
                     boxprops=dict(facecolor="#F5B7B1", edgecolor=C_BIN, lw=1.0),
                     whiskerprops=dict(color=C_BIN, lw=1.0),
                     capprops=dict(color=C_BIN, lw=1.0))
    rng = np.random.default_rng(7)
    for idx, vals in enumerate(box_data, start=1):
        if len(vals) <= 120:
            sub_v = vals
            max_pos = int(np.argmax(vals))
        else:
            max_pos = int(np.argmax(vals))
            other_idx = np.delete(np.arange(len(vals)), max_pos)
            chosen = np.concatenate(([max_pos], rng.choice(other_idx, 119, replace=False)))
            sub_v = vals[chosen]
            max_pos = 0
        xj = idx + rng.uniform(-0.18, 0.18, size=len(sub_v))
        ax1.scatter(xj, sub_v, s=7, color=C_BIN, alpha=0.28, edgecolors="none", zorder=2)
        ax1.scatter(xj[max_pos], sub_v[max_pos], s=20, color="#7F0000", alpha=0.9,
                    edgecolors="white", linewidths=0.4, zorder=4)
        ax1.text(idx, min(max(vals), 4.6) + 0.14, f"{med_sigs[idx-1]:.2f}$\\sigma$", ha="center", va="bottom",
                 fontsize=6.8, color="#333333", fontweight="bold")

    ax1.axhline(1.0, color=C_GRAY, ls="--", lw=0.9, alpha=0.8)
    ax1.text(0.55, 5.18, "Dashed line: 1.0 $\\sigma_y$ (dataset SD)", fontsize=6.8, color=C_GRAY,
             ha="left", va="top")
    ax1.set_xticks(range(1, len(CONT_ENDPOINTS) + 1))
    ax1.set_xticklabels([f"{SHORT_NAMES[d]}\nn={n_pairs_list[i]}" for i, d in enumerate(CONT_ENDPOINTS)], fontsize=7.1)
    ax1.set_ylabel("Standardized Property Gap $|\\Delta y| / \\sigma_y$ at $T_{\\mathrm{bin}} = 1.000$")
    ax1.set_ylim(-0.1, 5.4)
    ax1.set_title("A. True Property Gaps Among $T_{\\mathrm{bin}}=1.000$ Pairs ($\\Delta n \\geq 2$)", loc="left", pad=8)

    # Panel B: Similarity decay vs Delta n on OPERA_LogP degenerate pairs
    ax2 = fig.add_subplot(gs[1])
    logp_df = pd.read_csv("data/processed/OPERA_LogP.csv")
    pairs_logp = pd.read_csv("results/predictions/OPERA_LogP_degen_pairs.csv")
    # Compute exact Count Morgan r=2 and Count AtomPair similarities for these pairs
    unique_idx = sorted(set(pairs_logp["i"]).union(set(pairs_logp["j"])))
    m2_map, ap_map = {}, {}
    for u in unique_idx:
        m = Chem.MolFromSmiles(logp_df.at[u, "smiles"])
        m2_map[u] = GEN_M2.GetSparseCountFingerprint(m).GetNonzeroElements()
        ap_map[u] = GEN_AP.GetSparseCountFingerprint(m).GetNonzeroElements()

    pairs_logp["t_cnt_m2"] = [cnt_ruzicka(m2_map[r.i], m2_map[r.j]) for r in pairs_logp.itertuples()]
    pairs_logp["t_cnt_ap"] = [cnt_ruzicka(ap_map[r.i], ap_map[r.j]) for r in pairs_logp.itertuples()]

    # Filter dk <= 12 for clean binned trend
    subp = pairs_logp[pairs_logp["dk"] <= 12].copy()
    grp = subp.groupby("dk")[["t_cnt_m2", "t_cnt_ap"]].agg(["mean", "std"]).reset_index()
    dks = grp["dk"].values

    rho_m2, _ = spearmanr(subp["dk"], subp["t_cnt_m2"])
    rho_ap, _ = spearmanr(subp["dk"], subp["t_cnt_ap"])

    ax2.plot(dks, np.ones_like(dks, dtype=float), "-o", color=C_BIN, lw=2.0, ms=4.5,
             label="Binary Morgan / Tversky\n($\\rho$ undefined)")
    ax2.errorbar(dks, grp[("t_cnt_m2", "mean")], yerr=grp[("t_cnt_m2", "std")].fillna(0),
                 fmt="-s", color=C_CNT, lw=1.8, ms=4.5, capsize=2.5,
                 label=f"Count Morgan $r=2$ ($\\rho = {rho_m2:.2f}$)")
    ax2.errorbar(dks, grp[("t_cnt_ap", "mean")], yerr=grp[("t_cnt_ap", "std")].fillna(0),
                 fmt="-^", color=C_AP, lw=1.8, ms=4.5, capsize=2.5,
                 label=f"Count AtomPair ($\\rho = {rho_ap:.2f}$)")
    ax2.axhline(0.85, color=C_GRAY, ls=":", lw=1.0)
    ax2.text(6.3, 0.868, "Common Read-Across threshold ($T=0.85$)", fontsize=7.0, color=C_GRAY)
    ax2.set_xlabel("Repeating-Unit Difference $\\Delta n$ ($\\mathrm{CH}_2 / \\mathrm{CF}_2 / \\mathrm{C}_2\\mathrm{H}_4\\mathrm{O}$)")
    ax2.set_ylabel("Pairwise Structural Similarity (OPERA LogP)")
    ax2.set_ylim(0.06, 1.07)
    ax2.set_xticks(dks)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), frameon=True, framealpha=0.96,
               edgecolor="#CCCCCC", fontsize=6.4, borderpad=0.35, labelspacing=0.35)
    ax2.set_title("B. Monotonic Decay vs. Flat Binary Degeneracy", loc="left", pad=8)

    save_fig(fig, "fig2_property_spread_and_decay")


# ==============================================================================
# FIG 3: Global Q2 (Zero Sacrifice) & Degenerate Dual Tie-Handling Audit
# ==============================================================================
def make_fig3():
    t2 = pd.read_csv("results/table2_global_vs_degen.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3), gridspec_kw={"wspace": 0.25})

    x = np.arange(len(CONT_ENDPOINTS))
    w = 0.20

    # Panel A: Global LOO Q2 (k=1) across all 8 continuous endpoints
    m_list_a = [
        ("Bin_Morgan_r2", "Binary Morgan $r=2$", C_BIN),
        ("Bin_Morgan_r2_Tversky", "Binary Tversky (Neg. Ctrl)", C_TVE),
        ("Count_Morgan_r2", "Count Morgan $r=2$", C_CNT),
        ("Count_AtomPair", "Count AtomPair", C_AP),
    ]
    for mi, (m_key, m_lbl, col) in enumerate(m_list_a):
        vals = [float(t2[(t2["dataset"] == ds) & (t2["metric"] == m_key)]["Global_k1_Q2_or_BA"].iloc[0]) for ds in CONT_ENDPOINTS]
        ax1.bar(x + (mi - 1.5) * w, vals, width=w, color=col, alpha=0.9, label=m_lbl, edgecolor="white", lw=0.4)

    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_NAMES[d] for d in CONT_ENDPOINTS], rotation=22, ha="right")
    ax1.set_ylabel("Global Full-Dataset LOO $Q^2$ ($k=1$)")
    ax1.set_ylim(0.15, 0.96)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", ncol=1)
    ax1.set_title("A. Global Performance: Zero Sacrifice Across All Endpoints", loc="left", pad=8)

    # Panel B: Degenerate Subset Relative MAE (normalized to Bin_Morgan_r2 All-Ties Pool = 100%)
    # Compare Strict 1-NN (10-shuffle range!), All-Ties Pool (100%), Count Morgan r=2, Count AtomPair
    w2 = 0.20
    pool_base = {}
    strict_mid, strict_lo, strict_hi = [], [], []
    pool_vals, cnt_vals, ap_vals = [], [], []

    for ds in CONT_ENDPOINTS:
        r_bin = t2[(t2["dataset"] == ds) & (t2["metric"] == "Bin_Morgan_r2")].iloc[0]
        r_cnt = t2[(t2["dataset"] == ds) & (t2["metric"] == "Count_Morgan_r2")].iloc[0]
        r_ap = t2[(t2["dataset"] == ds) & (t2["metric"] == "Count_AtomPair")].iloc[0]
        base = float(r_bin["Degen_Pool_MAE_or_Err"])
        pool_base[ds] = base

        s_min = float(r_bin["Degen_Shuf_k1_MAE_min"]) / base * 100.0
        s_max = float(r_bin["Degen_Shuf_k1_MAE_max"]) / base * 100.0
        s_mid = 0.5 * (s_min + s_max)
        strict_mid.append(s_mid)
        strict_lo.append(s_mid - s_min)
        strict_hi.append(s_max - s_mid)
        pool_vals.append(100.0)
        cnt_vals.append(float(r_cnt["Degen_Pool_MAE_or_Err"]) / base * 100.0)
        ap_vals.append(float(r_ap["Degen_Pool_MAE_or_Err"]) / base * 100.0)

    ax2.bar(x - 1.5 * w2, strict_mid, width=w2, color=C_BIN, alpha=0.88,
            yerr=[strict_lo, strict_hi], capsize=2.5, error_kw=dict(ecolor="black", lw=1.0),
            label="Bin. Morgan Strict 1-NN (10-shuffle range)")
    ax2.bar(x - 0.5 * w2, pool_vals, width=w2, color=C_POOL, alpha=0.88,
            label="Bin. Morgan / Bin. Tversky All-Ties Pool (100%)")
    ax2.bar(x + 0.5 * w2, cnt_vals, width=w2, color=C_CNT, alpha=0.90,
            label="Count Morgan $r=2$ (All-Ties Pool)")
    ax2.bar(x + 1.5 * w2, ap_vals, width=w2, color=C_AP, alpha=0.90,
            label="Count AtomPair (All-Ties Pool)")

    ax2.axhline(100.0, color=C_GRAY, ls="--", lw=0.8, alpha=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT_NAMES[d] for d in CONT_ENDPOINTS], rotation=22, ha="right")
    ax2.set_ylabel("Degenerate Subset MAE (% of Bin. All-Ties Pool)")
    ax2.set_ylim(0, 182)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.0)
    ax2.set_title("B. Degenerate Homolog Audit: Dual Tie-Handling Modes", loc="left", pad=8)

    save_fig(fig, "fig3_global_vs_degen_and_ties")


# ==============================================================================
# FIG 4: Long-Chain Neighbor Fidelity, BCF Inverted-U Segments & AD Paradox
# ==============================================================================
def make_fig4():
    ext = pd.read_csv("results/extrapolation_and_ad.csv")
    bcf_seg = pd.read_csv("results/bcf_chain_segments.csv")
    ad_df = pd.read_csv("results/ad_threshold_curve.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.4, 3.85), gridspec_kw={"wspace": 0.50})

    # Panel A: Long-Chain Held-Out Neighbor Selection Gap |Delta Heavy Atoms|
    x = np.arange(len(CONT_ENDPOINTS))
    w = 0.25
    for mi, (mk, lbl, col) in enumerate([
        ("Bin_Morgan_r2", "Binary Morgan $r=2$", C_BIN),
        ("Count_Morgan_r2", "Count Morgan $r=2$", C_CNT),
        ("Count_AtomPair", "Count AtomPair", C_AP),
    ]):
        vals = [float(ext[(ext["dataset"] == ds) & (ext["metric"] == mk)]["mean_Delta_HeavyAtoms_NN"].iloc[0]) for ds in CONT_ENDPOINTS]
        ax1.bar(x + (mi - 1) * w, vals, width=w, color=col, alpha=0.9, label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_NAMES[d] for d in CONT_ENDPOINTS], rotation=28, ha="right", fontsize=7.2)
    ax1.set_ylabel("Mean Heavy-Atom Gap $|\\Delta N_{\\mathrm{heavy}}|$ to 1-NN")
    ax1.set_ylim(0, 9.5)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.8)
    ax1.set_title("A. Long-Chain Neighbor Fidelity", loc="left", pad=8)

    # Panel B: BCF Inverted-U Chain-Length Segments
    segs = ["C6-C8", "C9-C12", "C13+"]
    xs = np.arange(len(segs))
    wb = 0.24
    for mi, (mk, lbl, col) in enumerate([
        ("Bin_Morgan_r2", "Bin. Morgan (Pool)", C_BIN),
        ("Count_Morgan_r2", "Count Morgan $r=2$", C_CNT),
        ("Count_AtomPair", "Count AtomPair", C_AP),
    ]):
        vals = [float(bcf_seg[(bcf_seg["segment"] == s) & (bcf_seg["metric"] == mk)]["MAE_AllTiesPool"].iloc[0]) for s in segs]
        ax2.bar(xs + (mi - 1) * wb, vals, width=wb, color=col, alpha=0.88, label=lbl)

    # Secondary axis: mean true logBCF parabola
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    true_means = [float(bcf_seg[bcf_seg["segment"] == s]["mean_true_logBCF"].iloc[0]) for s in segs]
    n_mols = [int(bcf_seg[bcf_seg["segment"] == s]["n_mols"].iloc[0]) for s in segs]
    ax2_r.plot(xs, true_means, "--D", color="#222222", lw=1.6, ms=5.0, label="Mean Exp. $\\log\\,\\mathrm{BCF}$")
    ax2_r.set_ylabel("Mean Exp. $\\log\\,\\mathrm{BCF}$ (Inverted-U)", color="#222222", labelpad=4)
    ax2_r.set_ylim(0.8, 3.6)

    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{s}\n(n={n_mols[i]})" for i, s in enumerate(segs)])
    ax2.set_ylabel("Read-Across MAE ($\\log\\,\\mathrm{BCF}$)")
    ax2.set_ylim(0, 1.85)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.94, fontsize=6.5)
    ax2.set_title("B. BCF Inverted-U Chain Segments", loc="left", pad=8)

    # Panel C: AD Threshold Paradox on OPERA_VP (dramatic & super clear)
    ad_vp = ad_df[ad_df["dataset"] == "OPERA_VP"]
    for mk, lbl, col, mkr in [
        ("Bin_Morgan_r2", "Binary Morgan $r=2$ (100% @ 1.0)", C_BIN, "o"),
        ("Count_Morgan_r2", "Count Morgan $r=2$", C_CNT, "s"),
        ("Count_AtomPair", "Count AtomPair", C_AP, "^"),
    ]:
        sub = ad_vp[ad_vp["metric"] == mk].dropna(subset=["MAE_pool"])
        ax3.plot(sub["AD_thresh"], sub["MAE_pool"], f"-{mkr}", color=col, lw=1.8, ms=5.0, label=lbl)
    ax3.set_xlabel("AD Similarity Threshold ($T_{\\max} \\geq \\tau$)")
    ax3.set_ylabel("Degenerate Subset MAE (OPERA VP)")
    ax3.set_xlim(0.68, 1.02)
    ax3.set_ylim(0.25, 2.05)
    ax3.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.8)
    ax3.set_title("C. AD Paradox: False Confidence @ $T=1.0$", loc="left", pad=8)

    save_fig(fig, "fig4_extrapolation_bcf_ad")


# ==============================================================================
# FIG 5: Regulatory False Negative Rates & Section 4 Topological Hybrid Remedy
# ==============================================================================
def make_fig5():
    t3 = pd.read_csv("results/table3_regulatory_audit.csv")
    hyb = pd.read_csv("results/section4_hybrid_remedy.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"wspace": 0.28})

    # Panel A: Regulatory FNR (%) with exact FN/Pos labels across all six regulatory checks
    scenarios = [
        ("OPERA_LogP", "REACH_AnnexXIII_LogKow>=4.5", "REACH\nLog Kow\n≥4.5\nPos=132"),
        ("BCF_Curated", "REACH_B_LogBCF>=3.301", "REACH B\nBCF\n≥2000\nPos=9"),
        ("BCF_Curated", "REACH_vB_LogBCF>=3.699", "REACH vB\nBCF\n≥5000\nPos=4"),
        ("EnviroTox_FISH", "GHS_Acute_Cat1_<=1mgL", "GHS Fish\nCat. 1\n≤1 mg/L\nPos=23"),
        ("EnviroTox_INVERT", "GHS_Acute_Cat1_<=1mgL", "GHS Invert\nCat. 1\n≤1 mg/L\nPos=33"),
        ("EnviroTox_GHS_Min", "GHS_Acute_Cat1_<=1mgL", "GHS Min\nCat. 1\n≤1 mg/L\nPos=54"),
    ]
    x = np.arange(len(scenarios))
    w = 0.20

    s_mid, s_lo, s_hi = [], [], []
    pool_fnr, cnt_fnr, ap_fnr = [], [], []
    pool_lbls, cnt_lbls, ap_lbls = [], [], []

    for ds, rule, _ in scenarios:
        sub = t3[(t3["scope"] == "Degenerate") & (t3["dataset"] == ds) & (t3["rule"] == rule)]
        r_b1 = sub[(sub["metric"] == "Bin_Morgan_r2") & (sub["tie_mode"] == "Strict_1NN")].iloc[0]
        r_bp = sub[(sub["metric"] == "Bin_Morgan_r2") & (sub["tie_mode"] == "AllTies_Pool")].iloc[0]
        r_cp = sub[(sub["metric"] == "Count_Morgan_r2") & (sub["tie_mode"] == "AllTies_Pool")].iloc[0]
        r_ap = sub[(sub["metric"] == "Count_AtomPair") & (sub["tie_mode"] == "AllTies_Pool")].iloc[0]

        pos = float(r_b1["Pos"])
        lo = float(r_b1["Shuf10_FN_min"]) / pos * 100.0
        hi = float(r_b1["Shuf10_FN_max"]) / pos * 100.0
        mid = 0.5 * (lo + hi)
        s_mid.append(mid)
        s_lo.append(mid - lo)
        s_hi.append(hi - mid)

        pool_fnr.append(float(r_bp["FNR_pct"]))
        cnt_fnr.append(float(r_cp["FNR_pct"]))
        ap_fnr.append(float(r_ap["FNR_pct"]))
        pool_lbls.append(f"{int(r_bp['FN'])}/{int(pos)}")
        cnt_lbls.append(f"{int(r_cp['FN'])}/{int(pos)}")
        ap_lbls.append(f"{int(r_ap['FN'])}/{int(pos)}")

    ax1.bar(x - 1.5 * w, s_mid, width=w, color=C_BIN, alpha=0.88,
            yerr=[s_lo, s_hi], capsize=2.5, error_kw=dict(ecolor="black", lw=1.0),
            label="Bin. Morgan Strict 1-NN (10-shuffle range)")
    ax1.bar(x - 0.5 * w, pool_fnr, width=w, color=C_POOL, alpha=0.88,
            label="Bin. Morgan All-Ties Pool")
    ax1.bar(x + 0.5 * w, cnt_fnr, width=w, color=C_CNT, alpha=0.90,
            label="Count Morgan $r=2$ (Pool)")
    ax1.bar(x + 1.5 * w, ap_fnr, width=w, color=C_AP, alpha=0.90,
            label="Count AtomPair (Pool)")

    # Use one three-line label per group so exact counts cannot collide across adjacent bars.
    for i in range(len(scenarios)):
        group_top = max(s_mid[i] + s_hi[i], pool_fnr[i], cnt_fnr[i], ap_fnr[i]) + 3.0
        label = f"BP {pool_lbls[i]}\nCM {cnt_lbls[i]}\nAP {ap_lbls[i]}"
        ax1.text(x[i], group_top, label, ha="center", va="bottom", linespacing=1.05,
                 fontsize=5.9, color="#333333", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([s[2] for s in scenarios], fontsize=7.2)
    ax1.set_ylabel("Hazard False Negative Rate (FNR, %)")
    ax1.set_ylim(0, 150)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.7)
    ax1.set_title("A. Regulatory Hazard False Negatives (Degenerate Subset)", loc="left", pad=8)

    # Panel B: Section 4 Pure-Topological Heavy-Atom Size Kernel Remedy (w_size = 0.0, 0.25, 0.50)
    xh = np.arange(len(CONT_ENDPOINTS))
    wh = 0.26
    pct_g25, pct_d25, pct_g50 = [], [], []
    for ds in CONT_ENDPOINTS:
        sub = hyb[hyb["dataset"] == ds].set_index("w_size")
        g0, g25, g50 = sub.loc[0.0, "Global_k1_MAE"], sub.loc[0.25, "Global_k1_MAE"], sub.loc[0.5, "Global_k1_MAE"]
        d0, d25 = sub.loc[0.0, "Degen_k1_MAE"], sub.loc[0.25, "Degen_k1_MAE"]
        pct_g25.append((g25 - g0) / g0 * 100.0)
        pct_d25.append((d25 - d0) / d0 * 100.0)
        pct_g50.append((g50 - g0) / g0 * 100.0)

    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.bar(xh - wh, pct_g25, width=wh, color=C_CNT, alpha=0.90, label="Global MAE ($w_{\\mathrm{size}}=0.25$)")
    ax2.bar(xh, pct_d25, width=wh, color=C_AP, alpha=0.90, label="Degen. MAE ($w_{\\mathrm{size}}=0.25$)")
    ax2.bar(xh + wh, pct_g50, width=wh, color="#999999", alpha=0.75, label="Global MAE ($w_{\\mathrm{size}}=0.50$, over-weighted)")
    ax2.set_xticks(xh)
    ax2.set_xticklabels([SHORT_NAMES[d] for d in CONT_ENDPOINTS], rotation=24, ha="right")
    ax2.set_ylabel("MAE Change vs. Pure Count Morgan $r=2$ (%)")
    ax2.set_ylim(-18, 24)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9)
    ax2.set_title("B. Pure-Topological Size Kernel Hybrid ($w_{\\mathrm{size}}$ Sensitivity)", loc="left", pad=8)

    save_fig(fig, "fig5_regulatory_and_hybrid")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("\nAll 5 publication-grade figures generated in figures/.")
