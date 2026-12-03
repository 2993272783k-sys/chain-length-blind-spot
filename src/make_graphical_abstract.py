"""
Generate Publication-Grade Graphical Abstract (300 DPI PNG + PDF) for Molecular Diversity.
Dimensions: 10.0 x 4.5 in (aspect ratio ~2.2:1, ideal for Springer Graphical Abstract).
All numbers verified directly from results/*.csv.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=300)
ax.set_xlim(0, 10.5)
ax.set_ylim(0, 4.6)
ax.axis("off")

# Top title banner
ax.text(5.25, 4.30, "The Chain-Length Blind Spot in Environmental Cheminformatics",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#1B2631")
ax.text(5.25, 3.96, "Auditing Unfolded Binary Fingerprint Degeneracy Across 10 Curated Fate & PBT Benchmarks (N = 1,602–14,021)",
        ha="center", va="center", fontsize=8.8, color="#4A5568")


def draw_card(x, y, w, h, header_color, bg_color, title, step_tag):
    # Main box
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                         facecolor=bg_color, edgecolor=header_color, linewidth=1.6, zorder=1)
    ax.add_patch(box)
    # Header bar
    hdr = FancyBboxPatch((x, y + h - 0.56), w, 0.56, boxstyle="round,pad=0.06,rounding_size=0.12",
                         facecolor=header_color, edgecolor=header_color, linewidth=1.0, zorder=2)
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - 0.28, f"{step_tag}  {title}",
            ha="center", va="center", fontsize=9.3, fontweight="bold", color="white", zorder=3)


# ---- CARD 1: THE PROBLEM (EXACT DEGENERACY) ----
draw_card(0.25, 0.35, 3.05, 3.30, "#C0392B", "#FDEDEC", "Binary Blind Spot", "1.")

ax.text(1.775, 2.82, "Homologous Repeating Chains\n(PFAS, Surfactants, Alkanes, Rings)",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#78281F", zorder=3)

# Visual mini-diagram inside Card 1
ax.text(1.775, 2.28, "PFHxA (C6)    vs.    PFTeDA (C14)",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1B2631", zorder=3)
ax.text(1.775, 2.00, "log BCF = 0.54 (Non-B)   |   log BCF = 4.15 (vB)",
        ha="center", va="center", fontsize=6.6, color="#555555", zorder=3)

pill1 = FancyBboxPatch((0.46, 1.38), 2.63, 0.40, boxstyle="round,pad=0.04,rounding_size=0.10",
                       facecolor="#FADBD8", edgecolor="#C0392B", lw=1.0, zorder=2)
ax.add_patch(pill1)
ax.text(1.775, 1.58, "Binary Morgan r=2:  T = 1.000",
        ha="center", va="center", fontsize=7.7, fontweight="bold", color="#922B21", zorder=3)

ax.text(1.775, 0.85, "• Exact unfolded degeneracy (L ≥ 2r+1)\n• 0 folding collisions (ExtraFold2048 = 0)\n• Binary Tversky also collapses to 1.000\n• Hides up to 4,074× BCF & 12.9 logVP gaps",
        ha="center", va="center", fontsize=6.9, color="#2C3E50", linespacing=1.42, zorder=3)


# ---- CARD 2: DOWNSTREAM FAILURE ----
draw_card(3.72, 0.35, 3.05, 3.30, "#D35400", "#FEF5E7", "Read-Across Failure", "2.")

ax.text(5.245, 2.82, "Dual Tie-Handling Pathology &\nRegulatory Hazard Misclassification",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#873600", zorder=3)

# Two sub-boxes inside Card 2
b2a = FancyBboxPatch((3.90, 1.88), 2.69, 0.60, boxstyle="round,pad=0.04,rounding_size=0.08",
                     facecolor="#FDEBD0", edgecolor="#E67E22", lw=0.9, zorder=2)
ax.add_patch(b2a)
ax.text(5.245, 2.18, "Strict top-k: Row-Order Chaos\nGHS Cat 1 FNR swings 16.7% → 46.3%\n(9/54 to 25/54 across CSV shuffles)",
        ha="center", va="center", fontsize=6.9, color="#6E2C00", linespacing=1.28, zorder=3)

b2b = FancyBboxPatch((3.90, 1.12), 2.69, 0.60, boxstyle="round,pad=0.04,rounding_size=0.08",
                     facecolor="#FDEBD0", edgecolor="#E67E22", lw=0.9, zorder=2)
ax.add_patch(b2b)
ax.text(5.245, 1.42, "All-Ties Pooling: Equal-Weight Collapse\nREACH BCF B (9/9) & vB (4/4): 100% FN!\nAD Paradox: 100% confidence @ T=1.0",
        ha="center", va="center", fontsize=6.9, color="#6E2C00", linespacing=1.28, zorder=3)

ax.text(5.245, 0.68, "Long-chain 1-NN gap: 3.0–8.2 heavy atoms",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color="#A04000", zorder=3)


# ---- CARD 3: THE REMEDY ----
draw_card(7.20, 0.35, 3.05, 3.30, "#0E6655", "#E8F8F5", "Count-Based Remedy", "3.")

ax.text(8.725, 2.82, "Count Fingerprints (Ruzicka) +\nPure-Topological Size Kernel",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0B5345", zorder=3)

pill3 = FancyBboxPatch((7.38, 2.02), 2.69, 0.46, boxstyle="round,pad=0.04,rounding_size=0.10",
                       facecolor="#D1F2EB", edgecolor="#148F77", lw=1.0, zorder=2)
ax.add_patch(pill3)
ax.text(8.725, 2.25, "PFHxA vs. PFTeDA:  T_count = 0.44\nMonotonic decay (ρ = −0.82)",
        ha="center", va="center", fontsize=7.1, fontweight="bold", color="#0E6251", zorder=3)

ax.text(7.42, 1.24, "✓ Zero Global Penalty (9/9 endpoints win)\n   VP Q²: 0.56→0.82 | Invert Q²: 0.28→0.45\n✓ Homolog MAE cut 14%–64% (0 jitter)\n✓ REACH Screen FNR: 27.3% → 13.6%\n✓ Zero-leakage hybrid (w_size = 0.25)\n✓ q-RASAR: 0% CV_sim=0, Q² +0.10–0.32",
        ha="left", va="center", fontsize=6.7, color="#145A32", linespacing=1.40,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#A3E4D7", lw=0.8),
        zorder=3)

# Connecting Arrows
for x_start, x_end in [(3.36, 3.66), (6.83, 7.14)]:
    arr = FancyArrowPatch((x_start, 2.00), (x_end, 2.00),
                          arrowstyle="Simple,tail_width=4,head_width=11,head_length=8",
                          color="#566573", zorder=4)
    ax.add_patch(arr)

os.makedirs("figures", exist_ok=True)
fig.savefig("figures/graphical_abstract.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig("figures/graphical_abstract.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)
print("[SAVED] figures/graphical_abstract.png & .pdf")
