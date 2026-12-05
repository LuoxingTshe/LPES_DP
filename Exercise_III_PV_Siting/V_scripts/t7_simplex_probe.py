"""Stage 7 (extension) – reverse test with the LandSimplex probe logic: which weights select the sites
that reach the national-interest threshold (>= 5 GWh winter), compared with the other top-50 sites.

LandSimplex probe: score(w) = sum_i w_i * v_i on every weight vector of a uniform simplex lattice
(nimplex fractional grid, step 1/T). nimplex.so is a macOS binary, so the same lattice is built here
with itertools (all compositions of T into n parts, divided by T; C(n+T-1, T) vectors).
Pass rule = the Task 4 site rule: a site's mean score >= P90 of all candidate cells under that vector.

Outputs (VI_outputs):
    figures/simplex_probe_national_interest.png
    tables/simplex_probe_sites.csv
"""
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from V_scripts import utils

NODATA = -9999.0
SIX = ["C1_yield", "C2_grid", "C4_protection", "C5_biodiversity", "C6_wildness", "C7_acceptance"]
LABELS = ["Winter yield", "Grid distance", "Protection", "Biodiversity", "Pre-impact", "Acceptance"]
FOCAL, OTHER = "#c2410c", "#8c8c8c"


def lattice(n, T):
    """All compositions of T into n parts, divided by T (the nimplex fractional simplex grid)."""
    out = []
    for cut in itertools.combinations(range(T + n - 1), n - 1):
        prev, parts = -1, []
        for c in cut:
            parts.append(c - prev - 1)
            prev = c
        parts.append(T + n - 1 - prev - 1)
        out.append(parts)
    return np.array(out, dtype=float) / T


def probe(cell_vals, site_vals, W, q=90, batch=100):
    """pass[s, w] = site mean score >= P_q of the candidate cells' scores under weight vector w."""
    thr = np.empty(len(W))
    for i in range(0, len(W), batch):
        scores = cell_vals @ W[i:i + batch].T
        kth = int(np.ceil(q / 100 * scores.shape[0])) - 1
        thr[i:i + batch] = np.partition(scores, kth, axis=0)[kth]
    return (site_vals @ W.T) >= thr[None, :]


def bary(W):
    """Barycentric (E, N, S) -> 2-D: energy bottom left, nature bottom right, society top."""
    return W[:, 1] + 0.5 * W[:, 2], W[:, 2] * np.sqrt(3) / 2


def run(cfg):
    processed = cfg["paths"]["processed"]
    cand = utils.read_tif(processed / "T2_candidate.tif")[0] == 1
    C = {}
    for name in cfg["criteria"]:
        a = utils.read_tif(processed / ("T3_" + name + ".tif"))[0].astype("float64")
        a[a == NODATA] = np.nan
        C[name] = a

    # blocks with the fixed within-block weights of the scenarios (DECISIONS.md section 4)
    E = 0.50 * C["C1_yield"] + 0.24 * C["C2_grid"] + 0.16 * C["C3_access"] + 0.10 * C["C8_ground"]
    N = (C["C4_protection"] + C["C5_biodiversity"] + C["C6_wildness"]) / 3
    S = C["C7_acceptance"]
    blocks = np.stack([E[cand], N[cand], S[cand]], axis=1)
    crit6 = np.stack([C[n][cand] for n in SIX], axis=1)

    rows = []
    for k in cfg["scenarios"]:
        ranks = utils.read_tif(processed / ("T4_sites_" + k + ".tif"))[0]
        table = pd.read_csv(cfg["paths"]["tables"] / ("T4_sites_" + k + ".csv")).set_index("rank")
        for rank in table.index:
            m = ranks == rank
            row = {"scenario": k, "rank": rank, "cells": int(m.sum()),
                   "winter_gwh": table.loc[rank, "winter_gwh"],
                   "national_interest": bool(table.loc[rank, "national_interest"]),
                   "E": np.nanmean(E[m]), "N": np.nanmean(N[m]), "S": np.nanmean(S[m])}
            for n in SIX:
                row[n] = np.nanmean(C[n][m])
            rows.append(row)
    sites = pd.DataFrame(rows)
    ni = sites["national_interest"].to_numpy()

    W3, W6 = lattice(3, 20), lattice(6, 10)
    pass3 = probe(blocks, sites[["E", "N", "S"]].to_numpy(), W3)
    pass6 = probe(crit6, sites[SIX].to_numpy(), W6)
    scen_w = {}
    for k, sc in cfg["scenarios"].items():
        w = sc["weights"]
        scen_w[k] = (w["C1_yield"] + w["C2_grid"] + w["C3_access"] + w["C8_ground"],
                     w["C4_protection"] + w["C5_biodiversity"] + w["C6_wildness"], w["C7_acceptance"])
    pass_sc = probe(blocks, sites[["E", "N", "S"]].to_numpy(), np.array(list(scen_w.values())))

    out = sites[["scenario", "rank", "cells", "winter_gwh", "national_interest", "E", "N", "S"]].copy()
    out["lattice_pass_share_blocks"] = pass3.mean(axis=1)
    for j, k in enumerate(scen_w):
        out["pass_at_" + k] = pass_sc[:, j]
    out.round(3).to_csv(cfg["paths"]["tables"] / "simplex_probe_sites.csv", index=False)

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    cmap, norm = plt.get_cmap("viridis"), Normalize(0, 1)
    fig = plt.figure(figsize=(7.0, 3.3))
    axes = [fig.add_axes([0.02, 0.16, 0.29, 0.66]), fig.add_axes([0.35, 0.16, 0.29, 0.66])]
    x, y = bary(W3)
    groups = [(True, "a  Sites \u2265 5 GWh winter\n(national interest), n = %d"),
              (False, "b  Other top-50 sites\n(< 5 GWh), n = %d")]
    for ax, (g, title) in zip(axes, groups):
        m = ni == g
        ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color="#555555", lw=0.6)
        ax.scatter(x, y, c=pass3[m].mean(axis=0), cmap=cmap, norm=norm, s=16, marker="s", linewidths=0)
        for k, w in scen_w.items():
            px, py = bary(np.array([w]))
            ax.scatter(px, py, s=80, facecolor="white", edgecolor="black", lw=0.9, zorder=4)
            ax.text(px[0], py[0], k, ha="center", va="center", fontsize=7, fontweight="bold", zorder=5)
        cen = (pass3[m][:, :, None] * W3[None]).sum((0, 1)) / pass3[m].sum()
        cx, cy = bary(cen[None])
        ax.scatter(cx, cy, marker="x", s=44, color="black", lw=1.0, zorder=6)
        ax.text(-0.02, -0.05, "Energy", ha="center", va="top")
        ax.text(1.02, -0.05, "Nature", ha="center", va="top")
        ax.text(0.5, np.sqrt(3) / 2 + 0.03, "Society", ha="center", va="bottom")
        ax.text(0.0, 1.13, title % m.sum(), transform=ax.transAxes, ha="left", va="bottom")
        ax.set_xlim(-0.12, 1.12)
        ax.set_ylim(-0.13, 0.94)
        ax.set_aspect("equal")
        ax.axis("off")
    cax = fig.add_axes([0.06, 0.085, 0.54, 0.025])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label("share of sites selected (score \u2265 P90 of the candidate area)", fontsize=7)
    fig.text(0.06, -0.03, "\u25cb A, B, C = scenario weights    \u00d7 = mean of the selecting weight vectors",
             fontsize=7, ha="left", va="top")
    axc = fig.add_axes([0.80, 0.26, 0.19, 0.56])
    yy = np.arange(len(SIX))[::-1]
    for g, col, off, lab in [(True, FOCAL, 0.13, "\u2265 5 GWh"), (False, OTHER, -0.13, "< 5 GWh")]:
        m = ni == g
        shift = (pass6[m][:, :, None] * W6[None]).sum((0, 1)) / pass6[m].sum() - 1 / 6
        axc.hlines(yy + off, 0, shift, color=col, lw=1.6)
        axc.scatter(shift, yy + off, color=col, s=16, zorder=3, label=lab)
    axc.axvline(0, color="#555555", lw=0.6)
    axc.set_yticks(yy)
    axc.set_yticklabels(LABELS)
    axc.set_xlabel("weight shift vs. uniform 1/6")
    axc.margins(x=0.15, y=0.06)
    axc.text(-0.9, 1.13, "c  Criteria the selecting\nweights lean on", transform=axc.transAxes,
             ha="left", va="bottom")
    axc.legend(loc="upper left", bbox_to_anchor=(-0.9, -0.22), ncol=2, fontsize=7, frameon=False)
    fig.savefig(cfg["paths"]["figures"] / "simplex_probe_national_interest.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("  sites selected at own scenario weights: %.0f %%"
          % (100 * np.mean([pass_sc[i, list(scen_w).index(k)] for i, k in enumerate(sites["scenario"])])))
