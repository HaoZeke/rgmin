#!/usr/bin/env python3
"""Render the Ruhi-theme diagnostic figure for rgmin::laplace_quad from
measured TSV output of `cargo run --release --example tutorial_laplace_quad`."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Ruhi light palette (high contrast, colorblind-safe)
PALETTE = {
    "lap": "#7a6f66",
    "det": "#1b6ca8",
    "psis": "#c25e1a",
    "bridge": "#2b7a5b",
    "dyn": "#7b2d8e",
    "khat": "#c0392b",
    "grid": "#e2ddd5",
    "ink": "#221f1c",
}

LABELS = {
    "gamma_4_1": "1D Gamma\n(skewed)",
    "half_gaussian": "1D Half-\nNormal",
    "banana_2d": "2D Banana\n(curved)",
    "corr_gauss_3d": "3D Corr.\nGaussian",
}


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: plot_laplace_quad_tiers.py <benchmark.tsv> <out_dir>")
    tsv_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    with tsv_path.open(newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))

    names = [LABELS.get(r["target"], r["target"]) for r in rows]
    x = np.arange(len(rows))
    eps = 1e-12
    err_lap = [max(abs(float(r["lnZ_lap"]) - float(r["lnZ_exact"])), eps) for r in rows]
    err_det = [max(abs(float(r["lnZ_det"]) - float(r["lnZ_exact"])), eps) for r in rows]
    err_psis = [max(abs(float(r["lnZ_psis"]) - float(r["lnZ_exact"])), eps) for r in rows]
    err_br = [max(abs(float(r["lnZ_bridge"]) - float(r["lnZ_exact"])), eps) for r in rows]
    k_hats = [float(r["k_hat"]) for r in rows]
    tiers = [r["tier"] for r in rows]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "axes.facecolor": "#fbf9f5",
            "figure.facecolor": "#ffffff",
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.55, 1.0]}, dpi=150
    )

    w = 0.19
    ax1.bar(x - 1.5 * w, err_lap, w, label="Plain Laplace", color=PALETTE["lap"])
    ax1.bar(x - 0.5 * w, err_det, w, label="Tier 1: Split-Laplace / INLA CCD", color=PALETTE["det"])
    ax1.bar(x + 0.5 * w, err_psis, w, label="Tier 2: Student-t PSIS", color=PALETTE["psis"])
    ax1.bar(x + 1.5 * w, err_br, w, label="Tier 3: Slice MCMC + Bridge", color=PALETTE["bridge"])
    ax1.set_yscale("log")
    ax1.set_ylim(1e-12, 80.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.8)
    ax1.set_ylabel(r"$|\ln \hat{Z} - \ln Z_{\mathrm{exact}}|$")
    ax1.set_title("(a) Log-evidence error across tiers (1D–3D)")
    ax1.grid(axis="y", color=PALETTE["grid"], linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for xi, e_det in zip(x, err_det):
        if e_det <= 1e-11:
            ax1.scatter([xi - 0.5 * w], [2.5e-12], marker="v", s=34, color=PALETTE["det"], zorder=5)
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor=PALETTE["grid"], fontsize=8.0, loc="upper center", ncol=2)

    bar_colors = [
        PALETTE["khat"] if k > 0.7 else (PALETTE["psis"] if k > 0.5 else PALETTE["bridge"])
        for k in k_hats
    ]
    bars = ax2.bar(x, k_hats, 0.52, color=bar_colors)
    ax2.axhline(0.7, color=PALETTE["khat"], linestyle="--", linewidth=1.2, label=r"PSIS cutoff $\hat{k} = 0.7$")
    ax2.axhline(0.5, color=PALETTE["psis"], linestyle=":", linewidth=1.0, label=r"Good tail $\hat{k} = 0.5$")
    for bar, k, t in zip(bars, k_hats, tiers):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(k, 0.0) + 0.05,
            f"{k:.2f}\n[{t}]",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=PALETTE["ink"],
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.8)
    ax2.set_ylabel(r"Pareto tail shape $\hat{k}$ (Vehtari 2024)")
    ax2.set_ylim(min(0.0, min(k_hats) - 0.14), max(1.12, max(k_hats) + 0.36))
    ax2.set_title(r"(b) Self-diagnosing PSIS $\hat{k}$ & selected tier")
    ax2.grid(axis="y", color=PALETTE["grid"], linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="#ffffff", edgecolor=PALETTE["grid"], fontsize=8.5, loc="upper left")

    fig.tight_layout()
    png_path = out_dir / "laplace-quad-tiers.png"
    svg_path = out_dir / "laplace-quad-tiers.svg"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    print(f"wrote {png_path} and {svg_path}")


if __name__ == "__main__":
    main()
