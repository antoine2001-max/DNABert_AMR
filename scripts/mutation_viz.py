"""Visualize where mutations between a query genome and the reference are localized.

Intended to be imported from the `Part3 - Genome alignments` notebook:

    from scripts.mutation_viz import plot_mutation_localization

    fig, ax = plot_mutation_localization(
        delta_path="../data_AMR/alignments/GCA_039134645.1.delta",
        bin_size=5000,
    )
    fig.savefig("mutations.png", dpi=150)
"""

from __future__ import annotations

import subprocess
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SHOW_SNPS_COLS = [
    "P1", "SUB_REF", "SUB_QRY", "P2",
    "BUFF", "DIST", "LEN_R", "LEN_Q",
    "FRM_R", "FRM_Q", "TAG_R", "TAG_Q",
]

_TYPE_COLORS = {
    "substitution": "#1f77b4",  # blue
    "insertion":    "#2ca02c",  # green  (extra base in query, gap in ref)
    "deletion":     "#d62728",  # red    (missing base in query, gap in qry)
}


def load_snps_from_delta(delta_path: "str | Path") -> pd.DataFrame:
    """Run `show-snps -ClrTH` on a nucmer .delta file and return a DataFrame.

    Adds a `mutation_type` column with values
    {"substitution", "insertion", "deletion"}.
    """
    delta_path = Path(delta_path)
    if not delta_path.exists():
        raise FileNotFoundError(delta_path)

    out = subprocess.run(
        ["show-snps", "-ClrTH", str(delta_path)],
        capture_output=True, text=True, check=True,
    ).stdout

    snps = pd.read_csv(StringIO(out), sep="\t", names=_SHOW_SNPS_COLS)

    is_ins = snps["SUB_REF"] == "."   # gap on ref → insertion in query
    is_del = snps["SUB_QRY"] == "."   # gap on query → deletion in query
    snps["mutation_type"] = np.select(
        [is_ins, is_del],
        ["insertion", "deletion"],
        default="substitution",
    )
    return snps


def bin_mutations_per_window(
    delta_path: "str | Path",
    bin_size: int = 10000,
) -> pd.DataFrame:
    """Return per-window mutation counts along the reference.

    Each row is one `bin_size`-bp window covering [0, ref_length]:
        bin_start, bin_end, bin_center,
        substitution, insertion, deletion, total

    Counts are based on `P1` (reference position), as reported by `show-snps`.
    """
    delta_path = Path(delta_path)
    snps = load_snps_from_delta(delta_path)
    ref_len = _ref_length_from_delta(delta_path)

    edges = np.arange(0, ref_len + bin_size, bin_size)
    starts = edges[:-1]
    ends = np.minimum(edges[1:], ref_len)

    df = pd.DataFrame({
        "bin_start": starts,
        "bin_end": ends,
        "bin_center": (starts + ends) / 2,
    })
    for mtype in ("substitution", "insertion", "deletion"):
        positions = snps.loc[snps["mutation_type"] == mtype, "P1"].to_numpy()
        df[mtype], _ = np.histogram(positions, bins=edges)
    df["total"] = df[["substitution", "insertion", "deletion"]].sum(axis=1)
    return df


def _ref_length_from_delta(delta_path: Path) -> int:
    """Read the reference-contig length from the first `>` header in a delta file."""
    with delta_path.open() as fh:
        for line in fh:
            if line.startswith(">"):
                # Format: >REF_TAG QRY_TAG REF_LEN QRY_LEN
                parts = line.strip().split()
                return int(parts[2])
    raise ValueError(f"No '>' contig header found in {delta_path}")


def plot_mutation_localization(
    delta_path: "str | Path",
    bin_size: int = 5000,
    ax: "plt.Axes | None" = None,
    figsize: tuple[float, float] = (14, 4),
    title: "str | None" = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot a stacked histogram of mutations along the reference genome.

    X-axis = reference position (Mb).
    Y-axis = number of mutations per `bin_size`-bp window.
    Bars are stacked and colored by mutation type
    (substitution / insertion / deletion).

    Parameters
    ----------
    delta_path
        Path to a nucmer `.delta` file.
    bin_size
        Window size in bp. Default 5000 (5 kb).
    ax
        Optional matplotlib Axes. If None, a new figure is created.
    figsize
        Figure size when `ax` is None.
    title
        Optional plot title. Defaults to the delta filename.
    """
    if delta_path is None or (isinstance(delta_path, float) and pd.isna(delta_path)):
        raise ValueError(
            "delta_path is None/NaN — the alignment row has no delta file. "
            "This usually means the row's status is 'failed'; filter on status=='ok' "
            "and check the 'error' column."
        )
    delta_path = Path(delta_path)
    if not delta_path.exists():
        raise FileNotFoundError(f"Delta file does not exist: {delta_path}")
    snps = load_snps_from_delta(delta_path)
    ref_len = _ref_length_from_delta(delta_path)

    # Build bins covering [0, ref_len].
    edges = np.arange(0, ref_len + bin_size, bin_size)
    centers = (edges[:-1] + edges[1:]) / 2

    # Per-type histograms over the reference position.
    counts_by_type: dict[str, np.ndarray] = {}
    for mtype in ("substitution", "insertion", "deletion"):
        positions = snps.loc[snps["mutation_type"] == mtype, "P1"].to_numpy()
        counts, _ = np.histogram(positions, bins=edges)
        counts_by_type[mtype] = counts

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    # Stacked bars: substitutions on the bottom, then insertions, then deletions.
    bottom = np.zeros_like(centers, dtype=float)
    width = bin_size
    for mtype in ("substitution", "insertion", "deletion"):
        counts = counts_by_type[mtype]
        ax.bar(
            centers, counts,
            width=width, bottom=bottom,
            color=_TYPE_COLORS[mtype],
            edgecolor="none",
            label=f"{mtype} (n={int(counts.sum())})",
            align="center",
        )
        bottom += counts

    ax.set_xlim(0, ref_len)
    ax.set_xlabel("Reference position (Mb)")
    ax.set_ylabel(f"Mutations per {bin_size:,} bp")
    ax.set_title(title or f"Mutation localization — {delta_path.name}")

    # Pretty x-tick labels in Mb.
    xticks = ax.get_xticks()
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{x / 1e6:.2f}" for x in xticks])
    ax.set_xlim(0, ref_len)  # set_xticks can widen the limits — clamp again.

    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    return fig, ax
