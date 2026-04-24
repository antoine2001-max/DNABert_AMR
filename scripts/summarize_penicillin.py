#!/usr/bin/env python3
"""
Summary statistics for the Penicillin AMR dataset.
"""

from pathlib import Path
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data_AMR" / "Penicillin_AMR_GBD_1000.csv"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    total = len(df)

    print(f"{'='*60}")
    print(f"  Penicillin AMR Dataset Summary  (n={total})")
    print(f"{'='*60}\n")

    # --- Organisms ---
    print("Organism distribution")
    print(f"  {'Organism':<35} {'Count':>6}  {'%':>6}")
    print(f"  {'-'*35}  {'-'*6}  {'-'*6}")
    org_counts = df["scientific_name"].value_counts()
    for organism, count in org_counts.items():
        pct = count / total * 100
        print(f"  {organism:<35} {count:>6}  {pct:>5.1f}%")

    # --- Resistant vs Susceptible (overall) ---
    print(f"\n{'Phenotype (overall)'}")
    print(f"  {'Phenotype':<15} {'Count':>6}  {'%':>6}")
    print(f"  {'-'*15}  {'-'*6}  {'-'*6}")
    pheno_counts = df["phenotype"].value_counts()
    for phenotype, count in pheno_counts.items():
        pct = count / total * 100
        print(f"  {phenotype:<15} {count:>6}  {pct:>5.1f}%")

    # --- Resistant vs Susceptible per organism ---
    print(f"\nPhenotype breakdown per organism")
    print(f"  {'Organism':<35} {'Resistant':>10}  {'Susceptible':>12}")
    print(f"  {'-'*35}  {'-'*10}  {'-'*12}")
    grouped = df.groupby("scientific_name")["phenotype"].value_counts().unstack(fill_value=0)
    for col in ("resistant", "susceptible"):
        if col not in grouped.columns:
            grouped[col] = 0
    grouped = grouped.reindex(org_counts.index)  # sort by organism frequency
    for organism, row in grouped.iterrows():
        org_total = row.sum()
        r_pct = row.get("resistant", 0) / org_total * 100
        s_pct = row.get("susceptible", 0) / org_total * 100
        print(
            f"  {organism:<35} "
            f"{row.get('resistant', 0):>4} ({r_pct:4.1f}%)  "
            f"{row.get('susceptible', 0):>5} ({s_pct:4.1f}%)"
        )

    print()


if __name__ == "__main__":
    main()
