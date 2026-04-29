"""Download NCBI assemblies and align them against a reference with MUMmer (nucmer).

Intended to be imported from the `Part3 - Genome alignments` notebook:

    from scripts.genome_alignment import align_accessions_to_reference

    deltas = align_accessions_to_reference(
        df_erythromycin["asm_acc"].head(10),
        reference_fasta="data_AMR/ref_genome_Staph.Aur/data/GCA_000013425.1/"
                        "GCA_000013425.1_ASM1342v1_genomic.fa",
        out_dir="data_AMR/alignments",
    )
"""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Iterable

import pandas as pd


def _require_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(
            f"`{name}` not found on PATH. Install it before calling this function "
            f"(NCBI 'datasets' CLI and MUMmer's 'nucmer' are required)."
        )


def _find_genomic_fasta(folder: Path) -> Path | None:
    """Return the first `*_genomic.fna` / `*_genomic.fa` under `folder`, or None."""
    if not folder.exists():
        return None
    for pattern in ("*_genomic.fna", "*_genomic.fa"):
        hits = list(folder.rglob(pattern))
        if hits:
            return hits[0]
    return None


def _download_assembly(accession: str, dest_dir: Path) -> Path:
    """Download one GCA/GCF assembly via the `datasets` CLI and return its FASTA path.

    If `<dest_dir>/<accession>` already exists and contains a `*_genomic.fna`,
    the download is skipped and the cached FASTA is returned.

    Layout produced by `datasets download genome accession`:
        <dest_dir>/<accession>/ncbi_dataset/data/<accession>/*_genomic.fna
    """
    accession_dir = dest_dir / accession

    # Reuse a previously downloaded genome folder if it has a FASTA inside.
    if accession_dir.exists():
        cached = _find_genomic_fasta(accession_dir)
        if cached is not None:
            print(f"[skip] {accession}: reusing cached genome at {cached}")
            return cached
        # Folder exists but no FASTA (e.g. a previous run was interrupted).
        # Fall through and re-download into the same folder.
        print(f"[warn] {accession}: folder exists but no FASTA found — re-downloading")

    accession_dir.mkdir(parents=True, exist_ok=True)

    zip_path = accession_dir / f"{accession}.zip"
    proc = subprocess.run(
        [
            "datasets", "download", "genome", "accession", accession,
            "--include", "genome",
            "--filename", str(zip_path),
        ],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"`datasets download` failed for {accession} "
            f"(exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    if not zip_path.exists():
        raise FileNotFoundError(
            f"`datasets` reported success but no zip at {zip_path}. "
            f"stdout: {proc.stdout.strip()[:300]}"
        )
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(accession_dir)
    zip_path.unlink(missing_ok=True)

    fasta = _find_genomic_fasta(accession_dir)
    if fasta is None:
        raise FileNotFoundError(
            f"No *_genomic.fna found after downloading {accession} into {accession_dir}"
        )
    return fasta


def _run_nucmer(reference_fasta: Path, query_fasta: Path, out_prefix: Path) -> Path:
    """Run nucmer and return the path to the resulting .delta file."""
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["nucmer", "--prefix", str(out_prefix), str(reference_fasta), str(query_fasta)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"`nucmer` failed (exit {proc.returncode}) for ref={reference_fasta} "
            f"query={query_fasta}: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    # nucmer literally appends ".delta" to the --prefix string. Don't use
    # Path.with_suffix here — for accessions like "GCA_039134645.1" it would
    # treat ".1" as the existing suffix and produce the wrong filename.
    delta = Path(f"{out_prefix}.delta")
    if not delta.exists():
        raise FileNotFoundError(
            f"nucmer did not produce {delta}. stderr: {proc.stderr.strip()[:300]}"
        )
    return delta


def align_accessions_to_reference(
    accessions: "pd.Series | Iterable[str]",
    reference_fasta: "str | Path",
    out_dir: "str | Path" = "data_AMR/alignments",
    download_dir: "str | Path | None" = None,
) -> pd.DataFrame:
    """Download each genome in `accessions` and align it to `reference_fasta` with nucmer.

    Parameters
    ----------
    accessions
        Pandas Series (or any iterable) of NCBI assembly accessions, e.g. `GCA_039134645.1`.
    reference_fasta
        Path to the reference genome FASTA.
    out_dir
        Directory where per-query `.delta` files are written.
    download_dir
        Where to cache downloaded assemblies. Defaults to `<out_dir>/genomes`.

    Returns
    -------
    pandas.DataFrame with columns: `accession`, `query_fasta`, `delta`, `status`, `error`.
    """
    _require_tool("datasets")
    _require_tool("nucmer")

    reference_fasta = Path(reference_fasta).resolve()
    if not reference_fasta.exists():
        raise FileNotFoundError(f"Reference FASTA not found: {reference_fasta}")

    out_dir = Path(out_dir)
    download_dir = Path(download_dir) if download_dir else out_dir / "genomes"
    out_dir.mkdir(parents=True, exist_ok=True)
    download_dir.mkdir(parents=True, exist_ok=True)

    # Accept a pandas Series, list, or any iterable; drop NaNs and duplicates while
    # preserving order.
    if isinstance(accessions, pd.Series):
        acc_list = accessions.dropna().astype(str).drop_duplicates().tolist()
    else:
        seen, acc_list = set(), []
        for a in accessions:
            if a is None or (isinstance(a, float) and pd.isna(a)):
                continue
            a = str(a)
            if a not in seen:
                seen.add(a)
                acc_list.append(a)

    rows = []
    for acc in acc_list:
        row = {"accession": acc, "query_fasta": None, "delta": None,
               "status": "ok", "error": None}
        try:
            query_fasta = _download_assembly(acc, download_dir)
            delta = _run_nucmer(
                reference_fasta=reference_fasta,
                query_fasta=query_fasta,
                out_prefix=out_dir / acc,
            )
            row["query_fasta"] = str(query_fasta)
            row["delta"] = str(delta)
        except (subprocess.CalledProcessError, FileNotFoundError,
                zipfile.BadZipFile, RuntimeError) as e:
            row["status"] = "failed"
            row["error"] = str(e)
        rows.append(row)

    return pd.DataFrame(rows)
