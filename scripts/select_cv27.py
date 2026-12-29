#!/usr/bin/env python3
"""Select Common Voice 27.0 Tanzanian and standard Swahili candidates.

This utility restores the metadata-selection step that was originally run
interactively. It uses the filters visible in the retained candidate metadata;
the original interactive code was not saved, so counts may differ slightly.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_DIR

CV_CORPUS = Path("raw/cv27/cv-corpus-27.0-2026-09-11/sw")
VARIANTS = ["Kiswahili cha Bara ya Tanzania", "Kiswahili Sanifu (EA)"]


def select_candidates(corpus: Path, durations_path: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(corpus / "validated.tsv", sep="\t", low_memory=False, quoting=3)
    durations_path = durations_path or next(
        (p for p in [corpus / "clip_durations.tsv", DATA_DIR / "raw/cv27/clip_durations.tsv"] if p.is_file()),
        None,
    )
    if durations_path is None:
        raise FileNotFoundError("clip_durations.tsv not found; pass --durations")
    durations = pd.read_csv(durations_path, sep="\t")
    duration_map = dict(zip(durations["clip"], durations["duration[ms]"] / 1000.0))
    df["dur_s"] = df["path"].map(duration_map)
    text = df["sentence"].fillna("").astype(str)
    mask = (
        df["variant"].isin(VARIANTS)
        & (df["down_votes"] == 0)
        & (df["up_votes"] >= 2)
        & df["dur_s"].between(1.5, 15.0)
        & df["client_id"].notna()
        & (text.str.strip().str.len() >= 2)
        & ~text.map(lambda t: bool(re.search(r"\d", t)))
    )
    df = df[mask].drop_duplicates("path").copy()
    counts = df["client_id"].value_counts()
    df = df[df["client_id"].isin(counts[counts >= 5].index)].reset_index(drop=True)
    return df


def save_candidates(df: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output, index=False)
    listing = output.parent / "cv27_tz_files.txt"
    with listing.open("w", encoding="utf-8") as f:
        for name in df["path"]:
            f.write(f"cv-corpus-27.0-2026-09-11/sw/clips/{name}\n")
    print(f"Selected {len(df):,} clips, {df['dur_s'].sum() / 3600:.2f} h, "
          f"{df['client_id'].nunique()} speakers -> {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DATA_DIR / CV_CORPUS,
                        help="Extracted Common Voice sw directory containing validated.tsv")
    parser.add_argument("--durations", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "raw/cv27_tz_candidates.parquet")
    args = parser.parse_args()
    save_candidates(select_candidates(args.corpus, args.durations), args.output)


if __name__ == "__main__":
    main()
