#!/usr/bin/env python3
"""Audit raw Sartify audio and legacy Common Voice 22.0 metadata when available."""
import io, re, unicodedata
from collections import Counter
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

from paths import DATA_DIR

def snr_proxy_db(x: np.ndarray, sr: int) -> float:
    # 20ms frames, 10ms hop; compare 90th percentile RMS (speech) vs 10th percentile RMS (noise floor)
    win = max(1, int(0.02 * sr))
    hop = max(1, int(0.01 * sr))
    if len(x) < win:
        return 0.0
    n = 1 + (len(x) - win) // hop
    # vectorized framing
    idx = np.arange(win)[None, :] + np.arange(n)[:, None] * hop
    frames = x[idx]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    p90 = np.percentile(rms, 90)
    p10 = np.percentile(rms, 10)
    if p90 <= 1e-7:
        return 0.0
    return float(20.0 * np.log10((p90 + 1e-9) / (p10 + 1e-9)))

def main():
    print("================ SARTIFY AUDIT ================")
    pfiles = sorted((DATA_DIR / "raw/sartify/data").glob("*.parquet"))
    tables = [pq.read_table(p) for p in pfiles]
    print("Parquet columns:", tables[0].column_names)
    df_s = pd.concat([t.to_pandas() for t in tables], ignore_index=True)
    print("Total rows:", len(df_s))
    print("Sample row keys & non-audio fields:")
    for c in df_s.columns:
        if c != "audio":
            print(f"  {c}: sample={repr(df_s[c].iloc[0])}, nulls={df_s[c].isna().sum()}")

    # Find text column
    text_col = next(c for c in df_s.columns if c in ("transcription", "sentence", "text", "transcript"))
    srs = Counter()
    durs = []
    snrs = []
    clipped = 0
    empty_text = 0
    has_digits = 0
    chars = Counter()
    digit_examples = []

    for i, row in df_s.iterrows():
        a = row["audio"]
        b = a["bytes"] if isinstance(a, dict) else a
        x, sr = sf.read(io.BytesIO(b), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        srs[sr] += 1
        durs.append(len(x) / sr)
        if np.mean(np.abs(x) >= 0.999) > 0.001:
            clipped += 1
        snrs.append(snr_proxy_db(x, sr))
        txt = str(row[text_col]) if pd.notna(row[text_col]) else ""
        txt_norm = unicodedata.normalize("NFC", txt).strip()
        if not txt_norm:
            empty_text += 1
        if re.search(r"\d", txt_norm):
            has_digits += 1
            if len(digit_examples) < 5:
                digit_examples.append(txt_norm)
        chars.update(txt_norm)

    durs = np.array(durs)
    snrs = np.array(snrs)
    print(f"Sample rates: {dict(srs)}")
    print(f"Total hours: {durs.sum()/3600:.2f}h | dur min={durs.min():.2f}s p5={np.percentile(durs,5):.2f}s med={np.median(durs):.2f}s p95={np.percentile(durs,95):.2f}s max={durs.max():.2f}s")
    print(f"Dur in [1.5, 15.0]s: {np.sum((durs>=1.5)&(durs<=15.0))} / {len(durs)}")
    print(f"Clipped (>0.1% samples >=0.999): {clipped}")
    print(f"SNR dB: p10={np.percentile(snrs,10):.1f} p25={np.percentile(snrs,25):.1f} med={np.median(snrs):.1f} p75={np.percentile(snrs,75):.1f} p90={np.percentile(snrs,90):.1f}")
    print(f"SNR >= 16 dB: {np.sum(snrs>=16.0)} | >= 20 dB: {np.sum(snrs>=20.0)}")
    print(f"Empty text: {empty_text} | Has digits: {has_digits} | Digit examples: {digit_examples}")
    unusual = {c: n for c, n in chars.items() if not re.match(r"[A-Za-z0-9 .,?!'\-]", c)}
    print(f"Non-ASCII/unusual chars: {unusual}")
    # Kept preview
    keep_mask = (durs >= 1.5) & (durs <= 15.0) & (snrs >= 16.0)
    print(f"Preview kept (dur 1.5-15s & snr>=16dB): {keep_mask.sum()} clips, {durs[keep_mask].sum()/3600:.2f}h")

    print("\n================ COMMON VOICE 22.0 SW AUDIT ================")
    cv_dir = (DATA_DIR / "raw/cv22/transcript/sw")
    if cv_dir.is_dir():
        durs_tsv = pd.read_csv(cv_dir / "clip_durations.tsv", sep="\t")
        dur_map = dict(zip(durs_tsv["clip"], durs_tsv["duration[ms]"] / 1000.0))

        for split in ["train", "dev", "test", "validated"]:
            df = pd.read_csv(cv_dir / f"{split}.tsv", sep="\t", low_memory=False)
            df["dur_s"] = df["path"].map(dur_map).fillna(0.0)
            print(f"\n--- {split}.tsv: {len(df)} rows, {df['dur_s'].sum()/3600:.2f}h, {df['client_id'].nunique()} speakers ---")
            if split == "validated":
                print("Columns:", list(df.columns))
            vc_var = df["variant"].fillna("<NA>").value_counts()
            print("variant counts:", vc_var.head(10).to_dict())
            vc_acc = df["accents"].fillna("<NA>").value_counts() if "accents" in df.columns else {}
            if len(vc_acc):
                print("accents top 10:", vc_acc.head(10).to_dict())

        # Detailed check on train + dev + test vs validated for Tanzanian variants
        dfs = {}
        for split in ["train", "dev", "test", "validated"]:
            d = pd.read_csv(cv_dir / f"{split}.tsv", sep="\t", low_memory=False)
            d["dur_s"] = d["path"].map(dur_map).fillna(0.0)
            d["split"] = split
            dfs[split] = d

        tdt_paths = set(dfs["train"]["path"]) | set(dfs["dev"]["path"]) | set(dfs["test"]["path"])
        val = dfs["validated"]
        val["in_tdt"] = val["path"].isin(tdt_paths)
        print("\n--- Validated breakdown by variant & whether in train/dev/test ---")
        for v, g in val.groupby(val["variant"].fillna("<NA>")):
            in_t = g[g["in_tdt"]]
            not_t = g[~g["in_tdt"]]
            print(f"  variant={v!r}: total={len(g)} ({g['dur_s'].sum()/3600:.2f}h, {g['client_id'].nunique()} spk) | in_train/dev/test={len(in_t)} ({in_t['dur_s'].sum()/3600:.2f}h, {in_t['client_id'].nunique()} spk) | extra_in_validated={len(not_t)} ({not_t['dur_s'].sum()/3600:.2f}h)")

        # Check gender and speaker counts for TZ variants in train+dev+test
        tdt = pd.concat([dfs["train"], dfs["dev"], dfs["test"]], ignore_index=True)
        tz_mask = tdt["variant"].fillna("").str.contains("Bara ya Tanzania|Sanifu|baratz|sanifu", case=False)
        tz_tdt = tdt[tz_mask]
        print(f"\n--- TZ variants in train+dev+test: {len(tz_tdt)} clips, {tz_tdt['dur_s'].sum()/3600:.2f}h, {tz_tdt['client_id'].nunique()} spk ---")
        print("Gender counts (raw):", tz_tdt["gender"].fillna("<NA>").value_counts().to_dict())
        print("down_votes==0:", (tz_tdt["down_votes"] == 0).sum())
        tz_clean_meta = tz_tdt[(tz_tdt["down_votes"] == 0) & (tz_tdt["dur_s"] >= 1.5) & (tz_tdt["dur_s"] <= 15.0)]
        spk_counts = tz_clean_meta.groupby("client_id").size()
        spk_ge5 = spk_counts[spk_counts >= 5].index
        tz_ge5 = tz_clean_meta[tz_clean_meta["client_id"].isin(spk_ge5)]
        print(f"After down_votes==0, dur 1.5-15s, >=5 clips/spk: {len(tz_ge5)} clips, {tz_ge5['dur_s'].sum()/3600:.2f}h, {tz_ge5['client_id'].nunique()} spk")
        print("Gender counts (filtered):", tz_ge5["gender"].fillna("<NA>").value_counts().to_dict())
        print("Has digits in filtered:", tz_ge5["sentence"].fillna("").str.contains(r"\d").sum())
    else:
        print("Skipped: legacy Common Voice 22.0 metadata not found.")

    cv27 = DATA_DIR / "raw/cv27_tz_candidates.parquet"
    if cv27.is_file():
        print()
        print("================ COMMON VOICE 27.0 SW CANDIDATES ================")
        candidates = pd.read_parquet(cv27)
        for variant, group in candidates.groupby("variant"):
            print(f"{variant}: {len(group)} clips, {group['dur_s'].sum()/3600:.2f}h, "
                  f"{group['client_id'].nunique()} speakers")


if __name__ == "__main__":
    main()
