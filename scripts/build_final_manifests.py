#!/usr/bin/env python3
"""Apply final quality filters and build speaker-disjoint training and validation manifests."""
import json
from pathlib import Path
import pandas as pd

from paths import DATA_DIR

def load_jsonl(p):
    return pd.DataFrame([json.loads(l) for l in open(p)])

def main():
    s_df = load_jsonl(str(DATA_DIR / "raw/sartify_manifest_snr.jsonl"))
    c_df = load_jsonl(str(DATA_DIR / "raw/cv27_manifest_snr.jsonl"))

    # Restore declared male_masculine for the two borderline-F0 CV speakers (166.0 Hz & 174.6 Hz)
    c_df.loc[c_df["speaker_id"].isin(["cv27_spk_0006", "cv27_spk_0008"]), "gender"] = "male"

    # Filter post-trim non-zero SNR >= 16.0 dB
    dropped_wavs = []
    for df, min_clips in [(s_df, 2), (c_df, 5)]:
        bad_snr = df[df["snr_proxy_db"] < 16.0]["audio_path"].tolist()
        dropped_wavs.extend(bad_snr)

    s_df = s_df[s_df["snr_proxy_db"] >= 16.0].copy()
    c_df = c_df[c_df["snr_proxy_db"] >= 16.0].copy()

    # Re-enforce multi-clip + 3-7s ref per speaker
    def enforce_spk(df, min_clips):
        g = df.groupby("speaker_id").agg(
            n=("id", "count"),
            has_ref=("dur_s", lambda s: ((s >= 3.0) & (s <= 7.0)).any()),
        )
        ok = set(g[(g["n"] >= min_clips) & (g["has_ref"])].index)
        dropped_wavs.extend(df[~df["speaker_id"].isin(ok)]["audio_path"].tolist())
        return df[df["speaker_id"].isin(ok)].copy()

    s_df = enforce_spk(s_df, 2)
    c_df = enforce_spk(c_df, 5)

    for wp in set(dropped_wavs):
        Path(wp).unlink(missing_ok=True)

    # Select held-out val speakers: 2M + 2F from Sartify, 2M + 2F from CV 27.0 (zero overlap with train)
    def pick_val_speakers(df, min_c, max_c, n_each=2):
        g = df.groupby(["speaker_id", "gender", "source"]).agg(n=("id", "count"), hrs=("dur_s", lambda s: s.sum()/3600)).reset_index()
        chosen = []
        for gen in ["male", "female"]:
            cand = g[(g["gender"] == gen) & (g["n"] >= min_c) & (g["n"] <= max_c)].sort_values("n", ascending=False)
            # Prefer diversity across sources if available
            picked = []
            for src in cand["source"].unique():
                sub = cand[cand["source"] == src]
                if len(sub) > 0 and len(picked) < n_each:
                    picked.append(sub.iloc[0]["speaker_id"])
            for spk in cand["speaker_id"]:
                if spk not in picked and len(picked) < n_each:
                    picked.append(spk)
            chosen.extend(picked)
        return set(chosen)

    val_s = pick_val_speakers(s_df, 10, 40, n_each=2)
    val_c = pick_val_speakers(c_df, 20, 120, n_each=2)
    val_spks = val_s | val_c

    all_df = pd.concat([s_df, c_df], ignore_index=True)

    # Verify all WAVs exist and no digits remain
    missing = sum(not Path(p).exists() for p in all_df["audio_path"])
    digits = int(all_df["text"].str.contains(r"\d").sum())
    assert missing == 0, f"Missing {missing} WAVs!"
    assert digits == 0, f"Found {digits} texts with digits!"

    val_df = all_df[all_df["speaker_id"].isin(val_spks)].reset_index(drop=True)
    train_df = all_df[~all_df["speaker_id"].isin(val_spks)].reset_index(drop=True)

    assert len(set(train_df["speaker_id"]) & set(val_df["speaker_id"])) == 0, "Speaker overlap!"

    schema_cols = ["id", "audio_path", "text", "speaker_id", "gender", "source", "snr_proxy_db"]
    for name, df in [("train", train_df), ("val", val_df)]:
        out_p = (DATA_DIR / f"{name}.jsonl")
        with open(out_p, "w") as f:
            for r in df[schema_cols].to_dict("records"):
                r["snr_proxy_db"] = round(float(r["snr_proxy_db"]), 2)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("================ FINAL DATASET SUMMARY ================")
    for label, df in [("SARTIFY (all kept)", s_df), ("CV27 (all kept)", c_df), ("TRAIN", train_df), ("VAL", val_df), ("TOTAL", all_df)]:
        hrs = df["dur_s"].sum() / 3600
        m_c = (df["gender"] == "male").sum()
        f_c = (df["gender"] == "female").sum()
        m_h = df.loc[df["gender"] == "male", "dur_s"].sum() / 3600
        f_h = df.loc[df["gender"] == "female", "dur_s"].sum() / 3600
        m_s = df.loc[df["gender"] == "male", "speaker_id"].nunique()
        f_s = df.loc[df["gender"] == "female", "speaker_id"].nunique()
        print(f"{label:20s}: {len(df):5d} clips | {hrs:5.2f}h | {df['speaker_id'].nunique():3d} spk | M: {m_c} ({m_h:.2f}h, {m_s} spk) | F: {f_c} ({f_h:.2f}h, {f_s} spk) | med SNR={df['snr_proxy_db'].median():.1f} dB")

    print("\n--- CV 27.0 by source ---")
    for src, g in c_df.groupby("source"):
        print(f"  {src}: {len(g)} clips, {g['dur_s'].sum()/3600:.2f}h, {g['speaker_id'].nunique()} spk, med SNR={g['snr_proxy_db'].median():.1f} dB")

    print("\n--- Held-out VAL speakers ---")
    vg = val_df.groupby(["speaker_id", "gender", "source"]).agg(clips=("id","count"), hrs=("dur_s", lambda s: round(s.sum()/3600, 3)), med_snr=("snr_proxy_db", "median")).reset_index()
    print(vg.to_string(index=False))

    print("\n--- 3 Representative Cleaned CV sw-baratz WAV Samples ---")
    baratz = train_df[(train_df["source"] == "cv_sw_baratz") & (train_df["dur_s"] >= 4.0) & (train_df["dur_s"] <= 6.5) & (train_df["snr_proxy_db"] >= 28.0)]
    samples = []
    # Pick 1 from top female spk, 1 from top male spk, 1 from a 3rd speaker
    seen_spk = set()
    for gen in ["female", "male", "female"]:
        sub = baratz[(baratz["gender"] == gen) & (~baratz["speaker_id"].isin(seen_spk))]
        if len(sub) == 0:
            sub = baratz[~baratz["speaker_id"].isin(seen_spk)]
        if len(sub) > 0:
            row = sub.iloc[0]
            seen_spk.add(row["speaker_id"])
            samples.append(row)
    for r in samples:
        print(f"  {r['audio_path']} | {r['gender']} | {r['speaker_id']} | {r['dur_s']}s | SNR={r['snr_proxy_db']}dB | text={r['text']!r}")

if __name__ == "__main__":
    main()
