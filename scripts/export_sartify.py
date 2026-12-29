#!/usr/bin/env python3
"""Cluster Sartify speaker embeddings, estimate gender from pitch, and export cleaned 24 kHz WAVs."""
import io, json, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.cluster import AgglomerativeClustering

from paths import DATA_DIR

TARGET_SR = 24000
PAD_S = 0.15

def trim_and_resample(x: np.ndarray, sr: int) -> np.ndarray:
    # Trim leading/trailing silence (< -40 dB relative to peak) leaving 150ms padding
    peak = float(np.max(np.abs(x)))
    if peak > 1e-6:
        thr = peak * 0.01  # -40 dB
        win = max(1, int(0.02 * sr))
        hop = max(1, int(0.01 * sr))
        if len(x) >= win:
            n = 1 + (len(x) - win) // hop
            idx = np.arange(win)[None, :] + np.arange(n)[:, None] * hop
            rms = np.sqrt(np.mean(x[idx].astype(np.float64) ** 2, axis=1))
            active = np.where(rms > thr)[0]
            if len(active) > 0:
                start = max(0, int(active[0] * hop - PAD_S * sr))
                end = min(len(x), int(active[-1] * hop + win + PAD_S * sr))
                x = x[start:end]
    # Resample to 24 kHz (16000 -> 24000 is exact 3/2)
    if sr != TARGET_SR:
        g = np.gcd(sr, TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, sr // g).astype(np.float32)
    # Peak normalize to -1 dB (0.891) if peak > 0
    peak = float(np.max(np.abs(x)))
    if peak > 1e-6:
        x = (x * (0.89125 / peak)).astype(np.float32)
    return x

def main():
    t0 = time.time()
    audit = pd.read_parquet(str(DATA_DIR / "raw/sartify_audit.parquet"))
    E = np.load(str(DATA_DIR / "raw/sartify_embs.npy"))
    dist = np.clip(1.0 - (E @ E.T), 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)

    cl = AgglomerativeClustering(n_clusters=None, distance_threshold=0.45, metric="precomputed", linkage="average")
    audit["cluster"] = cl.fit_predict(dist)

    g = audit.groupby("cluster").agg(
        clips=("dur_s", "count"),
        f0_med=("f0_hz", "median"),
        f0_iqr=("f0_hz", lambda s: s.quantile(0.75) - s.quantile(0.25)),
        has_ref=("dur_s", lambda s: ((s >= 3.0) & (s <= 7.0)).any()),
    ).reset_index()

    # Keep pure multi-clip speakers: >=2 clips, has 3-7s ref clip, valid F0, F0 IQR <= 40 Hz
    good = g[(g["clips"] >= 2) & (g["has_ref"]) & (g["f0_med"].notna()) & (g["f0_iqr"].fillna(0) <= 40.0)].copy()
    good = good.sort_values("clips", ascending=False).reset_index(drop=True)
    good["speaker_id"] = [f"sartify_spk_{i+1:04d}" for i in range(len(good))]
    good["gender"] = np.where(good["f0_med"] < 165.0, "male", "female")

    spk_map = dict(zip(good["cluster"], good["speaker_id"]))
    gen_map = dict(zip(good["cluster"], good["gender"]))

    kept = audit[audit["cluster"].isin(spk_map)].copy()
    kept["speaker_id"] = kept["cluster"].map(spk_map)
    kept["gender"] = kept["cluster"].map(gen_map)

    # Load raw parquet audio
    pfiles = sorted((DATA_DIR / "raw/sartify/data").glob("*.parquet"))
    raw_df = pd.concat([pq.read_table(p, columns=["audio"]).to_pandas() for p in pfiles], ignore_index=True)

    wav_dir = (DATA_DIR / "wavs/sartify")
    wav_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    dropped_post_trim = 0
    for idx, row in kept.iterrows():
        a = raw_df.iloc[int(row["row_idx"])]["audio"]
        b = a["bytes"] if isinstance(a, dict) else a
        x, sr = sf.read(io.BytesIO(b), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        x24 = trim_and_resample(x, sr)
        dur24 = len(x24) / TARGET_SR
        if dur24 < 1.5 or dur24 > 15.0:
            dropped_post_trim += 1
            continue
        utt_id = f"sartify_{row['record_id']}"
        wav_path = wav_dir / f"{utt_id}.wav"
        sf.write(str(wav_path), x24, TARGET_SR, subtype="PCM_16")
        manifest_rows.append({
            "id": utt_id,
            "audio_path": str(wav_path),
            "text": row["text"],
            "speaker_id": row["speaker_id"],
            "gender": row["gender"],
            "source": "sartify",
            "snr_proxy_db": float(row["snr_proxy_db"]),
            "dur_s": round(dur24, 3),
        })

    # Re-verify every speaker still has >=2 clips after trimming
    mdf = pd.DataFrame(manifest_rows)
    vc = mdf["speaker_id"].value_counts()
    valid_spks = set(vc[vc >= 2].index)
    mdf = mdf[mdf["speaker_id"].isin(valid_spks)].reset_index(drop=True)

    out_jsonl = (DATA_DIR / "raw/sartify_manifest.jsonl")
    with open(out_jsonl, "w") as f:
        for r in mdf.to_dict("records"):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Exported Sartify: {len(mdf)} clips, {mdf['dur_s'].sum()/3600:.2f}h, {mdf['speaker_id'].nunique()} speakers (dropped_post_trim={dropped_post_trim}) in {time.time()-t0:.1f}s")
    print("Gender breakdown:", mdf.groupby("gender").agg(clips=("id","count"), hrs=("dur_s", lambda s: round(s.sum()/3600, 2)), spk=("speaker_id","nunique")).to_dict("index"))
    print(f"SNR median: {mdf['snr_proxy_db'].median():.1f} dB")

if __name__ == "__main__":
    main()
