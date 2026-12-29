#!/usr/bin/env python3
"""Filter and normalize Common Voice 27.0 Tanzanian and standard Swahili clips."""
import json, re, time, unicodedata
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from scipy.signal import resample_poly

from paths import DATA_DIR

TARGET_SR = 24000
PAD_S = 0.15
CLIPS_DIR = (DATA_DIR / "raw/cv27/cv-corpus-27.0-2026-09-11/sw/clips")
WAV_DIR = (DATA_DIR / "wavs/cv27")

def snr_proxy_db(x: np.ndarray, sr: int) -> float:
    win = max(1, int(0.02 * sr))
    hop = max(1, int(0.01 * sr))
    if len(x) < win:
        return 0.0
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + np.arange(n)[:, None] * hop
    rms = np.sqrt(np.mean(x[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
    p90 = np.percentile(rms, 90)
    p10 = np.percentile(rms, 10)
    if p90 <= 1e-7:
        return 0.0
    return float(20.0 * np.log10((p90 + 1e-9) / (p10 + 1e-9)))

def clean_text(raw: str) -> str:
    t = unicodedata.normalize("NFC", str(raw or "")).strip()
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    t = re.sub(r"\s+", " ", t).strip()
    return t

def estimate_f0(x: np.ndarray, sr: int) -> float:
    if sr != 16000:
        g = np.gcd(sr, 16000)
        x16 = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    else:
        x16 = x
    f0 = librosa.yin(x16, fmin=60.0, fmax=350.0, sr=16000, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=x16, frame_length=1024, hop_length=256)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    thr = max(1e-4, float(np.percentile(rms, 60)) * 0.5)
    voiced = f0[(rms >= thr) & (f0 > 65.0) & (f0 < 340.0)]
    if len(voiced) < 5:
        return float("nan")
    return float(np.median(voiced))

def trim_and_resample(x: np.ndarray, sr: int) -> np.ndarray:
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
    if sr != TARGET_SR:
        g = np.gcd(sr, TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, sr // g).astype(np.float32)
    peak = float(np.max(np.abs(x)))
    if peak > 1e-6:
        x = (x * (0.89125 / peak)).astype(np.float32)
    return x

def process_one(args):
    idx, path_str, sentence, client_id, variant, raw_gender, do_f0 = args
    txt = clean_text(sentence)
    if len(txt) < 2:
        return ("drop", "empty_text", None)
    if re.search(r"\d", txt):
        return ("drop", "has_digits", None)
    if any(c in txt for c in ["•", "Ã"]):
        return ("drop", "corrupt_char", None)

    mp3_path = CLIPS_DIR / path_str
    try:
        x, sr = sf.read(str(mp3_path), dtype="float32")
    except Exception:
        return ("drop", "decode_error", None)
    if x.ndim > 1:
        x = x.mean(axis=1)
    dur = len(x) / sr
    if dur < 1.5 or dur > 15.0:
        return ("drop", "duration", None)
    if float(np.mean(np.abs(x) >= 0.999)) > 0.001:
        return ("drop", "clipped", None)
    snr = snr_proxy_db(x, sr)
    if snr < 16.0:
        return ("drop", "low_snr", None)

    f0 = estimate_f0(x, sr) if do_f0 else float("nan")
    x24 = trim_and_resample(x, sr)
    dur24 = len(x24) / TARGET_SR
    if dur24 < 1.5 or dur24 > 15.0:
        return ("drop", "post_trim_dur", None)

    stem = Path(path_str).stem
    utt_id = f"cv27_{stem}"
    wav_path = WAV_DIR / f"{utt_id}.wav"
    sf.write(str(wav_path), x24, TARGET_SR, subtype="PCM_16")

    source = "cv_sw_baratz" if "Bara ya Tanzania" in str(variant) else "cv_sw_sanifu"
    return ("keep", None, {
        "id": utt_id,
        "audio_path": str(wav_path),
        "text": txt,
        "client_id": client_id,
        "raw_gender": str(raw_gender) if pd.notna(raw_gender) else "",
        "source": source,
        "snr_proxy_db": round(snr, 2),
        "dur_s": round(dur24, 3),
        "sr_orig": int(sr),
        "f0_hz": round(f0, 2) if np.isfinite(f0) else np.nan,
    })

def main():
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = pd.read_parquet(str(DATA_DIR / "raw/cv27_tz_candidates.parquet"))
    print(f"Processing {len(df)} CV 27.0 TZ candidate MP3s across 8 workers...")

    # Mark up to 60 clips per speaker for F0 verification
    rng = np.random.default_rng(42)
    f0_mask = np.zeros(len(df), dtype=bool)
    for cid, grp in df.groupby("client_id"):
        idxs = grp.index.to_numpy()
        if len(idxs) <= 60:
            f0_mask[idxs] = True
        else:
            chosen = rng.choice(idxs, size=60, replace=False)
            f0_mask[chosen] = True

    jobs = [
        (i, row["path"], row["sentence"], row["client_id"], row["variant"], row["gender"], bool(f0_mask[i]))
        for i, row in df.iterrows()
    ]

    drops = {}
    kept = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for status, reason, rec in ex.map(process_one, jobs, chunksize=32):
            if status == "keep":
                kept.append(rec)
            else:
                drops[reason] = drops.get(reason, 0) + 1

    print(f"Audio filter complete in {time.time()-t0:.1f}s: kept={len(kept)} / {len(df)}")
    print("Drop reasons:", drops)

    kdf = pd.DataFrame(kept)
    print("Original sample rates:", kdf["sr_orig"].value_counts().to_dict())

    # Speaker F0 & gender verification
    spk = kdf.groupby("client_id").agg(
        clips=("id", "count"),
        hrs=("dur_s", lambda s: s.sum() / 3600),
        has_ref=("dur_s", lambda s: ((s >= 3.0) & (s <= 7.0)).any()),
        f0_n=("f0_hz", lambda s: int(s.notna().sum())),
        f0_med=("f0_hz", "median"),
        f0_iqr=("f0_hz", lambda s: s.quantile(0.75) - s.quantile(0.25)),
        raw_genders=("raw_gender", lambda s: ",".join(sorted(set(x for x in s if x)))),
        sources=("source", lambda s: ",".join(sorted(set(s)))),
    ).reset_index().sort_values("clips", ascending=False)

    print("\n--- CV 27.0 Speaker F0 Verification (all speakers after audio filter) ---")
    print(spk[["clips", "hrs", "has_ref", "f0_med", "f0_iqr", "raw_genders", "sources"]].to_string(index=False))

    # Filter: >=5 clips, has 3-7s ref, valid F0, not mixed-gender (f0_iqr <= 45 Hz)
    good = spk[(spk["clips"] >= 5) & (spk["has_ref"]) & (spk["f0_med"].notna()) & (spk["f0_iqr"].fillna(0) <= 45.0)].copy()
    good = good.reset_index(drop=True)
    good["speaker_id"] = [f"cv27_spk_{i+1:04d}" for i in range(len(good))]
    good["gender"] = np.where(good["f0_med"] < 165.0, "male", "female")

    # Flag any label vs F0 mismatches
    for _, r in good.iterrows():
        if ("male_masculine" in r["raw_genders"] and r["gender"] == "female") or ("female_feminine" in r["raw_genders"] and r["gender"] == "male"):
            print(f"  NOTE F0 override: {r['speaker_id']} raw={r['raw_genders']} f0_med={r['f0_med']:.1f}Hz -> {r['gender']}")

    spk_map = dict(zip(good["client_id"], good["speaker_id"]))
    gen_map = dict(zip(good["client_id"], good["gender"]))

    # Remove WAVs of dropped speakers
    dropped_wavs = kdf[~kdf["client_id"].isin(spk_map)]["audio_path"].tolist()
    for wp in dropped_wavs:
        Path(wp).unlink(missing_ok=True)

    final_df = kdf[kdf["client_id"].isin(spk_map)].copy()
    final_df["speaker_id"] = final_df["client_id"].map(spk_map)
    final_df["gender"] = final_df["client_id"].map(gen_map)

    out_jsonl = (DATA_DIR / "raw/cv27_manifest.jsonl")
    with open(out_jsonl, "w") as f:
        for r in final_df[["id", "audio_path", "text", "speaker_id", "gender", "source", "snr_proxy_db", "dur_s"]].to_dict("records"):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nFinal CV 27.0 TZ kept: {len(final_df)} clips, {final_df['dur_s'].sum()/3600:.2f}h, {final_df['speaker_id'].nunique()} speakers")
    print("By source:", final_df.groupby("source").agg(clips=("id","count"), hrs=("dur_s", lambda s: round(s.sum()/3600, 2)), spk=("speaker_id","nunique")).to_dict("index"))
    print("By gender:", final_df.groupby("gender").agg(clips=("id","count"), hrs=("dur_s", lambda s: round(s.sum()/3600, 2)), spk=("speaker_id","nunique")).to_dict("index"))
    print(f"SNR median: {final_df['snr_proxy_db'].median():.1f} dB")

if __name__ == "__main__":
    main()
