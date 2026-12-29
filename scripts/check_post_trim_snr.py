#!/usr/bin/env python3
"""Recompute SNR after silence trimming, excluding digital-zero frames."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import soundfile as sf

from paths import DATA_DIR

def real_snr_db(wav_path: str) -> float:
    x, sr = sf.read(wav_path, dtype="float32")
    win = max(1, int(0.02 * sr))
    hop = max(1, int(0.01 * sr))
    if len(x) < win:
        return 0.0
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + np.arange(n)[:, None] * hop
    rms = np.sqrt(np.mean(x[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
    # Exclude pure digital-zero frames (< -80 dBFS = 1e-4) when estimating noise floor
    nz = rms[rms > 1e-4]
    if len(nz) < 10:
        nz = rms
    p90 = np.percentile(nz, 90)
    p10 = np.percentile(nz, 10)
    return float(20.0 * np.log10((p90 + 1e-9) / (p10 + 1e-9)))

def main():
    for name, path in [("sartify", str(DATA_DIR / "raw/sartify_manifest.jsonl")),
                       ("cv27", str(DATA_DIR / "raw/cv27_manifest.jsonl"))]:
        rows = [json.loads(l) for l in open(path)]
        paths = [r["audio_path"] for r in rows]
        with ProcessPoolExecutor(max_workers=8) as ex:
            snrs = list(ex.map(real_snr_db, paths, chunksize=64))
        snrs = np.array(snrs)
        q = np.percentile(snrs, [5, 10, 25, 50, 75, 90]).round(1)
        print(f"{name} ({len(rows)} clips): post-trim non-zero SNR quantiles [5,10,25,50,75,90]={q.tolist()} | >=16dB: {(snrs>=16).sum()} | >=14dB: {(snrs>=14).sum()}")
        for r, s in zip(rows, snrs):
            r["snr_proxy_db"] = round(float(s), 2)
        with open(path.replace(".jsonl", "_snr.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
