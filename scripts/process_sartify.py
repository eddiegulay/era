#!/usr/bin/env python3
"""Filter Sartify clips and extract WeSpeaker CAM++ embeddings and YIN pitch estimates."""
import io, re, time, unicodedata
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import librosa
import onnxruntime as ort
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from paths import DATA_DIR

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

def clean_text(raw: str):
    t = unicodedata.normalize("NFC", str(raw or "")).strip()
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    t = re.sub(r"\s+", " ", t).strip()
    return t

def extract_fbank(x: np.ndarray, sr: int = 16000) -> np.ndarray:
    # Pre-emphasis 0.97 + 80-dim log-mel fbank (25ms win, 10ms hop, 512 FFT) + CMN
    if sr != 16000:
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    x = np.append(x[0], x[1:] - 0.97 * x[:-1]).astype(np.float32)
    S = librosa.feature.melspectrogram(
        y=x, sr=16000, n_fft=512, win_length=400, hop_length=160,
        window="hamming", n_mels=80, fmin=20.0, fmax=7600.0, power=2.0, center=False
    )
    feats = np.log(np.maximum(S, 1e-6)).T.astype(np.float32)  # [T, 80]
    feats = feats - feats.mean(axis=0, keepdims=True)
    return feats

def estimate_f0(x: np.ndarray, sr: int = 16000) -> float:
    # Energy-gated YIN for fast, robust voiced F0 estimation
    f0 = librosa.yin(x, fmin=60.0, fmax=350.0, sr=sr, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=256)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    thr = max(1e-4, float(np.percentile(rms, 60)) * 0.5)
    voiced = f0[(rms >= thr) & (f0 > 65.0) & (f0 < 340.0)]
    if len(voiced) < 5:
        return float("nan")
    return float(np.median(voiced))

def main():
    t0 = time.time()
    pfiles = sorted((DATA_DIR / "raw/sartify/data").glob("*.parquet"))
    df = pd.concat([pq.read_table(p).to_pandas() for p in pfiles], ignore_index=True)
    print(f"Loaded {len(df)} Sartify rows in {time.time()-t0:.1f}s")

    # Inspect unusual text rows
    records = []
    drop_reasons = {}
    def drop(reason):
        drop_reasons[reason] = drop_reasons.get(reason, 0) + 1

    # Setup ONNX session
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(DATA_DIR / "raw/models/voxceleb_CAM++.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    embs = []
    kept_idx = []

    for i, row in df.iterrows():
        txt = clean_text(row["text"])
        if len(txt) < 2:
            drop("empty_text"); continue
        if re.search(r"\d", txt):
            drop("has_digits"); continue
        if any(c in txt for c in ["•", "Ã"]):
            drop("corrupt_char"); continue

        a = row["audio"]
        b = a["bytes"] if isinstance(a, dict) else a
        x, sr = sf.read(io.BytesIO(b), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        dur = len(x) / sr
        if dur < 1.5 or dur > 15.0:
            drop("duration"); continue
        if float(np.mean(np.abs(x) >= 0.999)) > 0.001:
            drop("clipped"); continue
        snr = snr_proxy_db(x, sr)
        if snr < 16.0:
            drop("low_snr"); continue

        feats = extract_fbank(x, sr)
        emb = sess.run([out_name], {in_name: feats[None, :, :]})[0][0]
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        f0 = estimate_f0(x, sr)

        embs.append(emb.astype(np.float32))
        kept_idx.append(i)
        records.append({
            "row_idx": i,
            "record_id": str(row["record_id"]),
            "text": txt,
            "sr": sr,
            "dur_s": round(dur, 4),
            "snr_proxy_db": round(snr, 2),
            "f0_hz": round(f0, 2) if np.isfinite(f0) else np.nan,
        })

    print(f"Filtered & embedded {len(records)} / {len(df)} clips in {time.time()-t0:.1f}s")
    print("Drop reasons:", drop_reasons)

    E = np.stack(embs, axis=0)
    dist = np.clip(1.0 - (E @ E.T), 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)

    print("\n--- Clustering sweep (Agglomerative average cosine distance) ---")
    for thr in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        cl = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, metric="precomputed", linkage="average")
        labels = cl.fit_predict(dist)
        vals, cnts = np.unique(labels, return_counts=True)
        n_all = len(vals)
        n_ge2 = int(np.sum(cnts >= 2))
        n_ge5 = int(np.sum(cnts >= 5))
        clips_ge2 = int(cnts[cnts >= 2].sum())
        clips_ge5 = int(cnts[cnts >= 5].sum())
        sil = silhouette_score(dist, labels, metric="precomputed") if 2 <= n_all < len(labels) else -1.0
        print(f"  thr={thr:.2f}: clusters={n_all:4d} | >=2 clips: {n_ge2:3d} spk ({clips_ge2:4d} clips) | >=5 clips: {n_ge5:3d} spk ({clips_ge5:4d} clips) | sil={sil:.3f} | top5={sorted(cnts, reverse=True)[:5]}")

    # Save embeddings + audit table
    out_df = pd.DataFrame(records)
    out_df.to_parquet(str(DATA_DIR / "raw/sartify_audit.parquet"), index=False)
    np.save(str(DATA_DIR / "raw/sartify_embs.npy"), E)
    print(f"Saved audit parquet & embeddings. Total elapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
