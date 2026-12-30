"""Unit tests for the Era v4 Kaggle notebook: data cleaning, config, export, and silence check."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "era_v4_t4.ipynb"


def load_notebook():
    return json.loads(NB_PATH.read_text(encoding="utf-8"))


def cell_source(idx: int) -> str:
    return "".join(load_notebook()["cells"][idx]["source"])


def test_all_code_cells_parse_cleanly():
    nb = load_notebook()
    assert len(nb["cells"]) == 10
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            ast.parse(src, filename=f"era_v4_t4.ipynb#cell_{i}")


def test_v4_hyperparameters_and_cfg_defaults():
    src = cell_source(1)
    assert 'DATASET_DIR = "/kaggle/input/datasets/edgargulay/tanzanian-swahili-tts-parquet"' in src
    assert "ROUND1_STEPS = 30 if SMOKE_TEST else 2400" in src
    assert "LR_R1 = 3.5e-5" in src
    assert "LR_R2 = 1.2e-5" in src
    assert "EARLY_STOP_PATIENCE = 4" in src
    assert '"--drop-ref-p": 0.03' in src
    assert '"--drop-text-p": 0.10' in src
    assert '"--ev-label-smoothing": 0.0' in src
    assert "CFG_STEPS = 6" in src
    assert "CFG_TEMP = 0.35" in src
    assert "CFG_VOICE = 0.65" in src
    assert "CFG_TEXT = 1.3" in src
    assert "SILENCE_CHECK_N = 24" in src
    assert "SILENCE_CHECK_SEEDS = (42, 1, 7)" in src


def test_v4_data_cleaning_trims_edges_and_caps_internal_pauses(tmp_path):
    # Extract helper functions from Cell 3 without running the top-level Kaggle unpack code
    src = cell_source(3)
    marker = "# === Era v4 Data Cleaning:"
    assert marker in src
    clean_part = marker + src.split(marker, 1)[1].split("CLEAN_WAV_DIR =", 1)[0]

    ns = {
        "EDGE_TRIM_PAD_S": 0.12,
        "INTERNAL_PAUSE_TRIG_S": 0.35,
        "MAX_INTERNAL_PAUSE_S": 0.30,
        "MIN_ACTIVE_RATE": 3.2,
        "MAX_ACTIVE_RATE": 8.0,
        "MAX_SILENCE_FRAC": 0.35,
        "MIN_CLIP_DUR_S": 1.2,
        "MAX_CLIP_DUR_S": 12.0,
        "MAX_CLIPS_PER_SPEAKER": 2,
        "DROP_SPEAKER_MIN_CLIPS": 10,
        "DROP_SPEAKER_MIN_MED_RATE": 3.3,
        "DROP_SPEAKER_MAX_MED_SIL": 0.30,
        "json": json,
        "Path": Path,
    }
    exec(clean_part, ns)

    assert ns["normalize_sw_text"]("  Habari\u2019s   [test] — leo!  ") == "Habari's test - leo!"

    sr = 24000
    t = np.linspace(0, 0.8, int(sr * 0.8), dtype=np.float32)
    tone = 0.25 * np.sin(2 * np.pi * 220.0 * t)
    # 1.0s leading silence + 0.8s tone + 1.5s internal pause + 0.8s tone + 1.0s trailing silence = 5.1s
    raw = np.concatenate([
        np.zeros(int(sr * 1.0), dtype=np.float32),
        tone,
        np.zeros(int(sr * 1.5), dtype=np.float32),
        tone,
        np.zeros(int(sr * 1.0), dtype=np.float32),
    ])
    src_wav = tmp_path / "raw.wav"
    dst_wav = tmp_path / "clean.wav"
    sf.write(str(src_wav), raw, sr, subtype="PCM_16")

    dur, active_dur, sil_frac = ns["clean_clip_audio"](str(src_wav), str(dst_wav))
    assert dst_wav.is_file()
    # Expected ~0.12 + 0.8 + 0.30 + 0.8 + 0.12 = ~2.14s (down from 5.1s!)
    assert 1.8 <= dur <= 2.5, f"unexpected cleaned dur: {dur}"
    assert sil_frac < 0.35


def test_v4_notebook_has_interrupt_safety_and_hard_prompts():
    assert "except KeyboardInterrupt:" in cell_source(6)
    assert "except KeyboardInterrupt:" in cell_source(7)
    c9 = cell_source(9)
    assert "KNOWN_HARD_PROMPTS" in c9
    assert "evaluate_silence_rate_v4" in c9
    assert "Baada ya muda Kutingisha shingo huongozana na kuimba" in c9
    assert "Lengo la msingi la mwanafunzi" in c9


def test_dehiss_reduces_gap_hiss_and_preserves_speech_and_sibilants():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import era_tts

    sr = 24000
    rng = np.random.default_rng(0)
    t = np.arange(int(sr * 0.6)) / sr
    vowel = (0.4 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    # sibilant: band-limited noise around 6 kHz, quieter than the vowel but speech-like
    noise = rng.standard_normal(int(sr * 0.12)).astype(np.float32)
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(len(noise), 1 / sr)
    spec[(freqs < 5000) | (freqs > 7500)] = 0
    sib = np.fft.irfft(spec, n=len(noise)).astype(np.float32)
    sib *= 0.08 / (np.max(np.abs(sib)) + 1e-9)
    gap = (0.003 * rng.standard_normal(int(sr * 0.35))).astype(np.float32)
    gspec = np.fft.rfft(gap)
    gf = np.fft.rfftfreq(len(gap), 1 / sr)
    gspec[gf > 4500] *= 0.6
    gap = np.fft.irfft(gspec, n=len(gap)).astype(np.float32)
    wav = np.concatenate([vowel, gap, sib, vowel * 0.8, gap, vowel * 0.6])
    out = era_tts.dehiss(wav, sr)
    assert out.shape == wav.shape

    def frames(x):
        fl, hop = 480, 480
        n = 1 + (len(x) - fl) // hop
        idx = np.arange(fl)[None, :] + hop * np.arange(n)[:, None]
        fr = x[idx].astype(np.float64) * np.hanning(fl)
        p = np.abs(np.fft.rfft(fr, axis=1)) ** 2
        f = np.fft.rfftfreq(fl, 1 / sr)
        e = p.sum(1)
        db = 10 * np.log10(e + 1e-20)
        rel = db - db.max()
        return rel, e, p, f

    rel, e, p, f = frames(wav)
    rel2, e2, p2, _ = frames(out)
    n = min(len(rel), len(rel2))
    gap_m = (rel[:n] <= -30) & (rel[:n] >= -60) 
    assert gap_m.any()
    hf_before = np.mean(p[:n][gap_m][:, f > 4000].sum(1) / e[:n][gap_m])
    hf_after = np.mean(p2[:n][gap_m][:, f > 4000].sum(1) / np.maximum(e2[:n][gap_m], 1e-20))
    assert hf_after < hf_before * 0.7
    assert 10 * np.log10(e2[:n][gap_m].mean() + 1e-20) < 10 * np.log10(e[:n][gap_m].mean() + 1e-20) - 1.0

    speech = rel[:n] > -20
    sb = p[:n][speech].sum(0)
    sa = p2[:n][speech].sum(0)
    band = (f >= 80) & (f <= 8000)
    delta = 10 * np.log10((sa[band] / sa.sum() + 1e-20) / (sb[band] / sb.sum() + 1e-20))
    assert float(np.max(np.abs(delta))) < 0.5

    # sibilant segment energy above 4 kHz should stay close
    s0 = int(sr * 0.95)
    s1 = int(sr * 1.07)
    def hf_energy(x):
        seg = x[s0:s1].astype(np.float64)
        sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        ff = np.fft.rfftfreq(len(seg), 1 / sr)
        return sp[ff > 4000].sum()
    assert hf_energy(out) > 0.7 * hf_energy(wav)


def test_v4_noise_floor_filter_drops_hissy_gaps(tmp_path):
    src = cell_source(3)
    marker = "# === Era v4 Data Cleaning:"
    clean_part = marker + src.split(marker, 1)[1].split("CLEAN_WAV_DIR =", 1)[0]
    ns = {
        "EDGE_TRIM_PAD_S": 0.12,
        "INTERNAL_PAUSE_TRIG_S": 0.35,
        "MAX_INTERNAL_PAUSE_S": 0.30,
        "MIN_ACTIVE_RATE": 3.2,
        "MAX_ACTIVE_RATE": 8.0,
        "MAX_SILENCE_FRAC": 0.35,
        "MIN_CLIP_DUR_S": 1.2,
        "MAX_CLIP_DUR_S": 12.0,
        "MAX_CLIPS_PER_SPEAKER": 2,
        "DROP_SPEAKER_MIN_CLIPS": 10,
        "DROP_SPEAKER_MIN_MED_RATE": 3.3,
        "DROP_SPEAKER_MAX_MED_SIL": 0.30,
        "json": json,
        "Path": Path,
    }
    exec(clean_part, ns)
    assert "NOISE_GAP_HF_MAX" in ns and "gap_noise_metrics" in ns

    sr = 24000
    rng = np.random.default_rng(1)
    t = np.arange(int(sr * 0.7)) / sr
    tone = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    def band_noise(n, lo, hi, rms):
        z = rng.standard_normal(n).astype(np.float32)
        spec = np.fft.rfft(z)
        ff = np.fft.rfftfreq(n, 1 / sr)
        spec[(ff < lo) | (ff > hi)] = 0
        z = np.fft.irfft(spec, n=n).astype(np.float32)
        return z * (rms / (np.sqrt(np.mean(z ** 2)) + 1e-9))

    quiet = band_noise(int(sr * 0.4), 80, 800, 0.004)
    clean = np.concatenate([tone, quiet, tone])
    hiss = band_noise(int(sr * 0.4), 5000, 9000, 0.004)
    noisy = np.concatenate([tone, hiss, tone])

    lc, hc, nc = ns["gap_noise_metrics"](clean, sr)
    ln, hn, nn = ns["gap_noise_metrics"](noisy, sr)
    assert nn > 0 and nc > 0
    assert hn > hc
    assert not ns["is_noisy_gap_floor"](lc, hc, nc)
    assert ns["is_noisy_gap_floor"](ln, hn, nn)

    manifest = tmp_path / "train.jsonl"
    rows = []
    for i, wav in enumerate([clean, noisy]):
        wp = tmp_path / f"c{i}.wav"
        sf.write(str(wp), wav, sr, subtype="PCM_16")
        rows.append({"id": f"c{i}", "audio_path": str(wp), "text": "habari za leo karibu", "speaker_id": f"s{i}", "source": "test"})
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    stats = ns["clean_manifest_for_v4"](str(manifest), tmp_path / "cleaned", filter_outliers=True)
    assert stats["dropped_noise_floor"] >= 1
    kept = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]
    assert len(kept) == 1
    assert kept[0]["id"] == "c0"


def test_v4_silence_check_imports_runtime(tmp_path, monkeypatch):
    import sys
    import types

    calls = []

    class FakeTTS:
        def __init__(self, path, **kwargs):
            calls.append(("init", kwargs["seed"]))

        def add_voice(self, *args, **kwargs):
            pass

        def infer(self, *args, **kwargs):
            return np.full(24000, 0.1, dtype=np.float32)

        def close(self):
            calls.append(("close",))

    monkeypatch.setitem(sys.modules, "neutts", types.SimpleNamespace(NeuTTSMini=FakeTTS))
    tree = ast.parse(cell_source(9))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate_silence_rate_v4")
    ns = {"Path": Path, "json": json, "RELEASE_DIR": tmp_path,
          "KNOWN_HARD_PROMPTS": [("hard", "Karibu Tanzania.")],
          "wav_rms_dbfs": lambda wav: (-20.0, 0.1, len(wav) / 24000)}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(NB_PATH), "exec"), ns)
    report = ns["evaluate_silence_rate_v4"](
        None, val_rows=[], ref_row={"audio_path": "ref.wav", "text": "Habari"},
        eval_dir=tmp_path, n_samples=1, seeds=(42, 1))
    assert report["total_clips"] == 2
    assert report["silence_rate"] == 0.0
    assert calls == [("init", 42), ("close",), ("init", 1), ("close",)]


def test_v5_notebooks_are_valid():
    for name in ("era_v5_data_ready.ipynb", "era_v5_t4.ipynb"):
        nb = json.loads((NB_PATH.parent / name).read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        for i, c in enumerate(nb["cells"]):
            if c["cell_type"] != "code":
                continue
            src = "".join(c["source"])
            if src.startswith("%%"):
                src = src.partition(chr(10))[2]
            ast.parse(src, filename=f"{name}#cell_{i}")
