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
