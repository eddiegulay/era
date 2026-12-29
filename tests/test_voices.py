"""Validate the Era preset voice bank and the era_tts CLI."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sf = pytest.importorskip("soundfile")

ROOT = Path(__file__).resolve().parents[1]
VOICES = ROOT / "voices"
CLI = ROOT / "scripts" / "era_tts.py"
EXPECTED = {"neema": "female", "asha": "female", "baraka": "male", "juma": "male"}
LICENSES = {"CC0 1.0", "CC BY-SA 4.0"}


def load_cli():
    spec = importlib.util.spec_from_file_location("era_tts", CLI)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_available():
    try:
        cli = load_cli()
        cli.import_neutts()
        cli.find_release(os.environ.get("ERA_RELEASE"))
        return True
    except Exception:
        return False


def test_index_schema():
    index = json.loads((VOICES / "voices.json").read_text(encoding="utf-8"))
    assert index["sample_rate"] == 24000
    assert index["language"] == "sw"
    names = [v["name"] for v in index["voices"]]
    assert len(names) == len(set(names)) == 4
    assert set(names) == set(EXPECTED)
    genders = [v["gender"] for v in index["voices"]]
    assert genders.count("female") == 2 and genders.count("male") == 2
    for v in index["voices"]:
        for key in ("name", "dir", "gender", "source", "speaker_id", "license", "recommended_seed"):
            assert key in v, f"{v.get('name')}: missing {key}"
        assert v["gender"] == EXPECTED[v["name"]]
        assert v["license"] in LICENSES
        assert isinstance(v["recommended_seed"], int)
    assert (VOICES / "README.md").is_file()


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_voice_files_and_meta(name):
    index = {v["name"]: v for v in json.loads((VOICES / "voices.json").read_text(encoding="utf-8"))["voices"]}
    entry = index[name]
    vdir = VOICES / entry["dir"]
    ref = vdir / entry.get("ref_wav", "ref.wav")
    txt = vdir / entry.get("ref_txt", "ref.txt")
    mtv = vdir / entry.get("voice_file", "voice.mtv")
    meta_path = vdir / "meta.json"
    for p in (ref, txt, mtv, meta_path):
        assert p.is_file(), f"missing {p}"

    info = sf.info(str(ref))
    assert info.samplerate == 24000
    assert info.channels == 1
    assert info.subtype == "PCM_16"
    assert 3.0 <= info.duration <= 15.0
    audio, _ = sf.read(str(ref), dtype="float32")
    assert float(abs(audio).max()) <= 10 ** (-1 / 20) + 1e-3

    transcript = txt.read_text(encoding="utf-8").strip()
    assert transcript
    assert mtv.read_bytes()[:4] == b"MTV1"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("name", "gender", "source", "speaker_id", "license", "attribution", "f0_hz", "metrics", "recommended_seed"):
        assert key in meta, f"{name}: meta.json missing {key}"
    assert meta["name"] == name
    assert meta["gender"] == EXPECTED[name] == entry["gender"]
    assert meta["license"] in LICENSES
    assert meta["license"] == entry["license"]
    if meta["source"] == "sartify":
        assert meta["license"] == "CC BY-SA 4.0"
    else:
        assert meta["source"].startswith("cv_") and meta["license"] == "CC0 1.0"
    assert meta["attribution"]
    assert meta["ref_text"] == transcript
    assert meta["recommended_seed"] == entry["recommended_seed"]
    assert meta["metrics"]["silence_rate"] == 0.0
    assert 0.0 <= meta["metrics"]["cer_seed42"] < 0.15
    assert meta["f0_hz"]["output_median"] > 50
    assert meta["ref_wav"]["sha256"] == sha256(ref)
    assert meta["voice_file"]["sha256"] == sha256(mtv)


def test_cli_lists_voices():
    res = subprocess.run([sys.executable, str(CLI), "--list-voices"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    for name in EXPECTED:
        assert name in res.stdout


def test_cli_rejects_unknown_voice():
    res = subprocess.run([sys.executable, str(CLI), "--voice", "nobody", "--text", "Habari", "--out", "/tmp/era_nobody.wav"],
                         capture_output=True, text=True)
    assert res.returncode != 0
    assert "unknown voice" in res.stderr


needs_runtime = pytest.mark.skipif(not runtime_available(), reason="neutts runtime or Era release not available")


@needs_runtime
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_same_seed_is_bit_identical(name, tmp_path):
    outs = []
    for i, threads in enumerate((1, 4)):
        out = tmp_path / f"{name}_{i}.wav"
        res = subprocess.run([sys.executable, str(CLI), "--voice", name, "--text",
                              "Habari, jina langu ni " + name.capitalize() + ". Karibu Tanzania.",
                              "--out", str(out), "--seed", "42", "--threads", str(threads)],
                             capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        outs.append(out)
    assert outs[0].read_bytes() == outs[1].read_bytes()
    audio, sr = sf.read(str(outs[0]), dtype="float32")
    assert sr == 24000 and len(audio) > sr * 0.5
    import numpy as np
    rms_db = 20 * np.log10(np.sqrt(np.mean(audio.astype("float64") ** 2)) + 1e-10)
    assert rms_db > -45, "output is near-silent"


@needs_runtime
def test_cached_voice_matches_reference_encoding(tmp_path):
    a, b = tmp_path / "mtv.wav", tmp_path / "ref.wav"
    base = [sys.executable, str(CLI), "--voice", "asha", "--text", "Karibu Tanzania.", "--seed", "7"]
    assert subprocess.run(base + ["--out", str(a)], capture_output=True).returncode == 0
    assert subprocess.run(base + ["--out", str(b), "--from-ref-wav"], capture_output=True).returncode == 0
    assert a.read_bytes() == b.read_bytes()

def test_cli_rejects_invalid_speed():
    res = subprocess.run([sys.executable, str(CLI), "--voice", "neema", "--text", "Habari",
                          "--speed", "2.5", "--out", "/tmp/era_bad_speed.wav"],
                         capture_output=True, text=True)
    assert res.returncode != 0
    assert "speed" in res.stderr.lower()


@needs_runtime
def test_speed_control_scales_duration(tmp_path):
    slow = tmp_path / "slow.wav"
    fast = tmp_path / "fast.wav"
    text = "Karibu Tanzania, nchi yenye amani na lugha nzuri ya Kiswahili."
    for sp, out in [("0.85", slow), ("1.15", fast)]:
        res = subprocess.run([sys.executable, str(CLI), "--voice", "neema", "--text", text,
                              "--seed", "42", "--speed", sp, "--out", str(out)],
                             capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
    d_slow = sf.info(str(slow)).duration
    d_fast = sf.info(str(fast)).duration
    ratio = d_slow / d_fast
    assert 1.25 <= ratio <= 1.45, f"expected ~1.35x duration ratio, got {ratio:.2f}"
