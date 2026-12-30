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
EXPECTED = {"asha": "female", "baraka": "male", "juma": "male"}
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
    assert len(names) == len(set(names)) == 3
    assert set(names) == set(EXPECTED)
    genders = [v["gender"] for v in index["voices"]]
    assert genders.count("female") == 1 and genders.count("male") == 2
    assert index["default_voice"] == "juma" == load_cli().DEFAULT_VOICE
    assert {p.name for p in VOICES.iterdir() if p.is_dir()} == set(EXPECTED)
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
    # v5 cleans clips down to 1.5 s; Juma's reference is 2.46 s.
    assert 1.5 <= info.duration <= 15.0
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
    assert 0.0 <= meta["metrics"]["mms_cer"] < 0.15
    assert meta["metrics"]["mms_cer"] == entry["mms_cer"]
    assert meta["metrics"]["evaluation_silent_clips"] == 0
    assert meta["default_speed"] == entry["default_speed"]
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
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_cached_voice_matches_reference_encoding(tmp_path, name):
    a, b = tmp_path / "mtv.wav", tmp_path / "ref.wav"
    base = [sys.executable, str(CLI), "--voice", name, "--text", "Karibu Tanzania.", "--seed", "7"]
    assert subprocess.run(base + ["--out", str(a)], capture_output=True).returncode == 0
    assert subprocess.run(base + ["--out", str(b), "--from-ref-wav"], capture_output=True).returncode == 0
    assert a.read_bytes() == b.read_bytes()

def test_cli_rejects_invalid_speed():
    res = subprocess.run([sys.executable, str(CLI), "--voice", "juma", "--text", "Habari",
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
        res = subprocess.run([sys.executable, str(CLI), "--voice", "juma", "--text", text,
                              "--seed", "42", "--speed", sp, "--out", str(out)],
                             capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
    d_slow = sf.info(str(slow)).duration
    d_fast = sf.info(str(fast)).duration
    ratio = d_slow / d_fast
    assert 1.25 <= ratio <= 1.45, f"expected ~1.35x duration ratio, got {ratio:.2f}"


def test_cli_defaults_to_juma(monkeypatch, tmp_path):
    cli = load_cli()
    calls = []

    def fake_synthesize(voice, text, out, **kwargs):
        calls.append(voice)
        return {"rms_dbfs": -20.0}

    monkeypatch.setattr(cli, "synthesize", fake_synthesize)
    args = ["--text", "Habari", "--out", str(tmp_path / "out.wav"), "--json"]
    assert cli.main(args) == 0
    assert cli.main(args + ["--voice", "asha"]) == 0
    assert calls == ["juma", "asha"]
    with pytest.raises(SystemExit):
        cli.main(args + ["--voice", ""])


@pytest.mark.parametrize("voice_cfg,temp,rewrite", [
    (0.5, 0.3, False),   # legacy fixed settings
    (0.65, 0.35, False), # exported v4/v5 settings
    (0.8, 0.5, True),    # other settings fall back to legacy fixed settings
])
def test_release_inference_settings(tmp_path, monkeypatch, voice_cfg, temp, rewrite):
    import contextlib
    import struct

    cli = load_cli()
    found = {"minitts.settings.text": 1.3, "minitts.settings.voice": voice_cfg,
             "minitts.settings.temp": temp, "minitts.settings.steps": 6}
    data = bytearray()
    for key, value in found.items():
        k = key.encode()
        _, vt = cli.FIXED_SETTINGS[key]
        data += struct.pack("<Q", len(k)) + k + struct.pack("<I", vt)
        data += struct.pack("<d" if vt == 12 else "<I", value)
    (tmp_path / cli.RELEASE_FILES[0]).write_bytes(data)
    with contextlib.ExitStack() as stack:
        prepared, settings = cli.prepare_release_dir(tmp_path, True, stack)
        assert (prepared != tmp_path) == rewrite
        if not rewrite:
            assert settings == found
        else:
            assert cli.settings_match(settings)
