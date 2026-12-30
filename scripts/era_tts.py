#!/usr/bin/env python3
"""Era preset-voice text-to-speech for Tanzanian Swahili.

Examples:
    python scripts/era_tts.py --list-voices
    python scripts/era_tts.py --voice juma --text "Habari, karibu Tanzania." --out hello.wav
    python scripts/era_tts.py --voice baraka --text "Karibu Tanzania." --speed 1.1 --out baraka.wav

Speed control note:
    NeuTTS Mini 1's C runtime (libneutts) does not expose a native duration or
    speed-scaling parameter. When --speed != 1.0 (or a voice's default_speed != 1.0),
    this script applies formant-preserving time-stretching via ffmpeg's rubberband
    filter (falling back to ffmpeg atempo or librosa if rubberband is unavailable).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VOICES_DIR = REPO_ROOT / "voices"
DEFAULT_VOICE = "juma"
DEFAULT_RELEASE_CANDIDATES = [
    REPO_ROOT / "release_8bit",
    REPO_ROOT / "release_sw",
    Path("/workspace/era-v2.1-release"),
]
RUNTIME_CANDIDATES = [
    Path("/workspace/era-v1-runtime/pkg"),
]

# Fixed inference settings that removed Era v2's silence collapse (GGUF metadata keys).
FIXED_SETTINGS = {
    "minitts.settings.text": (1.3, 12),   # text CFG
    "minitts.settings.voice": (0.5, 12),  # voice CFG
    "minitts.settings.temp": (0.3, 12),   # flow-matching temperature
    "minitts.settings.steps": (6, 4),     # CFG / flow steps
}
DEFAULT_SEED = 42
MIN_SPEED = 0.7
MAX_SPEED = 1.5
SAMPLE_RATE = 24000
RELEASE_FILES = [
    "neutts-backbone-q8_0.gguf",
    "neutts-decoder-q8_0.gguf",
    "neutts-voice-encoder-q8_0.gguf",
    "config.json",
]


def load_voice_index(voices_dir: Path) -> dict:
    index_path = Path(voices_dir) / "voices.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"voice index not found: {index_path}")
    return json.loads(index_path.read_text(encoding="utf-8"))


def resolve_voice(voices_dir: Path, name: str) -> dict:
    index = load_voice_index(voices_dir)
    voices = {v["name"].lower(): v for v in index["voices"]}
    key = name.strip().lower()
    if key not in voices:
        raise KeyError(f"unknown voice {name!r}; available: {', '.join(sorted(voices))}")
    entry = dict(voices[key])
    vdir = Path(voices_dir) / entry["dir"]
    entry["_dir"] = vdir
    entry["_ref_wav"] = vdir / entry.get("ref_wav", "ref.wav")
    entry["_ref_txt"] = vdir / entry.get("ref_txt", "ref.txt")
    entry["_voice_file"] = vdir / entry.get("voice_file", "voice.mtv")
    return entry


def read_gguf_settings(gguf_path: Path) -> dict:
    data = Path(gguf_path).read_bytes()[:524288]
    out = {}
    for key, (_, vt_expect) in FIXED_SETTINGS.items():
        kb = key.encode("utf-8")
        pat = struct.pack("<Q", len(kb)) + kb
        idx = data.find(pat)
        if idx < 0:
            out[key] = None
            continue
        vtype_off = idx + len(pat)
        vtype = struct.unpack_from("<I", data, vtype_off)[0]
        off = vtype_off + 4
        if vtype == 12:
            out[key] = struct.unpack_from("<d", data, off)[0]
        elif vtype == 4:
            out[key] = struct.unpack_from("<I", data, off)[0]
        else:
            out[key] = None
    return out


def settings_match(found: dict) -> bool:
    for key, (want, _) in FIXED_SETTINGS.items():
        got = found.get(key)
        if got is None:
            return False
        if isinstance(want, float):
            if abs(float(got) - want) > 1e-6:
                return False
        elif int(got) != int(want):
            return False
    return True


def bake_fixed_settings(src_gguf: Path, dst_gguf: Path) -> dict:
    """Copy a backbone GGUF and write the fixed inference settings into its metadata."""
    data = bytearray(Path(src_gguf).read_bytes())
    changed = {}
    for key, (val, vt_expect) in FIXED_SETTINGS.items():
        kb = key.encode("utf-8")
        pat = struct.pack("<Q", len(kb)) + kb
        idx = data.find(pat, 0, 524288)
        if idx < 0:
            raise KeyError(f"GGUF metadata key not found: {key}")
        vtype_off = idx + len(pat)
        vtype = struct.unpack_from("<I", data, vtype_off)[0]
        if vtype != vt_expect:
            raise TypeError(f"{key}: expected GGUF type {vt_expect}, found {vtype}")
        off = vtype_off + 4
        if vtype == 12:
            old = struct.unpack_from("<d", data, off)[0]
            struct.pack_into("<d", data, off, float(val))
        else:
            old = struct.unpack_from("<I", data, off)[0]
            struct.pack_into("<I", data, off, int(val))
        changed[key] = (old, val)
    Path(dst_gguf).write_bytes(data)
    return changed


def find_release(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
    elif os.environ.get("ERA_RELEASE"):
        p = Path(os.environ["ERA_RELEASE"])
    else:
        p = next((c for c in DEFAULT_RELEASE_CANDIDATES if (c / "neutts-backbone-q8_0.gguf").is_file()), None)
        if p is None:
            raise FileNotFoundError("no release folder found; pass --release or set ERA_RELEASE")
    missing = [f for f in RELEASE_FILES[:3] if not (p / f).is_file()]
    if missing:
        raise FileNotFoundError(f"release {p} is missing {missing}")
    return p


def import_neutts():
    os.environ.setdefault("NEUTTS_TELEMETRY", "0")
    try:
        from neutts import NeuTTSMini
        return NeuTTSMini
    except ImportError:
        pass
    extra = os.environ.get("ERA_RUNTIME")
    candidates = ([Path(extra)] if extra else []) + RUNTIME_CANDIDATES
    for c in candidates:
        if (c / "neutts" / "neutts_mini.py").is_file():
            sys.path.insert(0, str(c))
            from neutts import NeuTTSMini
            return NeuTTSMini
    raise ImportError("neutts runtime not found; install the patched neutts package or set ERA_RUNTIME to its folder")


# Settings exported with the later Era releases (v4 and v5).
EXPORTED_SETTINGS = {
    "minitts.settings.text": 1.3,
    "minitts.settings.voice": 0.65,
    "minitts.settings.temp": 0.35,
    "minitts.settings.steps": 6,
}


def prepare_release_dir(release: Path, apply_fixed: bool, stack) -> tuple[Path, dict]:
    """Return a model folder whose backbone carries the fixed settings."""
    backbone = release / "neutts-backbone-q8_0.gguf"
    found = read_gguf_settings(backbone)
    if settings_match(found) or found == EXPORTED_SETTINGS or not apply_fixed:
        return release, found
    tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="era_tts_")))
    for f in RELEASE_FILES:
        src = release / f
        if f == "neutts-backbone-q8_0.gguf":
            bake_fixed_settings(src, tmp / f)
        elif src.is_file():
            os.symlink(src.resolve(), tmp / f)
    return tmp, read_gguf_settings(tmp / "neutts-backbone-q8_0.gguf")



def dehiss(wav, sample_rate: int = SAMPLE_RATE):
    """Smoothly clean screechy high-frequency energy out of low-energy gaps.

    Gap frames are detected relative to the clip's peak 20 ms frame. A downward
    expander plus a high shelf above ~4 kHz is applied only to those frames.
    The gap amount rises slowly (~70 ms) so word tails are not chopped, and
    falls quickly (~8 ms) when speech returns. Frames whose energy is dominated
    by >4 kHz content are treated as sibilants (s, sh, z, f) and left alone.
    """
    import numpy as np
    from scipy.signal import istft, stft

    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) < 512:
        return x

    n_fft = 512
    hop = 128
    freqs, _, spec = stft(
        x, fs=sample_rate, window="hann", nperseg=n_fft,
        noverlap=n_fft - hop, boundary="zeros", padded=True,
    )
    power = np.abs(spec) ** 2
    energy = power.sum(axis=0)
    db = 10.0 * np.log10(energy + 1e-20)
    rel = db - float(db.max())
    hf_ratio = power[freqs > 4000.0].sum(axis=0) / (energy + 1e-20)
    hi_db = 10.0 * np.log10(power[freqs > 4500.0].sum(axis=0) + 1e-20) - float(db.max())

    # 0 on speech (above -28 dB re peak frame), 1 in gaps (below -36 dB).
    gap = np.clip((-28.0 - rel) / 8.0, 0.0, 1.0)

    # Protect sibilants: high-frequency dominated and not buried in the noise floor.
    sib = (hf_ratio > 0.60) & (rel > -52.0)
    prot = sib.copy()
    dilate = max(1, int(round(0.030 * sample_rate / hop)))
    for shift in range(1, dilate + 1):
        prot[shift:] |= sib[:-shift]
        prot[:-shift] |= sib[shift:]
    protect = prot.astype(np.float64)

    # Slow entry into a gap (release ~70 ms) and fast exit back to speech (attack ~8 ms).
    slow = float(np.exp(-hop / (0.070 * sample_rate)))
    fast = float(np.exp(-hop / (0.003 * sample_rate)))
    smoothed = np.zeros_like(gap)
    prev = 0.0
    for i, target in enumerate(gap):
        coef = slow if target > prev else fast
        prev = coef * prev + (1.0 - coef) * float(target)
        smoothed[i] = prev
    amount = smoothed * (1.0 - protect)

    depth = np.clip((-34.0 - rel) / 20.0, 0.0, 1.0)
    gain_db = -16.0 * amount * (0.40 + 0.60 * depth)
    gain = 10.0 ** (gain_db / 20.0)

    shelf = np.clip((freqs - 3600.0) / 1200.0, 0.0, 1.0)
    shelf = shelf * shelf * (3.0 - 2.0 * shelf)
    hf_gain = 10.0 ** ((-18.0 * amount)[None, :] * shelf[:, None] / 20.0)

    # Generated fricatives carry an unnatural metallic shelf above ~8 kHz
    # (about -30 dB re peak, vs below -60 dB in the reference recordings).
    # Attenuate only that upper shelf, and only on high-frequency-dominant frames,
    # so the 4-7 kHz body of s, sh, z and f stays intact.
    screech = np.clip((hf_ratio - 0.35) / 0.25, 0.0, 1.0)
    screech = np.where(hi_db > -46.0, screech, 0.0)
    top = np.clip((freqs - 8000.0) / 700.0, 0.0, 1.0)
    top = top * top * (3.0 - 2.0 * top)
    top_gain = 10.0 ** ((-22.0 * screech)[None, :] * top[:, None] / 20.0)
    hf_gain = hf_gain * top_gain

    _, y = istft(
        spec * gain[None, :] * hf_gain,
        fs=sample_rate, window="hann", nperseg=n_fft,
        noverlap=n_fft - hop, boundary=True,
    )
    y = np.asarray(y[: len(x)], dtype=np.float32)
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y


def time_stretch(wav, sample_rate: int, speed: float):
    """Pitch- and formant-preserving time-stretch on a 1-D float32 waveform.

    Returns (stretched_wav, method_name). When speed == 1.0, returns wav unchanged.
    """
    import numpy as np
    import soundfile as sf

    speed = float(speed)
    if not (MIN_SPEED <= speed <= MAX_SPEED):
        raise ValueError(f"speed must be between {MIN_SPEED} and {MAX_SPEED}, got {speed}")
    if abs(speed - 1.0) < 1e-4 or len(wav) == 0:
        return np.asarray(wav, dtype=np.float32), "none"

    wav = np.asarray(wav, dtype=np.float32)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        with tempfile.TemporaryDirectory(prefix="era_speed_") as td:
            inp = Path(td) / "in.wav"
            out = Path(td) / "out.wav"
            sf.write(str(inp), wav, sample_rate, subtype="FLOAT")
            for method, flt in [
                ("ffmpeg_rubberband", f"rubberband=tempo={speed:.6f}:pitch=1.0:formant=preserved"),
                ("ffmpeg_atempo", f"atempo={speed:.6f}"),
            ]:
                res = subprocess.run(
                    [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                     "-i", str(inp), "-af", flt, "-ar", str(sample_rate), "-ac", "1",
                     "-c:a", "pcm_f32le", str(out)],
                    capture_output=True, text=True,
                )
                if res.returncode == 0 and out.is_file() and out.stat().st_size > 44:
                    stretched, _ = sf.read(str(out), dtype="float32")
                    peak = float(np.max(np.abs(stretched))) if len(stretched) else 0.0
                    if peak > 0.99:
                        stretched = stretched * (0.99 / peak)
                    return stretched.astype(np.float32), method

    import librosa
    stretched = librosa.effects.time_stretch(wav, rate=speed).astype(np.float32)
    peak = float(np.max(np.abs(stretched))) if len(stretched) else 0.0
    if peak > 0.99:
        stretched = stretched * (0.99 / peak)
    return stretched, "librosa"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def synthesize(voice: str, text: str, out: Path, seed: int = DEFAULT_SEED, release: str | None = None,
               voices_dir: Path = DEFAULT_VOICES_DIR, n_threads: int = 4, apply_fixed: bool = True,
               use_cached_voice: bool = True, speed: float | None = None, dehiss_enabled: bool = True) -> dict:
    import contextlib
    import warnings
    import numpy as np
    import soundfile as sf

    if not text or not text.strip():
        raise ValueError("text is empty")
    if not 0 <= int(seed) < 2**64:
        raise ValueError("seed must be from 0 to 2**64 - 1")
    entry = resolve_voice(Path(voices_dir), voice)
    eff_speed = float(entry.get("default_speed", 1.0)) if speed is None else float(speed)
    if not (MIN_SPEED <= eff_speed <= MAX_SPEED):
        raise ValueError(f"speed must be between {MIN_SPEED} and {MAX_SPEED}, got {eff_speed}")
    transcript = entry["_ref_txt"].read_text(encoding="utf-8").strip()
    NeuTTSMini = import_neutts()
    release_dir = find_release(release)

    with contextlib.ExitStack() as stack:
        model_dir, settings = prepare_release_dir(release_dir, apply_fixed, stack)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tts = NeuTTSMini(str(model_dir), language="sw", seed=int(seed), n_threads=n_threads,
                             neural_engine="off", watermark=False, telemetry=False)
            voice_source = "ref_wav"
            cached = entry["_voice_file"]
            # Saved voice encodings depend on the release's backbone. Re-encode
            # the reference for another release when its voice encoder is present.
            cache_backbone = entry.get("voice_file_backbone_sha256")
            if (use_cached_voice and cached.is_file() and cache_backbone
                    and entry["_ref_wav"].is_file()
                    and (release_dir / RELEASE_FILES[2]).is_file()
                    and sha256(release_dir / RELEASE_FILES[0]) != cache_backbone):
                use_cached_voice = False
            if use_cached_voice and cached.is_file():
                tts.add_voice(entry["name"], str(cached), transcript, language="sw")
                voice_source = "voice.mtv"
            else:
                tts.add_voice(entry["name"], str(entry["_ref_wav"]), transcript, language="sw")
            wav = tts.infer(text.strip(), entry["name"], language="sw")
            tts.close()

    wav = np.asarray(wav, dtype=np.float32)
    # Clean gaps after time-stretching. Doing it before Rubber Band changed
    # speech-frame levels by several dB once the waveform was stretched.
    wav, speed_method = time_stretch(wav, SAMPLE_RATE, eff_speed)
    if dehiss_enabled:
        wav = dehiss(wav, SAMPLE_RATE)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), wav, SAMPLE_RATE, subtype="PCM_16")
    rms = float(np.sqrt(np.mean(np.asarray(wav, dtype=np.float64) ** 2))) if len(wav) else 0.0
    return {
        "voice": entry["name"],
        "seed": int(seed),
        "speed": round(eff_speed, 3),
        "speed_method": speed_method,
        "dehiss": bool(dehiss_enabled),
        "out": str(out),
        "duration_s": round(len(wav) / SAMPLE_RATE, 3),
        "rms_dbfs": round(20 * np.log10(rms + 1e-10), 2),
        "voice_source": voice_source,
        "release": str(release_dir),
        "settings": settings,
        "sha256": sha256(out),
        "warnings": [str(w.message) for w in caught],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Synthesize Tanzanian Swahili speech with an Era preset voice.")
    ap.add_argument("--voice", default=None, help=f"preset voice name (default: default_voice in voices.json, or {DEFAULT_VOICE}; see --list-voices)")
    ap.add_argument("--text", help="Swahili text to speak (at most ~30 s of audio)")
    ap.add_argument("--out", help="output WAV path (24 kHz mono PCM16)")
    ap.add_argument("--seed", type=int, default=None, help=f"random seed (default: the voice's recommended seed, else {DEFAULT_SEED})")
    ap.add_argument("--speed", type=float, default=None,
                    help=f"speaking speed multiplier ({MIN_SPEED}-{MAX_SPEED}; default: the voice's default_speed in voices.json). "
                         "Applied via formant-preserving Rubber Band time-stretching because libneutts has no native speed control.")
    ap.add_argument("--release", default=None, help="Era release folder with the GGUF files (or ERA_RELEASE)")
    ap.add_argument("--voices-dir", default=str(DEFAULT_VOICES_DIR), help="voice bank folder containing voices.json")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (does not change the output)")
    ap.add_argument("--no-fixed-settings", action="store_true", help="use the release's own GGUF settings instead of the fixed Era defaults")
    ap.add_argument("--from-ref-wav", action="store_true", help="encode voices/<name>/ref.wav instead of loading the cached voice.mtv")
    ap.add_argument("--no-dehiss", action="store_true", help="disable the default gap cleanup that removes screechy high-frequency tails between words")
    ap.add_argument("--list-voices", action="store_true", help="list preset voices and exit")
    ap.add_argument("--json", action="store_true", help="print a JSON summary")
    args = ap.parse_args(argv)

    voices_dir = Path(args.voices_dir)
    if args.list_voices:
        index = load_voice_index(voices_dir)
        for v in index["voices"]:
            sp = v.get("default_speed", 1.0)
            print(f"{v['name']:10s} {v['gender']:6s} {v.get('license', ''):12s} seed={v.get('recommended_seed', DEFAULT_SEED)} speed={sp:.2f}  {v.get('description', '')}")
        return 0
    missing = [k for k in ("text", "out") if not getattr(args, k)]
    if missing:
        ap.error("missing required arguments: " + ", ".join("--" + m for m in missing))
    if args.speed is not None and not (MIN_SPEED <= args.speed <= MAX_SPEED):
        ap.error(f"--speed must be between {MIN_SPEED} and {MAX_SPEED}")

    try:
        if args.voice is None:
            args.voice = load_voice_index(voices_dir).get("default_voice", DEFAULT_VOICE)
        entry = resolve_voice(voices_dir, args.voice)
    except (KeyError, FileNotFoundError) as e:
        ap.error(str(e.args[0]) if e.args else str(e))
    seed = args.seed if args.seed is not None else int(entry.get("recommended_seed", DEFAULT_SEED))
    info = synthesize(args.voice, args.text, Path(args.out), seed=seed, release=args.release,
                      voices_dir=voices_dir, n_threads=args.threads, apply_fixed=not args.no_fixed_settings,
                      use_cached_voice=not args.from_ref_wav, speed=args.speed,
                      dehiss_enabled=not args.no_dehiss)
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print(f"wrote {info['out']} | voice={info['voice']} seed={info['seed']} speed={info['speed']} ({info['speed_method']}) "
              f"{info['duration_s']} s {info['rms_dbfs']} dBFS | sha256={info['sha256'][:16]}")
        if info["rms_dbfs"] < -45:
            print("warning: output is near-silent; try another --seed", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
