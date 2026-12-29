# Era — Lightweight Tanzanian Swahili TTS

**Era** is a lightweight, CPU-friendly Tanzanian Swahili (`sw`) text-to-speech model fine-tuned from [Neuphonic NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1) (37M looped causal transformer + rectified-flow head, 24 kHz MiniDec decoder, Q8_0 GGUF ~128 MB total). It supports zero-shot voice cloning and four built-in Tanzanian preset voices.

## Results (Measured)

Evaluated with `faster-whisper-medium` (`float32`, `language="sw"`) on matched unseen-speaker clips:

| Release | Best Val Loss | Protocol CER (n=8) | Extended CER (n=96) | Extended CER (non-silent, n=92) | 10-Seed Silence Rate (248 clips) | Preset Voices Silence (96 clips) |
|---|---:|---:|---:|---:|---:|---:|
| **Era v2 (fixed CFG, current best)** | 1.6315 | **5.16%** | **13.26%** | **11.91%** | **1.61%** (4/248) | **0.0%** (0/96) |
| Era v3 (R2 polish) | 1.6256 | 6.46% | 17.02% | 13.41% | 3.63% fixed / 6.45% exported | 0.0% (0/96) |
| Era v4 (in training) | — | — | — | — | Target <1% (data & ref pause fixes) | — |

Fixed inference settings (baked into GGUF metadata): `steps=6`, `temp=0.3`, `voice=0.5`, `text=1.3` (v4 exports `temp=0.35`, `voice=0.65`).

## Preset Voices

| Voice | Gender | Style / Pitch | Default Speed | CER (seed 42) | License |
|---|---|---|---:|---:|---|
| `neema` | female | Warm, natural pace (~229 Hz) | `1.05` | 5.4% | CC BY-SA 4.0 |
| `asha` | female | Clear, steady (~211 Hz) | `0.90` | 6.8% | CC0 1.0 |
| `baraka` | male | Deep, articulate (~153 Hz) | `1.10` | 3.5% | CC0 1.0 |
| `juma` | male | Bright, expressive (~180 Hz) | `1.04` | 4.1% | CC0 1.0 |

See [`voices/README.md`](voices/README.md) for reference clips, cached `.mtv` files, and attribution.

## Getting the Model

1. Accept the base license at [`neuphonic/neutts-mini-1`](https://huggingface.co/neuphonic/neutts-mini-1) (for base weights / training) and obtain an Era release folder containing:
   `neutts-backbone-q8_0.gguf`, `neutts-decoder-q8_0.gguf`, `neutts-voice-encoder-q8_0.gguf`, and `config.json`.
2. Build or install the Swahili-patched `neutts` runtime (see `patches/neutts-swahili.patch` and `patches/neutts-silence-guard.patch`).
3. Point `ERA_RELEASE=/path/to/release_sw` (or pass `--release`).

## Quick Inference

### CLI (fastest way to use preset voices + speed control)

```bash
python scripts/era_tts.py --list-voices
python scripts/era_tts.py --voice neema --text "Habari za leo, karibu Tanzania." --out neema.wav
python scripts/era_tts.py --voice baraka --text "Mvua kubwa inatarajiwa kunyesha." --speed 1.15 --out baraka.wav
python scripts/era_tts.py --voice neema --text "Habari za leo, karibu Tanzania." --no-dehiss --out neema_raw.wav
```

### Python (reusing one loaded model for fast batch synthesis)

```python
import soundfile as sf
from neutts import NeuTTSMini

tts = NeuTTSMini("/path/to/release_sw", language="sw", seed=42, n_threads=4, neural_engine="off", watermark=False)
tts.add_voice("neema", "voices/neema/voice.mtv", open("voices/neema/ref.txt").read().strip(), language="sw")

wav = tts.infer("Karibu Tanzania, nchi yenye amani na lugha nzuri ya Kiswahili.", speaker="neema", language="sw")
sf.write("out.wav", wav, tts.sample_rate, subtype="PCM_16")
tts.close()
```

> **Gap cleanup:** `scripts/era_tts.py` removes screechy high-frequency energy from low-energy gaps between words by default, after any speed stretch. Sibilants (s, sh, z, f) are protected. Pass `--no-dehiss` to disable it.

> **Pace & emotion notes:** `libneutts` has no native speed or emotion API. `scripts/era_tts.py --speed` (`0.7–1.5`) applies formant-preserving Rubber Band time-stretching on the 24 kHz waveform. For expressive styles (calm, newsreader, excited), enroll separate 5–8 s expressive reference clips as `.mtv` voices.

## Fine-Tuning Process

Training runs on a free Kaggle T4 GPU (estimated **~50–70 min** end-to-end) using [`notebooks/era_v4_t4.ipynb`](notebooks/era_v4_t4.ipynb) and the [`neutts-mini-1-finetune`](https://github.com/ekremcet/neutts-mini-1-finetune) toolkit:

1. **Data cleaning during packing**: VAD-trim edges to ≤ 0.12 s, cap internal pauses > 0.35 s to 0.30 s, filter speaking-rate outliers (< 3.2 or > 8.0 active syll/s) and high-silence clips (> 35%), drop slow/silent outlier speakers, and cap per-speaker clips at 2,500 for balanced pacing.
2. **Backbone fine-tuning**: Swahili added as language index 9 (`r50 = 3.83`), R1 `lr = 3.5e-5` (up to 2,400 steps), optional R2 MiniDec perceptual polish `lr = 1.2e-5` (up to 1,200 steps, kept only if val loss strictly improves), zero event label smoothing, mild dropout (`drop-ref = 0.03`, `drop-text = 0.10`), eval every 150 steps, automatic early stopping (`patience = 4`), and interrupt-safe best-checkpoint pinning.
3. **Export & verification**: Q8_0 GGUF export with silence-robust CFG defaults and an automatic 24-sentence × 3-seed (72-clip) silence check.

Detailed dataset preparation scripts and Kaggle setup notes live in [`docs/pipeline_notes.md`](docs/pipeline_notes.md) and [`docs/kaggle_guide.md`](docs/kaggle_guide.md).

## Data Used

| Source | Raw Cleaned Clips | Hours | Speakers | License |
|---|---:|---:|---:|---|
| [Sartify Kiswahili ASR Challenge Eval](https://huggingface.co/datasets/sartifyllc/kiswahili-asr-challenge-eval) | 2,669 train + 89 val | 4.27 | 570 | CC BY-SA 4.0 |
| Mozilla Common Voice 27.0 `sw-baratz` ([geraldamasi/common-voice-27-swahili](https://huggingface.co/datasets/geraldamasi/common-voice-27-swahili)) | 11,015 train + 115 val | 13.02 | 11 | CC0 1.0 |
| Mozilla Common Voice 27.0 `sw-sanifu` ([geraldamasi/common-voice-27-swahili](https://huggingface.co/datasets/geraldamasi/common-voice-27-swahili)) | 824 train + 186 val | 1.32 | 24 | CC0 1.0 |
| **Total (pre-v4 filtering)** | **14,508 train + 390 val** | **18.61** | **605** | — |

## License

- **Era weights & derivative model**: [NeuTTS Open License 1.1](licenses/NeuTTS-Open-License-1.1.txt) (voice encoder: Apache 2.0).
- **Fine-tuning toolkit**: [MIT](licenses/neutts-mini-1-finetune-MIT.txt).
- **Repository code & scripts**: MIT.
