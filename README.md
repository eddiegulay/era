# Era — Lightweight Tanzanian Swahili TTS

**Era v6** is a lightweight, CPU-friendly Tanzanian Swahili (`sw`) text-to-speech model fine-tuned from [Neuphonic NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1) (37M looped causal transformer + rectified-flow head, 24 kHz MiniDec decoder). It supports zero-shot voice cloning and four built-in voices: **Jasmine**, **Lily**, **Magnolia** and **Gardenia** (default: Jasmine).

Era v6 is a release candidate and has not been published yet.

## Results

Held-out evaluation on 36 clips, v6 voices run:

| Model | MMS CER (lower is better) | UTMOS (higher is better) | F0 std, semitones (higher is better) |
|---|---:|---:|---:|
| **Era v6, 8-bit** | **1.70%** | **4.041** | **2.459** |
| Era v5, 8-bit | 1.81% | 4.039 | 2.332 |

The improvement over v5 is small. Earlier v5 figures in the v5 notes used a different test set and are not comparable with this table.

## Fine-Tuning

1. **Data preparation** (private pipeline notebook, not included here): segment, score and filter clips for noise, quality, speaker consistency and transcript agreement, then build speaker-disjoint train/validation/test splits.
2. **Training** on Kaggle T4 GPUs with [`neutts-mini-1-finetune`](https://github.com/ekremcet/neutts-mini-1-finetune) ([training notebook](notebooks/era_v6_t4.ipynb)). Era v6 starts from the Era v5 weights and compares learning rates `5e-5` and `1e-4`, evaluating every 100 steps with early stopping. The selected checkpoint is **`v6r2_v5init_lr5e-5@400`**. Podcast speech is sampled at 80% to favour expressive delivery.
3. **Voices and export** ([voices notebook](notebooks/era_v6_voices.ipynb)): builds reference voices and blends from the trained checkpoint, checks each voice for naturalness, intelligibility, expressiveness and gender consistency, and exports the 8-bit and compressed releases. Only voices that pass every check are released. Inference uses `steps=6`, `temp=0.35`, `voice=0.6` and `text=1.3`.

Older notebooks for v2–v5 are in [`notebooks/`](notebooks/). See [`docs/kaggle_guide.md`](docs/kaggle_guide.md) for Kaggle setup.

## Data

Era v6 was fine-tuned on about 4.1 hours of cleaned Tanzanian Swahili: conversational podcast speech plus Mozilla Common Voice 27.0 Swahili ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)). The podcast recordings are private and are not distributed. Training used 41 speakers; validation and test speakers are held out.

## Voices

| Voice | Gender | Type | Default speed |
|---|---|---|---:|
| `jasmine` (default) | male | single speaker | 1.08 |
| `lily` | female | single speaker | 1.08 |
| `magnolia` | male | single speaker | 0.95 |
| `gardenia` | male | blend of speakers | 1.08 |

The v6 voice files are in [`voices/v6/`](voices/v6/). Each folder has the cached `voice.mtv` encoding, the reference transcript and metadata. The reference recordings themselves come from private podcast audio and are not included. The earlier v5 voices Asha, Baraka and Juma remain in [`voices/`](voices/).

## Getting the Model

- **Recommended:** Era v6 `release_8bit/` (8-bit GGUF).
- **Optional:** compressed `release_sw/` (about 28 MB backbone, shortened Swahili vocabulary).

Model files are not stored in this repository. Build the Swahili runtime as described in [`patches/README.md`](patches/README.md).

## Usage

```python
import soundfile as sf
from neutts import NeuTTSMini

tts = NeuTTSMini("release_8bit", language="sw", seed=42, n_threads=4, neural_engine="off", watermark=False)
tts.add_voice("lily", "voices/v6/lily/voice.mtv", open("voices/v6/lily/ref.txt").read().strip(), language="sw")
wav = tts.infer("Habari za leo, karibu Tanzania.", speaker="lily", language="sw")
sf.write("lily.wav", wav, tts.sample_rate, subtype="PCM_16")
tts.close()
```

The command-line tool [`scripts/era_tts.py`](scripts/era_tts.py) still targets the v5 voice bank by default; pass `--voices-dir voices/v6` and `--release` to use v6.

## License

- **Era weights & derivative model**: [NeuTTS Open License 1.1](licenses/NeuTTS-Open-License-1.1.txt) (voice encoder: Apache 2.0).
- **Fine-tuning toolkit**: [MIT](licenses/neutts-mini-1-finetune-MIT.txt).
- **Repository code & scripts**: MIT.
