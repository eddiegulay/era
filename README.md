# Era — Lightweight Tanzanian Swahili TTS

**Era v5** is a lightweight, CPU-friendly Tanzanian Swahili (`sw`) text-to-speech model fine-tuned from [Neuphonic NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1) (37M looped causal transformer + rectified-flow head, 24 kHz MiniDec decoder). It supports zero-shot voice cloning and three built-in Tanzanian preset voices: **Asha**, **Baraka**, and **Juma** (default).

## Results

| Model | MMS CER, 96 clips (lower is better) | UTMOS (higher is better) |
|---|---:|---:|
| **Era v5, 8-bit (recommended)** | — | **3.27** with previous references; **3.43** with current references |
| Era v5, compressed | **4.23%** | 3.17 with current references |
| Era v4 | 5.05% | 3.12 |

UTMOS is predicted naturalness from a separate diagnostic test of 18 clips (three voices × six sentences). The voices still sound somewhat like read speech.

## Fine-Tuning

1. **Data cleaning** ([notebook](notebooks/era_v5_data_ready.ipynb)): remove noisy, muffled, cut-off, or misaligned clips, duplicates, and test-set sentences; trim silence, normalize loudness, and repair transcripts.
2. **Training** on Kaggle T4 GPUs with [`neutts-mini-1-finetune`](https://github.com/ekremcet/neutts-mini-1-finetune): compare learning rates and speaker sampling, limiting any speaker to 20% of training draws. The selected checkpoint is **`e_even_3e-4@1000`**: even speaker sampling, learning rate `3e-4`, step 1000.
3. **Export** ([v5 export notebook](notebooks/era_v5_t4.ipynb)): this notebook loads the model trained in an earlier v5 run and produces the 8-bit and compressed releases. Inference uses `steps=6`, `temp=0.35`, `voice=0.65`, and `text=1.3`.

Older training notebooks are in [`notebooks/`](notebooks/). See [`docs/kaggle_guide.md`](docs/kaggle_guide.md) for Kaggle setup and [`docs/pipeline_notes.md`](docs/pipeline_notes.md) for dataset preparation.

## Data

Cleaning kept **10,057 of 14,508 training clips (11.42 hours, 117 speakers)**.

| Source | Kept / original training clips | License |
|---|---:|---|
| [Sartify Kiswahili ASR Challenge Eval](https://huggingface.co/datasets/sartifyllc/kiswahili-asr-challenge-eval) | 387 / 2,669 | CC BY-SA 4.0 |
| Mozilla Common Voice 27.0 `sw-baratz` ([source](https://huggingface.co/datasets/geraldamasi/common-voice-27-swahili)) | 9,226 / 11,015 | CC0 1.0 |
| Mozilla Common Voice 27.0 `sw-sanifu` ([source](https://huggingface.co/datasets/geraldamasi/common-voice-27-swahili)) | 444 / 824 | CC0 1.0 |

Validation uses 221 cleaned clips from 8 unseen speakers.

## Getting the Model

- **Recommended:** Era v5 `release_8bit/` (8-bit GGUF, about 128 MB in total).
- **Optional:** compressed `release_sw/` (27.8 MB backbone), with slightly lower naturalness (UTMOS 3.17 with the current references).

The base weights are available at [`neuphonic/neutts-mini-1`](https://huggingface.co/neuphonic/neutts-mini-1). Each Era release contains the backbone, decoder, and voice encoder `.gguf` files and `config.json`. Build the Swahili runtime as described in [`patches/README.md`](patches/README.md), then set `ERA_RELEASE=/path/to/release_8bit` (or pass `--release`).

## Usage

```bash
python scripts/era_tts.py --list-voices
python scripts/era_tts.py --text "Habari za leo, karibu Tanzania." --out juma.wav
python scripts/era_tts.py --voice asha --text "Habari za leo, karibu Tanzania." --out asha.wav
python scripts/era_tts.py --voice baraka --text "Mvua kubwa inatarajiwa kunyesha." --speed 1.15 --out baraka.wav
```

| Voice | Gender | Default speed |
|---|---|---:|
| `asha` | female | 0.90 |
| `baraka` | male | 1.10 |
| `juma` (default) | male | 1.04 |

`--speed` accepts `0.7–1.5`. The CLI removes noise in the gaps between words by default; use `--no-dehiss` to disable this. See [`voices/README.md`](voices/README.md) for reference clips and attribution.

For fast batch synthesis, reuse one loaded model:

```python
import soundfile as sf
from neutts import NeuTTSMini

tts = NeuTTSMini("/path/to/release_8bit", language="sw", seed=42, n_threads=4, neural_engine="off", watermark=False)
tts.add_voice("juma", "voices/juma/voice.mtv", open("voices/juma/ref.txt").read().strip(), language="sw")

wav = tts.infer("Karibu Tanzania, nchi yenye amani na lugha nzuri ya Kiswahili.", speaker="juma", language="sw")
sf.write("out.wav", wav, tts.sample_rate, subtype="PCM_16")
tts.close()
```

## License

- **Era weights & derivative model**: [NeuTTS Open License 1.1](licenses/NeuTTS-Open-License-1.1.txt) (voice encoder: Apache 2.0).
- **Fine-tuning toolkit**: [MIT](licenses/neutts-mini-1-finetune-MIT.txt).
- **Repository code & scripts**: MIT.
