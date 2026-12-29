# Era

Era is a text-to-speech model for natural Tanzanian Swahili, fine-tuned from [Neuphonic's NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1). It supports voice cloning from a short reference recording. This repository contains the dataset preparation pipeline, the Kaggle T4 training notebook, and the Swahili runtime patch. Training uses the [NeuTTS Mini 1 fine-tuning toolkit](https://github.com/ekremcet/neutts-mini-1-finetune).

The pipeline passed a local end-to-end smoke test on 90 clips, including audit, alignment, short training, and Q8_0 GGUF export. Model weights, audio, and datasets are stored outside Git.

## Dataset

The initial cleaned corpus contains **14,898 clips, 18.61 hours, and 605 speakers**.

| Source | Clips | Hours | Speakers | License |
|---|---:|---:|---:|---|
| [Sartify Kiswahili ASR challenge evaluation set](https://huggingface.co/datasets/sartifyllc/kiswahili-asr-challenge-eval) | 2,758 | 4.27 | 570 | CC BY-SA 4.0 |
| Common Voice 27.0 `sw-baratz` (Mainland Tanzania), from [geraldamasi/common-voice-27-swahili](https://huggingface.co/datasets/geraldamasi/common-voice-27-swahili) | 11,130 | 13.02 | 11 | CC0 1.0 |
| Common Voice 27.0 `sw-sanifu` (Standard Swahili), same source | 1,010 | 1.33 | 24 | CC0 1.0 |
| **Total** | **14,898** | **18.61** | **605** | |

- `train.jsonl`: 14,508 clips, 18.03 hours, 597 speakers.
- `val.jsonl`: 390 clips, 0.58 hours, 8 held-out speakers (4 male, 4 female), with no speaker overlap with training.

Sartify has no speaker labels, so its clips are clustered using WeSpeaker CAM++ embeddings (average-linkage clustering, cosine distance threshold 0.45). Gender labels are estimated from median YIN pitch, with two declared Common Voice labels restored manually. Sartify speaker counts are therefore estimates.

Audio is 24 kHz mono PCM16 WAV, 1.5–15 seconds per clip. Leading and trailing silence is trimmed with 150 ms padding, and peaks are normalized to −1 dB. Clips with an SNR proxy below 16 dB are removed; the median SNR is 29.8 dB. Every retained speaker has multiple clips and a 3–7 second reference clip. Text is normalized to Unicode NFC with ASCII apostrophes, punctuation is preserved, and transcripts containing digits are discarded.

Two Common Voice speakers account for roughly 12 hours. Training therefore uses balanced sampling across speakers and a 50% male sampling share.

## Base model audit

On the 390 validation transcripts, the base tokenizer had **`unk_frac = 0.0`**, and the verified Swahili timing parameter was **`r50 = 3.83`**. The exported model adds `sw` at language index 9.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Prepare the dataset

Run commands from the repository root. Data is stored in `data/` by default. Set `ERA_DATA_DIR` to use another directory. Git does not track this data.

```bash
python scripts/download_data.py
python scripts/audit_raw.py

# Sartify: filter, embed with CAM++, cluster speakers, and export
python scripts/process_sartify.py
python scripts/export_sartify.py

# Common Voice 27.0
python scripts/process_cv27.py

# Final SNR filtering and speaker-disjoint split
python scripts/check_post_trim_snr.py
python scripts/build_final_manifests.py

# Package into a few files for Kaggle
python scripts/pack_parquet.py --output-dir data/parquet
```

The download script for Common Voice downloads the full archive and extracts only the selected clips. If you already have an extracted Common Voice corpus, run `python scripts/select_cv27.py --help`. That candidate-selection step was originally run interactively and has been reconstructed; rebuilding may produce slightly different counts.

Each final manifest row contains `id`, `audio_path`, `text`, `speaker_id`, `gender`, `source`, and `snr_proxy_db`. The final filtering step deletes rejected WAV files produced by the earlier processing steps.

## Train on Kaggle

1. Upload the files in `data/parquet/` as a private Kaggle dataset named `tanzanian-swahili-tts-parquet`.
2. Import [notebooks/era_neutts_mini_1_swahili_t4.ipynb](notebooks/era_neutts_mini_1_swahili_t4.ipynb), attach the dataset, select **GPU T4** and enable **Internet**.
3. Optionally set `SMOKE_TEST = True` for a short check.
4. Set `SMOKE_TEST = False` and run **Save Version → Save & Run All (Commit)**.

The notebook runs the base-model audit, MMS forced alignment and latent packing, 12,000 steps of backbone training, and an optional 2,000-step perceptual refinement. It then averages the selected checkpoints, exports Q8_0 GGUF files, builds the patched runtime, and synthesizes two Swahili samples. See the [Kaggle guide](docs/kaggle_guide.md).

## Era v2

[notebooks/era_v2_t4.ipynb](notebooks/era_v2_t4.ipynb) retrains from the base model to address v1 overfitting: v1 used a learning rate of 1e-4, reached its best validation loss at step 1,500, and then worsened, while its checkpoint pruner deleted the best checkpoint. v1 remains available as a baseline. Attach `edgargulay/tanzanian-swahili-tts-parquet`; v2 defaults to `/kaggle/input/datasets/edgargulay/tanzanian-swahili-tts-parquet` and retains automatic detection.

| Setting | Round 1 | Round 2 |
|---|---:|---:|
| Starting weights | Base NeuTTS Mini 1 | EMA weights of best Round 1 |
| Learning rate | 3e-5 | 1e-5 |
| Maximum steps | 4,000 | 2,000 |
| Warmup steps | 150 | 150 |
| Periodic save / validation | Every 500 / 250 steps | Every 500 / 250 steps |
| Pinned best checkpoint | `/kaggle/working/best_r1/` | `/kaggle/working/best_r2/` |

Round 2 uses one third of the Round 1 learning rate to add perceptual refinement without restarting overfitting. Both rounds use `--drop-ref-p 0.10 --drop-text-p 0.15 --ev-label-smoothing 0.05`, checked against the toolkit's actual arguments before training. The upstream toolkit recommends a reference dropout of 0.05 and notes that event label smoothing hurt timing accuracy, so compare the resulting audio with v1. Validation disables dropout and label smoothing, as in v1.

The notebook parses `[val step N] loss=...` from the trainer. In addition to periodic saves, the trainer saves whenever validation reaches a new minimum, including between 500-step saves, so the lowest validation loss always has a matching checkpoint. The notebook copies that checkpoint before pruning and retains the last two checkpoints in each run directory. Each round stops after four consecutive validations without improvement. Training also stops after 10.5 hours to leave time for export within Kaggle's 12-hour limit.

The release in `/kaggle/working/release_sw/` exports a single checkpoint: the best Round 2 checkpoint if its validation loss is lower than the best Round 1 checkpoint, otherwise the best Round 1 checkpoint. The selected round and step are recorded in `release_sw/era_selection.json`. Evaluation samples use this release. Round 2's perceptual STFT and Mel terms are not part of the validation loss, so use the audio samples as well when comparing models.

Validate the notebook and checkpoint logic with:

```bash
python -m pytest -q tests/test_era_v2.py
```

## Swahili runtime

The [Swahili runtime patch](patches/neutts-swahili.patch) adds `language="sw"` to Neuphonic's C++ runtime and passes non-empty Swahili text through directly. The runtime does not spell out Swahili numbers, so write numbers as words in synthesis text. The Kaggle notebook applies the same patch automatically.

```bash
git clone https://github.com/neuphonic/neutts.git third_party/neutts
python scripts/patch_runtime.py third_party/neutts
pip install scikit-build-core cmake ninja
pip install third_party/neutts
```

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | Download, audit, cleaning, speaker clustering, splitting, Parquet packing, and runtime patching |
| `notebooks/` | Kaggle T4 fine-tuning notebooks (v1 and v2) |
| `tests/` | Notebook and checkpoint-selection tests |
| `patches/` | Swahili patch for the NeuTTS runtime |
| `docs/` | Kaggle usage guide |
| `licenses/` | Upstream license texts |

## License and attribution

Era is a derivative fine-tune of **NeuTTS Mini 1 by Neuphonic Limited**. The base model and its derivatives are distributed under the [NeuTTS Open License 1.1](licenses/NeuTTS-Open-License-1.1.txt), which permits research use and limited commercial use and requires a paid license for commercial deployments above its revenue threshold. Any distribution of Era weights or modified NeuTTS runtime code must retain the upstream license and attribution notices and mark modified files. See the [upstream third-party notices](https://huggingface.co/neuphonic/neutts-mini-1/blob/main/THIRD_PARTY_NOTICES.md) for components such as Qwen3-TTS.

The [fine-tuning toolkit](https://github.com/ekremcet/neutts-mini-1-finetune) by Ekrem Cetinkaya is [MIT licensed](licenses/neutts-mini-1-finetune-MIT.txt). Training data comes from Sartify (CC BY-SA 4.0) and Mozilla Common Voice (CC0 1.0); speaker clustering uses [WeSpeaker CAM++](https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus). Review these terms before redistributing datasets or model weights.
