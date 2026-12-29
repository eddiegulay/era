# Era: Kaggle T4 Fine-Tuning Guide

This guide describes fine-tuning [`neuphonic/neutts-mini-1`](https://huggingface.co/neuphonic/neutts-mini-1) on Era's cleaned Tanzanian Swahili dataset (**14,898 clips, 18.61 h, 605 speakers**).

## 1. Upload the Dataset to Kaggle

1. Prepare the dataset as described in the [project README](../README.md), then pack it:

   ```bash
   python scripts/pack_parquet.py --dataset-dir data --output-dir data/parquet
   ```

   The initial dataset produces 9 shards (8 training shards and 1 validation shard), about 3.2 GB in total.
2. Go to [kaggle.com/datasets](https://www.kaggle.com/datasets) → **New Dataset**.
3. Upload all `train_*.parquet` and `val*.parquet` files. Prefer Parquet over a ZIP of thousands of WAV files: Kaggle was slow to unpack the original archive. The notebook also supports raw WAV datasets and ZIP archives as a fallback.
4. Name the dataset **`tanzanian-swahili-tts-parquet`** and keep it **Private**. The notebook also auto-detects matching dataset directories under `/kaggle/input`, including `/kaggle/input/datasets/<user>/<slug>`.

## 2. Import and Configure the Notebook

1. Go to [kaggle.com/code](https://www.kaggle.com/code) → **New Notebook** → **File → Import Notebook**.
2. Upload [`notebooks/era_neutts_mini_1_swahili_t4.ipynb`](../notebooks/era_neutts_mini_1_swahili_t4.ipynb).
3. In the notebook options:
   - **Add Input:** Add your `tanzanian-swahili-tts-parquet` dataset.
   - **Accelerator:** Select **`GPU T4`** or **`GPU T4 x2`**. Do not pick P100, which has no FP16 Tensor Cores.
   - **Internet:** Turn **On**.
4. Optional but recommended: accept the license on [`neuphonic/neutts-mini-1`](https://huggingface.co/neuphonic/neutts-mini-1), then go to **Add-ons → Secrets** and add your Hugging Face token as `HF_TOKEN`. Without `HF_TOKEN`, the notebook falls back to `lunahr/neutts-mini-1-ungated`.

## 3. Run Headless

- **Quick sanity check (optional):** Set `SMOKE_TEST = True` in Cell 1 and run interactively (about 3 minutes).
- **Full run:** Keep `SMOKE_TEST = False`, then click **Save Version → Save & Run All (Commit)**.
  - Interactive sessions time out when idle. **Save & Run All** runs headless for up to **12 hours**, even if the browser is closed.
  - The notebook's initial estimate is roughly **6–8 hours** on T4: 10–18 minutes for alignment and packing, 4–6 hours for Round 1, 45–75 minutes for Round 2, and a few minutes for export and evaluation. Use the live step timings for a better estimate.
  - Automatic checkpoint pruning keeps `/kaggle/working` to roughly **2–3 GB**, below Kaggle's 20 GB output limit.

### First full run observations

On the first Kaggle T4 x2 run, alignment retained **14,327 training clips** from 574 speakers and **386 validation clips** from 8 unseen speakers. Round 1 ran at approximately **0.56 seconds per step**, projecting about two hours for 12,000 steps. These are early measurements, not final quality results.

## 4. Download the Finished Swahili Model

When the commit finishes, open the **Output** tab of that notebook version and download:

- `release_sw/neutts-backbone-q8_0.gguf` (52 MB fine-tuned Swahili backbone, `sw` at index 9, `r50=3.83`)
- `release_sw/neutts-decoder-q8_0.gguf` (24 MB)
- `release_sw/neutts-voice-encoder-q8_0.gguf` (47 MB)
- `release_sw/config.json`
- `eval_samples/sample_01_greeting.wav` and `eval_samples/sample_02_daily.wav`
- `wheels/neutts-*.whl` (patched Linux wheel with `language="sw"` support)

Retain the [NeuTTS Open License 1.1](../licenses/NeuTTS-Open-License-1.1.txt) and upstream attribution notices when redistributing the model.
