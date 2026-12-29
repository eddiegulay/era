# Runtime patches

These patches were generated against [neuphonic/neutts](https://github.com/neuphonic/neutts) at commit `508ae30` (NeuTTS 2.0.1).

- `neutts-swahili.patch`: modifies `runtime/src/neutts.cpp` to register Swahili (`sw`) and pass non-empty Swahili text directly to the model.
- `neutts-silence-guard.patch`: adds a defensive silence-detection retry guard to `neutts/neutts_mini.py` (controlled by `NEUTTS_SILENCE_GUARD_DB`, default `-45.0`, and `NEUTTS_SILENCE_GUARD_RETRIES`, default `2`). Note that the primary fix for Era v2's silence collapse is proper CFG defaults (`minitts.settings.text=1.3`, `voice=0.5`, `temp=0.3`) plus Era v3's unsmoothed event training (`--ev-label-smoothing 0.0`).

Apply them with:

```bash
cd /path/to/neutts
git apply /path/to/era/patches/neutts-swahili.patch
git apply /path/to/era/patches/neutts-silence-guard.patch
```

The Kaggle notebooks contain an equivalent inline Swahili runtime patch, so each notebook can run independently after being imported into Kaggle. The modified runtime remains subject to the [NeuTTS Open License 1.1](../licenses/NeuTTS-Open-License-1.1.txt).
