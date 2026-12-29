# Runtime patches

`neutts-swahili.patch` was generated against [neuphonic/neutts](https://github.com/neuphonic/neutts) at commit `508ae30` (NeuTTS 2.0.1). It modifies `runtime/src/neutts.cpp` to register Swahili (`sw`) and pass non-empty Swahili text directly to the model.

Apply it with:

```bash
cd /path/to/neutts
git apply /path/to/era/patches/neutts-swahili.patch
```

The Kaggle notebook contains an equivalent inline patch, so the notebook can run independently after being imported into Kaggle. The modified runtime remains subject to the [NeuTTS Open License 1.1](../licenses/NeuTTS-Open-License-1.1.txt).
