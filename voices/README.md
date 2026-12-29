# Era preset voices

Four named Tanzanian Swahili voices for Era (two female, two male). Every voice has a curated, pause-cleaned reference clip, a cached `voice.mtv` encoding, and a tuned `default_speed` so all four speak at a natural, consistent pace (~5.1–5.6 syllables/s).

| Voice | Gender | Source | Speaker | License | Default speed | CER (seed 42) | Consistency | Median F0 |
|---|---|---|---|---|---:|---:|---:|---:|
| `neema` | female | Sartify | `sartify_spk_0011` | CC BY-SA 4.0 | `1.05` | 5.4% | 0.770 | 229 Hz |
| `asha` | female | Common Voice `sw-baratz` | `cv27_spk_0005` | CC0 1.0 | `0.90` | 6.8% | 0.844 | 211 Hz |
| `baraka` | male | Common Voice `sw-baratz` | `cv27_spk_0004` | CC0 1.0 | `1.10` | 3.5% | 0.876 | 153 Hz |
| `juma` | male | Common Voice `sw-sanifu` | `cv27_spk_0008` | CC0 1.0 | `1.04` | 4.1% | 0.878 | 180 Hz |

## Usage

```bash
python scripts/era_tts.py --list-voices
python scripts/era_tts.py --voice neema --text "Habari za leo, karibu Tanzania." --out neema.wav
python scripts/era_tts.py --voice baraka --text "Mvua kubwa inatarajiwa kunyesha." --speed 1.15 --out baraka.wav
```

- `--speed` (range `0.7–1.5`) defaults to each voice's `default_speed` in `voices.json`. Because `neutts-mini-1`'s C runtime (`libneutts`) does not expose a native duration-scaling parameter, speed control applies formant-preserving Rubber Band time-stretching via `ffmpeg` (falling back to `atempo` / `librosa`). Pass `--speed 1.0` for raw unstretched output.
- **Expressiveness / emotion**: `neutts-mini-1` has no native emotion tags. To get expressive styles (e.g. calm, newsreader, enthusiastic), enroll separate 5–8 s expressive reference clips as distinct `.mtv` voices.

## License and attribution

- `asha`, `baraka`, `juma`: Mozilla Common Voice 27.0 Swahili (via `geraldamasi/common-voice-27-swahili`), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- `neema`: Sartify LLC Kiswahili ASR Challenge Evaluation Set (`sartifyllc/kiswahili-asr-challenge-eval`), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
