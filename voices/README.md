# Era preset voices

Three named Tanzanian Swahili voices for Era v5 (one female, two male): Asha, Baraka, and Juma. The default is **Juma**. Each voice has a reference clip from the v5 run, a cached `voice.mtv` encoding, and a default speed.

| Voice | Gender | Source | Speaker | License | Default speed | MMS CER (96 clips) | UTMOS (6 clips) | Median F0 |
|---|---|---|---|---|---:|---:|---:|---:|
| `asha` | female | Common Voice `sw-baratz` | `cv27_spk_0005` | CC0 1.0 | `0.90` | 2.76% | 3.30 | 210 Hz |
| `baraka` | male | Common Voice `sw-baratz` | `cv27_spk_0004` | CC0 1.0 | `1.10` | 1.55% | 3.24 | 156 Hz |
| `juma` | male | Common Voice `sw-sanifu` | `cv27_spk_0008` | CC0 1.0 | `1.04` | 1.76% | 3.75 | 184 Hz |

MMS CER is from the compressed v5 release; UTMOS and median F0 are from the 8-bit v5 release.

## Usage

```bash
python scripts/era_tts.py --list-voices
python scripts/era_tts.py --voice juma --text "Habari za leo, karibu Tanzania." --out juma.wav
python scripts/era_tts.py --voice baraka --text "Mvua kubwa inatarajiwa kunyesha." --speed 1.15 --out baraka.wav
```

Omitting `--voice` uses Juma.

- `--speed` (range `0.7–1.5`) defaults to each voice's `default_speed` in `voices.json`. Because the C runtime (`libneutts`) does not expose a native speed control, this applies formant-preserving Rubber Band time-stretching via `ffmpeg` (falling back to `atempo` / `librosa`). Pass `--speed 1.0` for raw unstretched output.
- **Expressiveness / emotion**: `neutts-mini-1` has no native emotion tags. To get expressive styles (e.g. calm, newsreader, enthusiastic), enroll separate 5–8 s expressive reference clips as distinct `.mtv` voices.

## License and attribution

- `asha`, `baraka`, `juma`: Mozilla Common Voice 27.0 Swahili (via `geraldamasi/common-voice-27-swahili`), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
