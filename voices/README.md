# Era preset voices

Four named Tanzanian Swahili voices for Era, two female and two male. Pick a voice by name and it sounds the same on every run: with the same voice, text, seed and release, `scripts/era_tts.py` writes bit-identical audio.

| Voice | Gender | Source | Speaker | Reference | License | CER (seed 42) | Consistency | Median F0 |
|---|---|---|---|---|---|---:|---:|---:|
| `neema` | female | Common Voice `sw-sanifu` | `cv27_spk_0009` | `cv27_common_voice_sw_37227234` | CC0 1.0 | 5.0% | 0.829 | 205 Hz |
| `asha` | female | Common Voice `sw-baratz` | `cv27_spk_0005` | `cv27_common_voice_sw_31997645` | CC0 1.0 | 6.8% | 0.844 | 211 Hz |
| `baraka` | male | Common Voice `sw-baratz` | `cv27_spk_0004` | `cv27_common_voice_sw_31665693` | CC0 1.0 | 3.5% | 0.876 | 153 Hz |
| `juma` | male | Common Voice `sw-sanifu` | `cv27_spk_0008` | `cv27_common_voice_sw_39302773` | CC0 1.0 | 4.1% | 0.878 | 180 Hz |

## How the voices were chosen

16 candidate speakers (8 female, 8 male) from Sartify and the Common Voice Tanzanian splits were screened with two reference recordings each. Every speaker/reference pair generated 8 Swahili sentences with 3 seeds (42, 1, 7), 768 clips in all, using Era v2 with the fixed inference settings (text CFG 1.3, voice CFG 0.5, temperature 0.3, 6 CFG steps).

Each pair was scored on:

- **Silence rate**: clips with RMS below -45 dBFS. All 768 clips were non-silent.
- **CER**: character error rate of faster-whisper-medium transcripts of the 8 seed-42 clips.
- **Similarity to the reference**: speaker-embedding cosine between outputs and the reference recording.
- **Consistency**: mean pairwise speaker-embedding cosine across all 24 outputs of the voice.
- **F0 and speaking rate**.
- **Distinctness**: cosine between the centroids of different voices.

The four voices above had no silent clips and the best combination of low CER and high consistency, and they are distinct from each other: the largest cosine between any two of their centroids is 0.45 (CAM++).

## Files

Each `voices/<name>/` folder contains:

- `ref.wav`: the reference recording, 24 kHz mono PCM16, with leading and trailing silence trimmed (80 ms padding) and active-speech RMS normalized to -20 dBFS.
- `ref.txt`: the transcript of `ref.wav`.
- `voice.mtv`: the voice encoding written by `add_voice(..., save_as=...)`. It loads without the voice encoder and gives the same result as encoding `ref.wav`.
- `meta.json`: gender, source, speaker id, license and attribution, F0, screening metrics and the recommended seed.

`voices.json` is the index of all voices.

## Usage

```bash
python scripts/era_tts.py --list-voices
python scripts/era_tts.py --voice neema --text "Habari, jina langu ni Neema. Karibu Tanzania." --out neema.wav
python scripts/era_tts.py --voice baraka --text "Mvua kubwa inatarajiwa kunyesha." --out baraka.wav --seed 7 --release /path/to/release
```

The default seed is the voice's recommended seed (42). `--release` points at an Era release folder with the GGUF files; `ERA_RELEASE` also works.

## License and attribution

The reference recordings of all four voices come from Mozilla Common Voice 27.0 Swahili and are released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Sartify candidates (CC BY-SA 4.0) were screened but not selected. The Era model itself is a derivative of NeuTTS Mini 1 under the NeuTTS Open License 1.1; see the repository README.
