#!/usr/bin/env python3
"""Pack cleaned Era manifests and WAV audio into Parquet shards for Kaggle.

The notebook identifies validation data by the val filename prefix.
Parquet shards avoid Kaggle's slow unpacking of archives containing thousands
of individual audio files.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_DIR

SCHEMA = pa.schema([
    ("id", pa.string()),
    ("filename", pa.string()),
    ("text", pa.string()),
    ("speaker_id", pa.string()),
    ("gender", pa.string()),
    ("source", pa.string()),
    ("snr_proxy_db", pa.float32()),
    ("wav_bytes", pa.large_binary()),
])


def resolve_audio(row: dict, dataset_dir: Path) -> Path:
    recorded = Path(row["audio_path"])
    parts = PurePosixPath(str(row["audio_path"]).replace(chr(92), "/")).parts
    candidates = []
    # Prefer audio inside the current dataset when the dataset has been moved.
    if "wavs" in parts:
        index = len(parts) - 1 - parts[::-1].index("wavs")
        candidates.append(dataset_dir.joinpath(*parts[index:]))
    candidates.append(recorded if recorded.is_absolute() else dataset_dir / recorded)
    candidates.append(dataset_dir / "wavs" / recorded.name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Audio for {row['id']} not found: {row['audio_path']}")


def load_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    return rows


def write_shard(path: Path, records: list[dict], compression: str | None) -> None:
    table = pa.Table.from_pylist(records, schema=SCHEMA)
    pq.write_table(table, path, compression=compression)
    print(f"{path.name}: {len(records):,} clips, {path.stat().st_size / 1e6:.1f} MB")


def pack(dataset_dir: Path, output_dir: Path, max_shard_bytes: int,
         compression: str | None = None) -> list[Path]:
    dataset_dir = dataset_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if max_shard_bytes <= 0:
        raise ValueError("Shard size must be positive")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}. Choose a new directory.")

    ids, filenames = set(), set()
    speakers = {"train": set(), "val": set()}
    resolved = {"train": [], "val": []}
    for split in ("train", "val"):
        for row in load_manifest(dataset_dir / f"{split}.jsonl"):
            audio = resolve_audio(row, dataset_dir)
            if row["id"] in ids or audio.name in filenames:
                raise ValueError(f"Duplicate clip ID or filename: {row['id']} ({audio.name})")
            ids.add(row["id"])
            filenames.add(audio.name)
            speakers[split].add(row["speaker_id"])
            resolved[split].append((row, audio))
    overlap = speakers["train"] & speakers["val"]
    if overlap:
        raise ValueError(f"Speakers occur in both train and val: {sorted(overlap)}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".era-parquet-", dir=output_dir.parent))
    try:
        for split in ("train", "val"):
            records, size, part = [], 0, 1

            def flush():
                nonlocal records, size, part
                name = "val.parquet" if split == "val" and part == 1 else f"{split}_{part:02d}.parquet"
                write_shard(staging / name, records, compression)
                records, size, part = [], 0, part + 1

            for row, audio_path in resolved[split]:
                audio = audio_path.read_bytes()
                if records and size + len(audio) > max_shard_bytes:
                    flush()
                records.append({
                    "id": str(row["id"]),
                    "filename": audio_path.name,
                    "text": str(row["text"]),
                    "speaker_id": str(row["speaker_id"]),
                    "gender": str(row["gender"]),
                    "source": str(row["source"]),
                    "snr_proxy_db": float(row["snr_proxy_db"]),
                    "wav_bytes": audio,
                })
                size += len(audio)
            flush()

        if (staging / "val_02.parquet").exists():
            (staging / "val.parquet").rename(staging / "val_01.parquet")

        output_dir.mkdir(parents=True, exist_ok=True)
        outputs = []
        for path in sorted(staging.glob("*.parquet")):
            target = output_dir / path.name
            os.replace(path, target)
            outputs.append(target)
        print(f"Wrote {len(outputs)} shards to {output_dir}")
        return outputs
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATA_DIR,
                        help="Directory containing train.jsonl, val.jsonl and wavs/")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Empty output directory (default: <dataset-dir>/parquet)")
    parser.add_argument("--max-shard-mb", type=float, default=410,
                        help="Maximum audio payload per shard in MiB (default: 410)")
    parser.add_argument("--compression", choices=["none", "zstd", "snappy"], default="none")
    args = parser.parse_args()
    if args.max_shard_mb <= 0:
        parser.error("--max-shard-mb must be positive")
    pack(
        args.dataset_dir,
        args.output_dir or args.dataset_dir / "parquet",
        int(args.max_shard_mb * 1024 * 1024),
        None if args.compression == "none" else args.compression,
    )


if __name__ == "__main__":
    main()
