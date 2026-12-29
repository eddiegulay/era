#!/usr/bin/env python3
"""Download Era's source datasets and the WeSpeaker CAM++ speaker model."""
import argparse
import hashlib
import shutil
import sys
import tarfile
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_DIR

CAM_SHA256 = "b50810498b5bcf5773d086f6993d344476bd0c88b566a41e8d801aaf8461efad"
CV_PREFIX = "cv-corpus-27.0-2026-09-11/sw/"


def extract_selected(archive: Path, destination: Path, wanted: set[str]) -> set[str]:
    found = set()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or member.name not in wanted:
                continue
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe archive path: {member.name}")
            target = destination.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                raise RuntimeError(f"Cannot read archive member: {member.name}")
            with source, target.open("wb") as out:
                shutil.copyfileobj(source, out)
            found.add(member.name)
            if found == wanted:
                break
    missing = wanted - found
    if missing:
        print(f"Warning: {len(missing)} requested files were absent from {archive.name}")
    return found


def download_sartify() -> None:
    snapshot_download(
        repo_id="sartifyllc/kiswahili-asr-challenge-eval",
        repo_type="dataset",
        allow_patterns=["data/*.parquet", "README.md"],
        local_dir=DATA_DIR / "raw/sartify",
    )
    model = Path(hf_hub_download(
        repo_id="Wespeaker/wespeaker-voxceleb-campplus",
        filename="voxceleb_CAM++.onnx",
    ))
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if digest != CAM_SHA256:
        raise RuntimeError(f"Unexpected CAM++ model checksum: {digest}")
    target = DATA_DIR / "raw/models/voxceleb_CAM++.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model, target)


def download_cv27() -> None:
    from select_cv27 import CV_CORPUS, save_candidates, select_candidates

    repo = "geraldamasi/common-voice-27-swahili"
    destination = DATA_DIR / "raw/cv27"
    destination.mkdir(parents=True, exist_ok=True)
    durations = destination / "clip_durations.tsv"
    shutil.copyfile(
        hf_hub_download(repo_id=repo, repo_type="dataset", filename="clip_durations.tsv"),
        durations,
    )
    archive = Path(hf_hub_download(
        repo_id=repo,
        repo_type="dataset",
        filename="common-voice-scripted-speech-27-0-swahili.tar.gz",
    ))
    metadata = CV_PREFIX + "validated.tsv"
    if not extract_selected(archive, destination, {metadata}):
        raise RuntimeError(f"{metadata} not found in Common Voice archive")
    candidates = select_candidates(DATA_DIR / CV_CORPUS, durations)
    wanted = {CV_PREFIX + "clips/" + str(p) for p in candidates["path"]}
    found = extract_selected(archive, destination, wanted)
    candidates = candidates[
        candidates["path"].map(lambda p: CV_PREFIX + "clips/" + str(p) in found)
    ].reset_index(drop=True)
    save_candidates(candidates, DATA_DIR / "raw/cv27_tz_candidates.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["sartify", "cv27"], default=None,
                        help="Download only one source (default: both)")
    args = parser.parse_args()
    if args.only in (None, "sartify"):
        download_sartify()
    if args.only in (None, "cv27"):
        download_cv27()


if __name__ == "__main__":
    main()
