"""Shared dataset location for Era's preparation scripts."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("ERA_DATA_DIR", REPO_ROOT / "data")).expanduser().resolve()
