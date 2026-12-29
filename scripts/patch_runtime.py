#!/usr/bin/env python3
"""Apply Era's Swahili patch to a checkout of neuphonic/neutts."""
import argparse
import subprocess
from pathlib import Path

PATCH = Path(__file__).resolve().parents[1] / "patches/neutts-swahili.patch"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("neutts", type=Path, help="Path to a checkout of neuphonic/neutts")
    parser.add_argument("--dry-run", action="store_true", help="Check whether the patch applies")
    args = parser.parse_args()
    source = args.neutts.resolve()

    def git_apply(*options: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "apply", *options, str(PATCH)], cwd=source,
                              capture_output=True, text=True)

    check = git_apply("--check")
    if check.returncode != 0:
        if git_apply("--reverse", "--check").returncode == 0:
            print("Swahili patch is already applied.")
            return
        raise SystemExit(check.stderr.strip() or "Could not apply Swahili patch")
    if not args.dry_run:
        result = git_apply()
        if result.returncode != 0:
            raise SystemExit(result.stderr.strip())
    print("Patch can be applied." if args.dry_run else f"Applied Swahili patch to {source}")


if __name__ == "__main__":
    main()
