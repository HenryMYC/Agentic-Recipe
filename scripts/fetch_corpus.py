"""Download pinned public files. Never overwrite an existing corpus or model."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def check(path, spec):
    if path.stat().st_size != spec["size"]:
        raise ValueError(f"wrong size: {path}")
    if "sha256" in spec:
        h = hashlib.sha256()
        expected = spec["sha256"]
    else:
        h = hashlib.sha1(f"blob {spec['size']}\0".encode())
        expected = spec["git_blob"]
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"checksum mismatch: {path}")


def fetch(target, url, spec):
    if target.exists():
        check(target, spec)
        return
    tmp = target.with_suffix(target.suffix + ".part")
    if not tmp.exists() or tmp.stat().st_size != spec["size"]:
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "3",
                "--connect-timeout",
                "30",
                "--max-time",
                "1800",
                "-C",
                "-",
                "-o",
                str(tmp),
                url,
            ],
            check=True,
        )
    check(tmp, spec)
    tmp.rename(target)


def main():
    assets = json.loads(Path("config/corpus-assets.json").read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("asset", choices=list(assets))
    args = parser.parse_args()
    item = assets[args.asset]
    folder = Path("data") if args.asset == "corpus" else Path("outputs/models") / args.asset
    folder.mkdir(exist_ok=True, parents=True)
    for name, spec in item["files"].items():
        url = f"https://huggingface.co/{item['repo']}/resolve/{item['revision']}/{name}"
        fetch(folder / name, url, spec)
        print("verified", folder / name, flush=True)


if __name__ == "__main__":
    main()
