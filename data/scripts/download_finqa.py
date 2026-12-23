"""Download the FinQA dataset (MIT licence, Chen et al., EMNLP 2021) into data/raw."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "raw"
BASE_URL = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset"
SHA256 = {
    "train": "49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6",
    "dev": "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51",
    "test": "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
}


def main() -> None:
    """Fetch the three official files and verify their checksums."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for split, expected in SHA256.items():
        path = RAW_DIR / f"finqa_{split}.json"
        if not path.exists():
            urllib.request.urlretrieve(f"{BASE_URL}/{split}.json", path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError(f"Checksum mismatch for {path}: {digest}")
        print(f"{path.name}: OK")


if __name__ == "__main__":
    main()
