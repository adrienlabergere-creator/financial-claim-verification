"""Download the two pre-trained models used by the demo, so that it also runs offline.

Usage: python -m src.download_models
"""

from __future__ import annotations

from huggingface_hub import hf_hub_download, snapshot_download

from src.dense import MODEL as ENCODER
from src.inference import Settings


def main() -> None:
    """Fill the Hugging Face cache."""
    for name in ("tokenizer.json", "onnx/model.onnx"):
        hf_hub_download(ENCODER, name)
    snapshot_download(Settings().model, allow_patterns=["*.json", "*.safetensors", "*.txt"])


if __name__ == "__main__":
    main()
