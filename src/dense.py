"""Dense retrieval with a small sentence encoder run through ONNX (CPU friendly)."""

from __future__ import annotations

import os

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseEncoder:
    """Map texts to unit vectors whose dot product measures similarity of meaning."""

    def __init__(self, model: str = MODEL, max_length: int = 128) -> None:
        """Download (once) and load the encoder."""
        self.tokenizer = Tokenizer.from_file(hf_hub_download(model, "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = os.cpu_count() or 1
        self.session = ort.InferenceSession(hf_hub_download(model, "onnx/model.onnx"), options,
                                            providers=ort.get_available_providers())
        self.inputs = {i.name for i in self.session.get_inputs()}

    def encode(self, texts: list[str], batch_size: int = 64, is_query: bool = False) -> np.ndarray:
        """Encode texts; similar lengths are batched together to limit padding."""
        if is_query:
            texts = [QUERY_PREFIX + t for t in texts]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: np.ndarray | None = None
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            encoded = self.tokenizer.encode_batch([texts[i] for i in batch])
            feed = {"input_ids": [e.ids for e in encoded], "attention_mask": [e.attention_mask for e in encoded],
                    "token_type_ids": [e.type_ids for e in encoded]}
            feed = {k: np.array(v, dtype=np.int64) for k, v in feed.items() if k in self.inputs}
            vectors = self.session.run(None, feed)[0][:, 0]
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            if out is None:
                out = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
            out[batch] = vectors
        return out if out is not None else np.zeros((0, 0), dtype=np.float32)
