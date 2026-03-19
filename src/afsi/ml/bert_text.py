from __future__ import annotations

from typing import Iterable, List

import numpy as np


class BertEmbedder:
    """Use HuggingFace BERT to produce mean pooled embeddings."""

    def __init__(self, model_name: str = "bert-base-chinese", max_length: int = 128):
        self.model_name = model_name
        self.max_length = max_length
        self._tok = None
        self._model = None

    def _lazy_load(self):
        if self._tok is not None and self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except Exception as e:
            raise RuntimeError("BERT dependencies unavailable. Please install transformers+torch.") from e

        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name)
        self._model.eval()

    def encode(self, texts: Iterable[str], batch_size: int = 16) -> np.ndarray:
        self._lazy_load()
        texts = list(texts)
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)

        out: List[np.ndarray] = []
        with self._torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                enc = self._tok(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
                hidden = self._model(**enc).last_hidden_state
                emb = hidden.mean(dim=1).cpu().numpy()
                out.append(emb)
        return np.vstack(out)
