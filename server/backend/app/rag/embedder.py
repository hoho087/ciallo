"""BGE sentence embeddings on CPU (the GPU is fully used by the LLM).

The model loads lazily on first use, because importing torch and loading BGE-M3
takes several seconds and about 2 GB of RAM. Calls are blocking; callers run them
in a worker thread.

The model runs one batch at a time. Indexing a large document takes minutes, so it is done in
small batches and lets a waiting query go first: a question waits for one batch at most.
"""

from __future__ import annotations

import threading

import numpy as np


BATCH_SIZE = 4


class Stopped(Exception):
    """The server is shutting down."""


class Embedder:
    def __init__(self, model_name: str, query_prefix: str = "", device: str = "cpu"):
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.device = device
        self._model = None
        self._lock = threading.Lock()
        self._turn = threading.Condition()
        self._queries = 0                    # queries waiting for, or using, the model
        self._stopping = False

    @property
    def signature(self) -> str:
        """Identifies the vector space; an index built under another signature must be rebuilt."""
        return self.model_name

    def _load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def dimension(self) -> int:
        model = self._load()
        get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        return int(get_dim())

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return self._encode(texts)
        # Similar lengths together, so short texts are not padded to the length of long ones.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        parts = []
        for start in range(0, len(order), BATCH_SIZE):
            with self._turn:
                self._turn.wait_for(lambda: self._queries == 0 or self._stopping)
                if self._stopping:
                    raise Stopped
            parts.append(self._encode([texts[i] for i in order[start:start + BATCH_SIZE]]))
        vectors = np.concatenate(parts)
        out = np.empty_like(vectors)
        out[order] = vectors
        return out

    def stop(self) -> None:
        """End a running embed_documents after its current batch: the process cannot exit before."""
        with self._turn:
            self._stopping = True
            self._turn.notify_all()

    def embed_query(self, text: str) -> np.ndarray:
        with self._turn:
            self._queries += 1
        try:
            return self._encode([self.query_prefix + text])[0]
        finally:
            with self._turn:
                self._queries -= 1
                self._turn.notify_all()

    def _encode(self, texts: list[str]) -> np.ndarray:
        model = self._load()
        with self._lock:
            vectors = model.encode(
                texts,
                batch_size=BATCH_SIZE,
                normalize_embeddings=True,   # unit length, so inner product == cosine similarity
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return np.ascontiguousarray(vectors, dtype=np.float32)
