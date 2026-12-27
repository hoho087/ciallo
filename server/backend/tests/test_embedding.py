"""The vector index records which embedding model built it."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from app import cli
from app.rag.embedder import Embedder, Stopped
from app.rag.index import VectorIndex


def unit(n: int, dim: int = 4) -> np.ndarray:
    v = np.random.default_rng(n).normal(size=(1, dim)).astype(np.float32)
    return v / np.linalg.norm(v)


def test_index_records_model_and_detects_switch(tmp_path):
    path = tmp_path / "faiss.index"
    idx = VectorIndex(path, "model-a")
    idx.add([1], unit(1))
    idx.save()
    assert VectorIndex(path, "model-a").stale is False
    switched = VectorIndex(path, "model-b")
    assert switched.stale is True and switched.built_with == "model-a"
    # Adding documents to a stale index keeps its true origin.
    switched.add([2], unit(2))
    switched.save()
    assert VectorIndex(path, "model-b").stale is True


def test_index_without_metadata_is_assumed_current(tmp_path):
    path = tmp_path / "faiss.index"
    idx = VectorIndex(path, "model-a")
    idx.add([1], unit(1))
    idx.save()
    idx.meta_path.unlink()                                   # an index from before the metadata file
    reopened = VectorIndex(path, "model-a")
    assert reopened.stale is False
    reopened.save()
    assert reopened.meta_path.exists()


def test_emptied_index_belongs_to_the_next_model(tmp_path):
    path = tmp_path / "faiss.index"
    idx = VectorIndex(path, "model-a")
    idx.add([1], unit(1))
    idx.remove([1])                                          # every document deleted
    idx.save()
    switched = VectorIndex(path, "model-b")
    switched.add([2], unit(2, dim=8))                        # another dimension is fine too
    switched.save()
    assert switched.stale is False and VectorIndex(path, "model-b").built_with == "model-b"


def test_dimension_mismatch_says_what_to_do(tmp_path):
    idx = VectorIndex(tmp_path / "faiss.index", "model-a")
    idx.add([1], unit(1))
    with pytest.raises(ValueError, match="reindex"):
        idx.search(unit(2, dim=8)[0], 1)
    with pytest.raises(ValueError, match="reindex"):
        idx.add([2], unit(2, dim=8))


def test_reindex_of_an_empty_library(tmp_path, monkeypatch):
    monkeypatch.setenv("LB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LB_BIND_PORT", "1")                  # nothing listens there: "server stopped"
    old = VectorIndex(tmp_path / "faiss.index", "model-a")
    old.add([1], unit(1))
    old.save()
    assert cli.main(["reindex"]) == 0
    assert VectorIndex(tmp_path / "faiss.index", "model-b").size == 0


class SlowModel:
    """1 ms per text; the vector says which text it belongs to."""

    def __init__(self):
        self.batches = []

    def encode(self, texts, **kw):
        self.batches.append(list(texts))
        time.sleep(0.001 * len(texts))
        return np.array([[len(t), 1] for t in texts], dtype=np.float32)


def test_a_question_does_not_wait_for_a_whole_document():
    embedder = Embedder("m")
    embedder._model = model = SlowModel()
    texts = ["x" * (i % 7 + 1) for i in range(600)]
    result = []
    worker = threading.Thread(target=lambda: result.append(embedder.embed_documents(texts)))
    worker.start()
    time.sleep(0.05)
    embedder.embed_query("question")
    assert worker.is_alive()                                  # answered while the document is still running
    worker.join()
    at = model.batches.index(["question"])
    assert 0 < at < len(model.batches) - 1
    assert [int(v[0]) for v in result[0]] == [len(t) for t in texts]      # original order kept


def test_shutdown_does_not_wait_for_a_whole_document():
    embedder = Embedder("m")
    embedder._model = model = SlowModel()
    failed = []

    def work():
        try:
            embedder.embed_documents(["x"] * 4000)              # about 4 s
        except Stopped as exc:
            failed.append(exc)

    worker = threading.Thread(target=work)
    worker.start()
    time.sleep(0.05)
    embedder.stop()
    worker.join(1)
    assert not worker.is_alive() and failed and len(model.batches) < 1000


def test_empty_index_is_never_stale(tmp_path):
    assert VectorIndex(tmp_path / "faiss.index", "model-b").stale is False
