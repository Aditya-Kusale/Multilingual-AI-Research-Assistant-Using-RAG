"""Offline regression tests for index/backend compatibility."""
import pytest
from polyglot.config import Config
from polyglot.indexstore.embedder import Embedder
from polyglot.pipeline import ResearchAssistant
from pathlib import Path

CORPUS = Path(__file__).resolve().parents[1] / "demo" / "corpus"

def test_backend_mismatch_rejected_even_with_same_dimension(tmp_path, monkeypatch):
    def hashing(self):
        self.backend = "hashing"
        self._dim = 384
        return self

    monkeypatch.setattr(Embedder, "load", hashing)
    cfg = Config()
    cfg.storage.index_dir = tmp_path
    cfg.reranker.enabled = False
    ResearchAssistant(cfg).ingest([CORPUS])
    assert ResearchAssistant.load(cfg).embedder.backend == "hashing"

    def semantic(self):
        self.backend = "sentence-transformers"
        self._dim = 384
        return self

    monkeypatch.setattr(Embedder, "load", semantic)
    with pytest.raises(RuntimeError, match="active backend"):
        ResearchAssistant.load(cfg)
