"""Tests.

These run with only numpy + PyYAML installed: the embedder and reranker both
degrade to offline fallbacks, so CI needs no model downloads and no API key.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from polyglot.config import ChunkingConfig, Config, GenerationConfig
from polyglot.generation.answerer import Answerer
from polyglot.generation.llm import EchoClient
from polyglot.indexstore.bm25_store import BM25Store
from polyglot.ingest.chunker import chunk_document, split_sections
from polyglot.ingest.loaders import load_path, make_doc_id
from polyglot.language import (
    approx_tokens,
    detect_language,
    dominant_script,
    lexical_tokens,
    split_sentences,
)
from polyglot.pipeline import ResearchAssistant
from polyglot.retrieval.hybrid import reciprocal_rank_fusion
from polyglot.types import Chunk, Document, ScoredChunk

CORPUS = Path(__file__).resolve().parents[1] / "demo" / "corpus"


# -- language utilities -----------------------------------------------------


def test_dominant_script():
    assert dominant_script("hello world") == "Latin"
    assert dominant_script("मूल्यांकन") == "Devanagari"
    assert dominant_script("分词问题") == "Han"
    assert dominant_script("مرحبا") == "Arabic"


def test_cjk_tokens_are_not_one_giant_token():
    """The bug this whole module exists to prevent."""
    tokens = lexical_tokens("中文分词问题")
    assert len(tokens) > 1
    assert "中文" in tokens          # bigram
    assert "中" in tokens            # unigram


def test_latin_tokens_stay_words():
    tokens = lexical_tokens("Reciprocal Rank Fusion, applied.")
    assert tokens == ["reciprocal", "rank", "fusion", "applied"]


def test_cjk_token_estimate_is_not_english_calibrated():
    cjk = "分词问题需要解决" * 10
    latin = "tokenisation matters here " * 10
    # 80 CJK chars must not be counted as ~20 tokens.
    assert approx_tokens(cjk) >= 70
    assert approx_tokens(latin) < len(latin)


def test_sentence_splitting_across_scripts():
    text = "First sentence. दूसरा वाक्य। 第三句。Fourth?"
    parts = split_sentences(text)
    assert len(parts) == 4


def test_decimal_results_survive_chunking():
    text = "Recall was 0.87. We evaluated 20 queries."
    assert split_sentences(text) == ["Recall was 0.87.", "We evaluated 20 queries."]


def test_language_detection_by_script_fallback():
    assert detect_language("मूल्यांकन के मापदंड") == "hi"
    assert detect_language("分词问题非常重要") == "zh"


# -- chunking ---------------------------------------------------------------


def test_split_sections_finds_headings():
    text = "# Title\n\nIntro text.\n\n## Method\n\nWe did things.\n\n## Results\n\nIt worked."
    sections = split_sections(text)
    titles = [t for t, _ in sections]
    assert "Method" in titles and "Results" in titles


def test_chunks_carry_breadcrumbs():
    doc = Document(
        doc_id="d1",
        title="A Paper",
        text="## Method\n\n" + ("We measured recall carefully. " * 60),
        abstract="An abstract about recall.",
    )
    chunks = chunk_document(doc, ChunkingConfig(target_tokens=80))
    assert len(chunks) > 1
    assert all("[A Paper > Method]" in c.text for c in chunks)
    assert all("[Abstract]" in c.text for c in chunks)


def test_chunk_ids_are_unique_and_ordered():
    doc = Document(doc_id="d1", title="T", text="Sentence one. " * 200)
    chunks = chunk_document(doc, ChunkingConfig(target_tokens=60))
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert [c.position for c in chunks] == list(range(len(chunks)))


# -- fusion -----------------------------------------------------------------


def _chunk(cid: str) -> Chunk:
    return Chunk(chunk_id=cid, doc_id="d", title="t", section="",
                 text=cid, language="en", position=0)


def test_rrf_rewards_agreement_between_retrievers():
    dense = [_chunk("a"), _chunk("b"), _chunk("c")]
    sparse = [_chunk("c"), _chunk("b"), _chunk("z")]
    fused = reciprocal_rank_fusion([dense, sparse], k=60)
    order = [c.chunk_id for c, _, _ in fused]
    # "b" is 2nd in both lists and should beat "a" (1st in only one).
    assert order.index("b") < order.index("a")
    assert order[-1] == "z"


def test_rrf_is_scale_free():
    """Score magnitudes must not influence the outcome — only ranks."""
    dense = [_chunk("a"), _chunk("b")]
    sparse = [_chunk("b"), _chunk("a")]
    fused = reciprocal_rank_fusion([dense, sparse], k=60)
    scores = [s for _, s, _ in fused]
    assert pytest.approx(scores[0]) == scores[1]


# -- BM25 -------------------------------------------------------------------


def test_bm25_retrieves_chinese():
    chunks = [
        Chunk("c1", "d1", "zh doc", "", "中文分词是检索的基础问题", "zh", 0),
        Chunk("c2", "d2", "en doc", "", "completely unrelated english text", "en", 1),
    ]
    store = BM25Store()
    store.add(chunks)
    hits = store.search("分词", k=5)
    assert hits and hits[0][0].chunk_id == "c1"


def test_bm25_matches_exact_surface_forms():
    chunks = [
        Chunk("c1", "d1", "a", "", "We evaluate with bge-reranker-v2-m3 here.", "en", 0),
        Chunk("c2", "d2", "b", "", "General discussion of neural retrieval.", "en", 1),
    ]
    store = BM25Store()
    store.add(chunks)
    hits = store.search("bge-reranker-v2-m3", k=5)
    assert hits[0][0].chunk_id == "c1"


# -- loaders ----------------------------------------------------------------


def test_doc_ids_are_path_independent():
    assert make_doc_id(Path("/a/b/paper.md")) == make_doc_id(Path("/x/y/paper.md"))


def test_corpus_loads_with_language_labels():
    docs = load_path(CORPUS)
    assert len(docs) == 4
    languages = {d.language for d in docs}
    assert {"en", "hi", "fr", "zh"} <= languages


# -- citations --------------------------------------------------------------


def test_hallucinated_citation_markers_are_dropped():
    contexts = [ScoredChunk(chunk=_chunk("a"), score=1.0)]
    citations = Answerer._parse_citations("Claim one [C1]. Claim two [C7].", contexts)
    assert [c.marker for c in citations] == ["C1"]


def test_answer_language_follows_question_by_default():
    answerer = Answerer(GenerationConfig(provider="echo"),
                        client=EchoClient(GenerationConfig()))
    contexts = [ScoredChunk(chunk=_chunk("a"), score=1.0)]
    answer = answerer.answer("यह प्रश्न हिंदी में है", contexts)
    assert answer.question_language == "hi"
    assert answer.answer_language == "hi"


def test_empty_context_returns_refusal_not_invention():
    answerer = Answerer(GenerationConfig(provider="echo"),
                        client=EchoClient(GenerationConfig()))
    answer = answerer.answer("anything at all", [])
    assert answer.unsupported is True
    assert answer.citations == []


# -- end to end -------------------------------------------------------------


def test_ingest_search_ask_roundtrip(tmp_path):
    cfg = Config()
    cfg.storage.index_dir = tmp_path / "storage"
    cfg.generation.provider = "echo"
    cfg.reranker.enabled = False          # no model download in CI

    assistant = ResearchAssistant(cfg)
    stats = assistant.ingest([CORPUS])
    assert stats["documents"] == 4
    assert stats["chunks"] > 4

    reloaded = ResearchAssistant.load(cfg)
    assert len(reloaded.vector_store) == stats["chunks"]

    hits = reloaded.retrieve("分词", k=5)
    assert hits, "sparse retrieval should find the Chinese document"
    assert any(h.chunk.language == "zh" for h in hits)

    answer = reloaded.ask("分词问题是什么？", k=3)
    assert answer.text
    assert answer.answer_language == "zh"


def test_index_refuses_mismatched_embedding_model(tmp_path):
    cfg = Config()
    cfg.storage.index_dir = tmp_path / "storage"
    cfg.generation.provider = "echo"
    cfg.reranker.enabled = False

    ResearchAssistant(cfg).ingest([CORPUS])

    cfg.embedding.model_name = "some/other-model"
    with pytest.raises(RuntimeError, match="built with"):
        ResearchAssistant.load(cfg)


def test_hash_fallback_requires_matching_terms(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    cfg = Config()
    cfg.storage.index_dir = tmp_path / "storage"
    cfg.generation.provider = "echo"
    cfg.reranker.enabled = False
    assistant = ResearchAssistant(cfg)
    assistant.ingest([CORPUS])
    answer = assistant.ask("zzzxqv987654321")
    assert answer.unsupported and not answer.citations and not answer.contexts
    for query, code in [("recall", "en"), ("découpage", "fr"),
                        ("पुनर्क्रमण", "hi"), ("分词", "zh")]:
        results = assistant.retrieve(query)
        assert results and results[0].chunk.language == code
        assert all(hit.sparse_rank for hit in results)


def test_backend_switch_reindexes_in_memory(tmp_path, monkeypatch):
    import json
    import sys
    from unittest.mock import patch
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    cfg = Config()
    cfg.storage.index_dir = tmp_path
    ResearchAssistant(cfg).ingest([CORPUS])
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["embedding_backend"] = "sentence-transformers"
    path.write_text(json.dumps(manifest))
    with patch.object(ResearchAssistant, "_build_indexes") as rebuild:
        ResearchAssistant.load(cfg)
        rebuild.assert_called_once()
    assert json.loads(path.read_text()) == manifest


@pytest.mark.parametrize("marker", ["[C1]", "[C01]", "[C१]", "[C１]"])
def test_dashboard_citations_and_parameters(tmp_path, monkeypatch, marker):
    import sys
    from unittest.mock import Mock
    monkeypatch.syspath_prepend(str(CORPUS.parents[1] / "app"))
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    from research_view import search

    cfg = Config()
    cfg.storage.index_dir = tmp_path
    cfg.generation.provider = "echo"
    cfg.reranker.enabled = False
    assistant = ResearchAssistant(cfg)
    assistant.ingest([CORPUS])
    assistant.answerer.client = Mock()
    assistant.answerer.client.complete.return_value = f"Le rappel {marker} [C99]"
    request = {"question": "recall", "limit": 3, "language": "fr"}
    result = search(assistant, request)
    assert result["answerLanguage"] == "fr"
    assert result["answer"].strip() == "Le rappel [C1]"
    first = result["contexts"][0]
    assert first["marker"] == "C1" and "/" not in first["file"]
    assert not first["text"].startswith("[")
    for bad in [{"question":" "}, {"limit": 13}, {"language":"invalid"}]:
        with pytest.raises(ValueError):
            search(assistant, {**request, **bad})
    assistant.answerer.client.complete.assert_called_once()


def test_marks_and_model_names_survive_mixed_script_tokenization():
    assert lexical_tokens("पुनर्क्रमण में वृद्धि") == ["पुनर्क्रमण", "में", "वृद्धि"]
    assert lexical_tokens("中文BM25检索") == ["中", "文", "中文", "bm25", "检", "索", "检索"]
    assert lexical_tokens("चाय पानी") == ["चाय", "पानी"]
    assert lexical_tokens("中文BM25", False) == ["中文", "bm25"]
    assert lexical_tokens("की") != lexical_tokens("का")


def test_offline_search_retains_original_question_and_exact_names(tmp_path, monkeypatch):
    import sys

    from polyglot.language import offline_query

    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    assert offline_query("OR") == "OR"
    assert "WHO" in offline_query("What does WHO publish?")
    cfg = Config()
    cfg.storage.index_dir = tmp_path
    cfg.generation.provider = "echo"
    cfg.reranker.enabled = False
    assistant = ResearchAssistant(cfg)
    assistant.ingest([CORPUS])
    question = "What is reciprocal rank fusion used for here?"
    answer = assistant.ask(question)
    assert answer.question == question
    assert "reciprocal rank fusion" in answer.contexts[0].chunk.text.lower()
    assert not assistant.retrieve("What is zxq987654?")


def test_pre_tokenizer_version_indexes_are_refreshed_in_memory(tmp_path, monkeypatch):
    import json
    import sys
    from unittest.mock import patch

    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    cfg = Config()
    cfg.storage.index_dir = tmp_path
    ResearchAssistant(cfg).ingest([CORPUS])
    path = tmp_path / "manifest.json"
    old = json.loads(path.read_text())
    old.pop("lexical_version")
    path.write_text(json.dumps(old))
    with patch.object(ResearchAssistant, "_build_indexes") as rebuild:
        ResearchAssistant.load(cfg)
        rebuild.assert_called_once()
    assert json.loads(path.read_text()) == old


@pytest.mark.parametrize("query, distractor", [
    ("किस शहर में बारिश हुई?", "पहाड़ों में बर्फ"),
    ("What is the rainfall?", "The unrelated paper"),
])
def test_function_words_do_not_override_semantic_match(query, distractor):
    from unittest.mock import Mock

    from polyglot.retrieval.hybrid import HybridRetriever

    relevant, other = _chunk("Rain measurements"), _chunk(distractor)
    sparse = BM25Store()
    sparse.add([relevant, other])
    dense = Mock()
    dense.search.return_value = [(relevant, 0.9), (other, 0.1)]
    model = Mock(backend="sentence-transformers")
    model.load.return_value = model
    model.encode_queries.return_value = [[1.0]]
    hits = HybridRetriever(model, dense, sparse).retrieve(query)

    model.encode_queries.assert_called_once_with([query])
    assert hits[0].chunk == relevant
    assert hits[1].sparse_rank is None


def test_hindi_query_filter_preserves_names_marks_and_negation():
    from polyglot.language import offline_query

    assert lexical_tokens(offline_query("किस देश में कोयला नहीं है?")) == [
        "देश", "कोयला", "नहीं"
    ]
    assert offline_query("में") == "में"


def test_short_encoder_keeps_section_and_body_without_altering_evidence():
    from unittest.mock import Mock

    import numpy as np

    cfg = Config()
    cfg.embedding.section_and_body_only = True
    assistant = ResearchAssistant(cfg)
    encoder = Mock(backend="sentence-transformers", dim=2)
    encoder.load.return_value = encoder
    encoder.encode_passages.return_value = np.eye(2, dtype="float32")
    assistant.embedder = encoder
    chunk = _chunk("Repeated abstract. Measurements from the trial.")
    chunk.section = "Results"
    chunk.metadata["body_start"] = len("Repeated abstract. ")
    legacy = _chunk("No offsets available")
    assistant._build_indexes([chunk, legacy])
    encoder.encode_passages.assert_called_once_with([
        "Results Measurements from the trial.", legacy.text,
    ])
    assert assistant.vector_store.chunks[0].text.startswith("Repeated abstract.")
    assert assistant.bm25_store.search("abstract", 1)[0][0] == chunk


def test_passage_format_change_refreshes_index_in_memory(tmp_path, monkeypatch):
    import json
    import sys
    from unittest.mock import patch

    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    cfg = Config()
    cfg.storage.index_dir = tmp_path
    ResearchAssistant(cfg).ingest([CORPUS])
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["section_and_body_only"] = True
    path.write_text(json.dumps(manifest))
    with patch.object(ResearchAssistant, "_build_indexes") as rebuild:
        ResearchAssistant.load(cfg)
        rebuild.assert_called_once()
    assert json.loads(path.read_text()) == manifest


def test_hindi_superlative_keeps_the_direction_of_comparison():
    from polyglot.language import offline_query

    assert lexical_tokens(offline_query("सबसे कम तापमान")) == ["कम", "तापमान"]
    assert lexical_tokens(offline_query("सबसे अधिक तापमान")) == ["अधिक", "तापमान"]
