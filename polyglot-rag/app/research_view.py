"""Build small, JSON-safe views of the index and its search results."""

from pathlib import Path

from polyglot.generation.answerer import strip_invalid_citations
from polyglot.generation.prompts import LANGUAGE_NAMES
from polyglot.pipeline import ResearchAssistant
from polyglot.types import Chunk


def passage(chunk: Chunk) -> dict:
    # Breadcrumb and abstract boost retrieval but swamp the actual passage if
    # repeated in every extract. Old indexes only have the breadcrumb marker.
    offset = chunk.metadata.get("body_start")
    body = (
        chunk.text[offset:] if offset is not None
        else chunk.text.removeprefix(f"[{chunk.breadcrumb}]\n")
    )
    return {
        "title": chunk.title,
        "section": chunk.section,
        "language": chunk.language,
        "text": body,
        "file": Path(chunk.source_path).name,
    }


def library(chunks: list[Chunk]) -> list[dict]:
    documents = {}
    for chunk in chunks:
        doc = documents.setdefault(chunk.doc_id, {
            "id": chunk.doc_id,
            "title": chunk.title,
            "language": chunk.language,
            "count": 0,
        })
        doc["count"] += 1
    return list(documents.values())


def search(assistant: ResearchAssistant, request: dict) -> dict:
    question = request["question"].strip()
    k = int(request["limit"])
    language = request["language"]
    if not 1 <= len(question) <= 2000 or not 3 <= k <= 12:
        raise ValueError("Invalid search parameters")
    if language != "auto" and language not in LANGUAGE_NAMES:
        raise ValueError("Unknown language")

    answer = assistant.ask(question, k=k, answer_language=None if language == "auto" else language)
    cited = {c.chunk_id: c.marker for c in answer.citations}
    contexts = []
    for item in answer.contexts:
        contexts.append({
            **passage(item.chunk),
            "marker": cited.get(item.chunk.chunk_id),
            "score": round(float(item.score), 4),
            "dense": item.dense_rank,
            "sparse": item.sparse_rank,
            "rerank": None if item.rerank_score is None else round(float(item.rerank_score), 4),
        })
    return {
        "question": question,
        "questionLanguage": answer.question_language,
        "answerLanguage": answer.answer_language,
        "answer": strip_invalid_citations(answer.text, len(contexts)),
        "unsupported": answer.unsupported,
        "contexts": contexts,
    }
