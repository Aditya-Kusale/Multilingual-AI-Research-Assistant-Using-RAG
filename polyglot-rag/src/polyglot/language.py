"""Language detection, script detection, and script-aware tokenisation.

These utilities are the difference between a RAG stack that works in English
and one that works in Hindi, Chinese and Arabic too. In particular:

* BM25 over whitespace tokens silently returns nothing for Chinese/Japanese,
  because those scripts do not delimit words with spaces. We emit character
  bigrams for CJK runs instead.
* Token-count heuristics tuned on English badly under-count CJK, producing
  chunks 2-3x larger than intended.
"""

from __future__ import annotations

import re
import unicodedata

# --------------------------------------------------------------------------
# Script detection
# --------------------------------------------------------------------------

_CJK_RANGES = (
    (0x3040, 0x30FF),   # Hiragana + Katakana
    (0x3400, 0x4DBF),   # CJK Ext A
    (0x4E00, 0x9FFF),   # CJK Unified
    (0xF900, 0xFAFF),   # CJK Compatibility
    (0xAC00, 0xD7AF),   # Hangul syllables
)

_SCRIPT_RANGES = {
    "Latin": ((0x0041, 0x024F),),
    "Cyrillic": ((0x0400, 0x04FF),),
    "Greek": ((0x0370, 0x03FF),),
    "Arabic": ((0x0600, 0x06FF), (0x0750, 0x077F)),
    "Hebrew": ((0x0590, 0x05FF),),
    "Devanagari": ((0x0900, 0x097F),),
    "Bengali": ((0x0980, 0x09FF),),
    "Tamil": ((0x0B80, 0x0BFF),),
    "Telugu": ((0x0C00, 0x0C7F),),
    "Thai": ((0x0E00, 0x0E7F),),
    "Han": _CJK_RANGES,
}


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _CJK_RANGES)


def dominant_script(text: str) -> str:
    """Return the script covering the most letters in `text`."""
    counts: dict[str, int] = {}
    for ch in text:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        for name, ranges in _SCRIPT_RANGES.items():
            if any(lo <= cp <= hi for lo, hi in ranges):
                counts[name] = counts.get(name, 0) + 1
                break
    if not counts:
        return "Unknown"
    return max(counts.items(), key=lambda kv: kv[1])[0]





# --------------------------------------------------------------------------
# Language detection
# --------------------------------------------------------------------------

_SCRIPT_FALLBACK = {
    "Devanagari": "hi",
    "Bengali": "bn",
    "Tamil": "ta",
    "Telugu": "te",
    "Arabic": "ar",
    "Hebrew": "he",
    "Greek": "el",
    "Cyrillic": "ru",
    "Thai": "th",
    "Han": "zh",
    "Latin": "en",
}

_detector = None
_detector_loaded = False


def _get_detector():
    """Lazily load `lingua` if present. It is far better than langdetect on
    short queries, but it is a heavy optional dependency."""
    global _detector, _detector_loaded
    if _detector_loaded:
        return _detector
    _detector_loaded = True
    try:
        from lingua import LanguageDetectorBuilder

        _detector = (
            LanguageDetectorBuilder.from_all_languages()
            .with_preloaded_language_models()
            .build()
        )
    except Exception:
        _detector = None
    return _detector


# Script alone cannot separate English from French, Spanish, German and so on.
# When `lingua` is absent we score high-frequency function words instead —
# crude, but it prevents every Latin-script document being labelled "en",
# which would quietly break the per-language evaluation breakdown.
_STOPWORD_PROFILES: dict[str, set[str]] = {
    "en": {"the", "and", "of", "to", "in", "that", "is", "for", "with", "we", "are", "this"},
    "fr": {"le", "la", "les", "des", "une", "est", "nous", "pour", "dans", "sur", "que", "du", "avec"},
    "es": {"el", "la", "los", "las", "una", "es", "para", "con", "por", "que", "del", "este"},
    "pt": {"o", "a", "os", "as", "uma", "para", "com", "que", "não", "dos", "este", "são"},
    "de": {"der", "die", "das", "und", "ist", "wir", "für", "mit", "den", "eine", "auf", "nicht"},
    "it": {"il", "la", "le", "dei", "una", "per", "con", "che", "del", "sono", "questo", "nel"},
    "nl": {"de", "het", "een", "van", "en", "is", "voor", "met", "niet", "dat", "wij", "aan"},
    "id": {"yang", "dan", "untuk", "dengan", "tidak", "ini", "dari", "pada", "adalah", "kami"},
    "vi": {"và", "của", "các", "trong", "được", "một", "không", "này", "cho", "với"},
    "tr": {"ve", "bir", "bu", "için", "ile", "olarak", "daha", "değil", "olan", "gibi"},
}


def _detect_latin(text: str) -> str | None:
    tokens = [t for t in re.findall(r"[^\W\d_]+", text.lower(), re.UNICODE)][:400]
    if len(tokens) < 8:
        return None
    counts = {
        lang: sum(1 for t in tokens if t in words)
        for lang, words in _STOPWORD_PROFILES.items()
    }
    best, score = max(counts.items(), key=lambda kv: kv[1])
    # Require a real signal, not one incidental match.
    return best if score >= max(3, len(tokens) // 40) else None


def detect_language(text: str, default: str = "unknown") -> str:
    """Return an ISO 639-1 code.

    Preference order: `lingua` (accurate, optional dependency) -> stopword
    profile for Latin script -> script inference -> `default`.
    """
    stripped = text.strip()
    if len(stripped) < 2:
        return default

    detector = _get_detector()
    if detector is not None:
        try:
            lang = detector.detect_language_of(stripped)
            if lang is not None:
                return lang.iso_code_639_1.name.lower()
        except Exception:
            pass

    script = dominant_script(stripped)
    if script == "Latin":
        guess = _detect_latin(stripped)
        if guess:
            return guess

    return _SCRIPT_FALLBACK.get(script, default)


# --------------------------------------------------------------------------
# Token counting
# --------------------------------------------------------------------------


def approx_tokens(text: str) -> int:
    """Cheap, script-aware token estimate.

    CJK characters are roughly one token each; alphabetic scripts average
    ~4 characters per token. Good enough for chunk sizing without pulling in
    a tokenizer dependency at ingest time.
    """
    cjk = sum(1 for ch in text if is_cjk(ch))
    other = len(text) - cjk
    return cjk + max(1, other // 4) if text else 0


# --------------------------------------------------------------------------
# Sentence splitting
# --------------------------------------------------------------------------

# Latin/Devanagari/CJK/Arabic terminators, kept in one pass.
_SENT_END = re.compile(r"(?<=[.!?。！？؟।…])(?!(?<=\d\.)\d)\s*|\n{2,}")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_END.split(text) if p and p.strip()]
    # CJK text sometimes arrives as one long run with no terminators at all.
    out: list[str] = []
    for p in parts:
        if approx_tokens(p) > 400:
            out.extend(_hard_wrap(p, 300))
        else:
            out.append(p)
    return out


def _hard_wrap(text: str, target_tokens: int) -> list[str]:
    chunks, buf = [], ""
    for ch in text:
        buf += ch
        if approx_tokens(buf) >= target_tokens:
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return chunks


# --------------------------------------------------------------------------
# Lexical tokenisation for BM25
# --------------------------------------------------------------------------

LEXICAL_VERSION = 2

# Function words can swamp a rare name or acronym when the relevant
# passage is in another language. Keep negatives, numbers and short names.
_QUERY_FILLER = re.compile(
    r"\b(?:a|an|the|of|and|or|in|on|for|to|with|by|at|from|is|are|was|were|"
    r"do|does|did|be|been|what|when|why|how|where|who|which|this|that|these|those)\b",
    re.IGNORECASE,
)


# Python's word boundaries split Devanagari vowel marks from their base.
_HINDI_FILLER = re.compile(
    r"(?<![\w\u0900-\u0963])(?:का|की|के|को|से|में|पर|लिए|और|या|है|हैं|था|थे|थी|"
    r"कौन|किस|सबसे|क्या|कैसे|कब|क्यों)(?![\w\u0900-\u0963])"
)


def offline_query(text: str) -> str:
    """Remove common question scaffolding for both BM25 and hashing."""
    if len(text.split()) < 2:
        return text
    text = _HINDI_FILLER.sub(" ", text)
    return _QUERY_FILLER.sub(lambda m: m[0] if m[0].isupper() else " ", text)


def lexical_tokens(text: str, bigrams_for_unsegmented: bool = True) -> list[str]:
    """Keep combining marks on their base and split CJK/Thai runs from words."""
    tokens: list[str] = []
    run: list[str] = []
    kind = ""

    def flush():
        if bigrams_for_unsegmented and kind in ("cjk", "thai"):
            tokens.extend(run)
            tokens.extend(a + b for a, b in zip(run, run[1:]))
        elif run:
            tokens.append("".join(run))
        run.clear()

    for char in unicodedata.normalize("NFKC", text).lower():
        if unicodedata.category(char).startswith("M"):
            if run:
                run[-1] += char
            continue
        if not (char.isalnum() or char == "_"):
            flush()
            kind = ""
            continue
        if is_cjk(char):
            next_kind = "cjk"
        elif "\u0e00" <= char <= "\u0e7f":
            next_kind = "thai"
        else:
            next_kind = "word"
        if next_kind != kind:
            flush()
            kind = next_kind
        run.append(char)
    flush()
    return tokens
