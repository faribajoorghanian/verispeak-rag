"""Lightweight, dependency-free Persian text normalization.

The helpers in this module are used by the lexical (BM25) retriever, the
query normalizer, and the prompt-injection detector.  They intentionally keep
the text human-readable (no stemming, no aggressive morphological changes) so
normalized queries can still be embedded and compared with the knowledge base.
"""

from __future__ import annotations

import re
import unicodedata

# Arabic/Persian character unification.  The order matters: normalize the
# Arabic variants before removing diacritics.
_CHAR_MAP = {
    "\u064a": "\u06cc",  # ي -> ی
    "\u0649": "\u06cc",  # ى -> ی
    "\u0643": "\u06a9",  # ك -> ک
    "\u06aa": "\u06a9",  # ڪ -> ک
    "\u0629": "\u0647",  # ة -> ه
    "\u06c0": "\u0647",  # ۀ -> ه
    "\u06d5": "\u0647",  # ە -> ه
    "\u0623": "\u0627",  # أ -> ا
    "\u0625": "\u0627",  # إ -> ا
    "\u0622": "\u0627",  # آ -> ا
    "\u0671": "\u0627",  # ٱ -> ا
    "\u0624": "\u0648",  # ؤ -> و
    "\u0626": "\u06cc",  # ئ -> ی
    "\u0640": "",        # tatweel
    "\u200c": " ",       # ZWNJ -> space
    "\u200d": " ",       # ZWJ -> space
    "\u200e": "",
    "\u200f": "",
    "\ufeff": "",
}

# Persian (U+06F0-U+06F9) and Arabic-Indic (U+0660-U+0669) digits.
_DIGIT_MAP = {
    **{chr(0x06F0 + i): str(i) for i in range(10)},
    **{chr(0x0660 + i): str(i) for i in range(10)},
}

_TRANSLATION = str.maketrans({**_CHAR_MAP, **_DIGIT_MAP})

_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u06d6-\u06ed]")
_WHITESPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")

# A small stopword list is enough to make BM25 less noisy without requiring
# a Persian NLP dependency.
PERSIAN_STOPWORDS = frozenset(
    """
    و در به از که این را با برای است بود شد شود می‌شود میشود های ها یک آن یا هم تا بر
    اگر اما ولی چون چه چی کدام کجا کی چگونه چطور چیست هست نیست داشت دارند دارم
    خود ما شما او آنها ایشان وی من تو همچنین نیز دیگر باید بتوان می توان
    the a an of to and is are was were be been in on for with at by or as
    """.split()
)
# ZWNJ-normalized variants of the stopwords above.
PERSIAN_STOPWORDS = frozenset(
    word.replace("\u200c", " ") for word in PERSIAN_STOPWORDS
)


def normalize_digits(text: str) -> str:
    """Convert Persian/Arabic digits to ASCII digits."""
    if not text:
        return ""
    return text.translate(_DIGIT_MAP)


def normalize_persian(text: str) -> str:
    """Normalize Persian/Arabic text for matching and retrieval.

    * Arabic ``ي``/``ك``/``ة`` and hamza forms are unified to Persian forms.
    * Persian and Arabic-Indic digits become ASCII digits.
    * Diacritics, tatweel, bidi marks, and ZWNJ are removed/normalized.
    * Whitespace is collapsed and Latin characters are lowercased.
    """
    if text is None:
        return ""
    value = str(text)
    value = unicodedata.normalize("NFC", value)
    value = value.translate(_TRANSLATION)
    value = _DIACRITICS_RE.sub("", value)
    value = value.lower()
    value = _WHITESPACE_RE.sub(" ", value).strip()
    return value


def compact(text: str) -> str:
    """Return a punctuation/space-free key useful for fuzzy keyword matching."""
    normalized = normalize_persian(text)
    return _NON_WORD_RE.sub("", normalized)


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize normalized Persian/English text for BM25."""
    normalized = normalize_persian(text)
    tokens = [token for token in _NON_WORD_RE.split(normalized) if token]
    if remove_stopwords:
        tokens = [token for token in tokens if token not in PERSIAN_STOPWORDS]
    return tokens


def contains_keyword(haystack: str, keyword: str) -> bool:
    """Normalized substring check that ignores ZWNJ/space/punctuation."""
    return bool(keyword) and compact(keyword) in compact(haystack)
