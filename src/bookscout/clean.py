"""Small, pure text helpers used by the silver layer. Unit tested in tests/test_clean.py."""

from __future__ import annotations

import ast
import hashlib
import re
import unicodedata

_URL = re.compile(r"https?://\S+|www\.\S+")
# "FORTUNE.LOSING" and "best-seller.A Redbook" lost the space between sentences when scraped
_GLUED = re.compile(r"([A-Za-z0-9\)][.!?]['\"”’]?)(?=[A-Z][a-z]|[A-Z]{2,})")
_ELLIPSIS = re.compile(r"\.\s\.\s\.(\s\.)?")
_SPACE = re.compile(r"\s+")


def clean_description(text: str | None) -> str | None:
    if text is None:
        return None
    t = unicodedata.normalize("NFC", text)
    t = _URL.sub(" ", t)
    t = _ELLIPSIS.sub("...", t)
    t = _GLUED.sub(r"\1 ", t)
    t = re.sub(r"(\.\.\.)(?=[A-Z])", r"\1 ", t)
    t = _SPACE.sub(" ", t).strip()
    return t or None


_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "phd", "md"}


def _fold(s: str) -> str:
    """Lowercase and drop accents, keeping non-Latin letters (Arabic, Japanese) intact."""
    decomposed = unicodedata.normalize("NFKD", s.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def surname(name: str) -> str:
    """Last name token, ignoring suffixes: 'Richard P. Feynman' -> 'feynman',
    'Andre Dubus III' -> 'dubus'."""
    tokens = [t for t in re.findall(r"[^\W\d_]+", _fold(name)) if t not in _SUFFIXES]
    return tokens[-1] if tokens else ""


def parse_enriched_authors(raw: str | None) -> list[str]:
    """The extended file stores authors as a stringified list, sometimes with stray brackets:
    "['[Oliver Pötzsch', 'Lee Chadeayne]']"."""
    if not raw:
        return []
    try:
        items = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        items = raw.split(",")
    return [str(a).strip("[]' ") for a in items if str(a).strip("[]' ")]


def authors_agree(goodbooks_authors: str | None, enriched_authors: str | None) -> bool:
    """True when the enriched row shares at least one author surname with goodbooks.

    The extended dataset has rows whose scraped fields were copied from a neighbouring book
    (e.g. 'Dune Messiah' carrying John Grisham as author and a Grisham blurb). Those rows fail
    this check and their description is dropped rather than trusted.
    """
    if not goodbooks_authors or not enriched_authors:
        return False
    gb = {surname(a) for a in goodbooks_authors.split(",")} - {""}
    en = {surname(a) for a in parse_enriched_authors(enriched_authors)} - {""}
    return bool(gb & en)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
