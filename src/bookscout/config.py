"""Paths, pinned sources and model settings in one place."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(os.environ.get("BOOKSCOUT_DATA", "data"))
BRONZE_DIR = DATA_DIR / "bronze"
WAREHOUSE = DATA_DIR / "warehouse.duckdb"
REPORTS_DIR = Path(os.environ.get("BOOKSCOUT_REPORTS", "reports"))

GOODBOOKS_SHA = "6dd165b555a7b47b2dd36743a425776e641ff50c"
EXTENDED_SHA = "d1423bae1ba7ce6c80651aee3268770e85cc1cd2"
_GB = f"https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/{GOODBOOKS_SHA}"
_EXT = f"https://raw.githubusercontent.com/malcolmosh/goodbooks-10k-extended/{EXTENDED_SHA}"


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    sha256: str  # expected checksum of the raw file; a changed upstream file fails loudly


SOURCES = [
    Source("books", f"{_GB}/books.csv",
           "4d21d0e0433128657c752e3a3d0405ac0ec11675d6c70c64cb0abf4ab1acb76a"),
    Source("ratings", f"{_GB}/ratings.csv",
           "1ee8a97172bd6d97147a30d9cfb3029ac240bd27ba2aa9365981c051c65113f8"),
    Source("book_tags", f"{_GB}/book_tags.csv",
           "8ff2f0659be9ddbe10bf47ba33b5b69024f893f017ac665236f15bc97d862950"),
    Source("tags", f"{_GB}/tags.csv",
           "87f316957564fa21c316a4f50afc87f07906f478f990eec027aaca00c536c449"),
    Source("books_enriched", f"{_EXT}/books_enriched.csv",
           "13a938aa6cd7be91bc04173fea75506a490549e340f5542a106d6f4cf40975e4"),
]

EMBED_MODEL = os.environ.get("BOOKSCOUT_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_DIM = 384
POSITIVE_RATING = 4  # a rating of 4 or 5 counts as "liked"
SEED = 42
