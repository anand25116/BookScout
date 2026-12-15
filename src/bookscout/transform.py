"""Silver and gold layers: run the SQL models in src/bookscout/sql against the DuckDB warehouse."""

from __future__ import annotations

from pathlib import Path

import duckdb

from . import clean, config

SQL_DIR = Path(__file__).parent / "sql"

# The main Goodreads genres (the same list the extended dataset keeps), matched against shelf tags.
GENRE_VOCAB = [
    "art", "biography", "business", "chick-lit", "childrens", "christian", "classics",
    "comics", "contemporary", "cookbooks", "crime", "fantasy", "fiction", "graphic-novels",
    "historical-fiction", "history", "horror", "humor", "lgbt", "manga", "memoir", "music",
    "mystery", "nonfiction", "paranormal", "philosophy", "poetry", "psychology", "religion",
    "romance", "science", "science-fiction", "self-help", "spirituality", "sports",
    "suspense", "thriller", "travel", "young-adult",
]

BRONZE_TABLES = ["books", "ratings", "book_tags", "tags", "books_enriched"]


def connect(path: Path | str | None = None, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    path = Path(path or config.WAREHOUSE)
    if not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path), read_only=read_only)
    return con


def register_udfs(con: duckdb.DuckDBPyConnection) -> None:
    con.create_function("clean_description", clean.clean_description, ["VARCHAR"], "VARCHAR",
                        null_handling="special")
    con.create_function("authors_agree", clean.authors_agree, ["VARCHAR", "VARCHAR"], "BOOLEAN",
                        null_handling="special")
    con.create_function("text_hash", clean.text_hash, ["VARCHAR"], "VARCHAR")


def transform(con: duckdb.DuckDBPyConnection, bronze_dir: Path | None = None) -> None:
    bronze_dir = Path(bronze_dir or config.BRONZE_DIR)
    for name in BRONZE_TABLES:
        con.execute(f"create or replace view bronze_{name} as "
                    f"select * from read_parquet('{(bronze_dir / name).as_posix()}.parquet')")
    con.execute("create or replace table genre_vocab as select unnest(?::varchar[]) as genre",
                [GENRE_VOCAB])
    register_udfs(con)
    for sql_file in sorted(SQL_DIR.glob("*.sql")):
        con.execute(sql_file.read_text())
        print(f"  built {sql_file.stem}")
