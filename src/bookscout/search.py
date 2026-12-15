"""Vector search inside DuckDB: plain-language queries and "more like this book"."""

from __future__ import annotations

import duckdb
import numpy as np

from . import config

_COLUMNS = "b.book_id, b.title, b.authors, b.year, b.genres, b.average_rating, b.image_url"


def _rows(con, sql: str, params: dict) -> list[dict]:
    cur = con.execute(sql, params)
    names = [d[0] for d in cur.description]
    return [dict(zip(names, row, strict=True)) for row in cur.fetchall()]


def search(con: duckdb.DuckDBPyConnection, query_vec: np.ndarray, k: int = 10,
           genre: str | None = None, model: str = config.EMBED_MODEL,
           dim: int = config.EMBED_DIM) -> list[dict]:
    sql = f"""
        select {_COLUMNS},
               round(array_cosine_similarity(e.vec, $q::float[{dim}])::double, 4) as score
        from embeddings e join silver_books b using (book_id)
        where e.model = $model and ($genre is null or list_contains(b.genres, $genre))
        order by score desc, b.book_id
        limit $k"""
    return _rows(con, sql, {"q": np.asarray(query_vec, dtype=np.float32).tolist(),
                            "model": model, "genre": genre, "k": k})


def similar_books(con: duckdb.DuckDBPyConnection, book_id: int, k: int = 10,
                  model: str = config.EMBED_MODEL) -> list[dict]:
    sql = f"""
        with seed as (select vec from embeddings where book_id = $id and model = $model)
        select {_COLUMNS},
               round(array_cosine_similarity(e.vec, seed.vec)::double, 4) as score
        from embeddings e cross join seed join silver_books b using (book_id)
        where e.model = $model and e.book_id <> $id
        order by score desc, b.book_id
        limit $k"""
    return _rows(con, sql, {"id": book_id, "model": model, "k": k})


def find_book(con: duckdb.DuckDBPyConnection, title: str) -> dict | None:
    """Best title match: exact (case-insensitive) first, then closest by Jaro-Winkler,
    breaking ties toward the more-rated edition."""
    sql = f"""
        select {_COLUMNS}
        from silver_books b
        order by lower(b.title) = lower($t) desc,
                 jaro_winkler_similarity(lower(b.title), lower($t)) desc,
                 b.ratings_count desc
        limit 1"""
    rows = _rows(con, sql, {"t": title})
    return rows[0] if rows else None
