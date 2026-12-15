"""Incremental embeddings: only books whose text hash (or the model) changed get re-encoded.

Vectors live next to the tables in DuckDB as FLOAT[384] and are searched with
array_cosine_similarity, so no separate vector database is needed at this size.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence

import duckdb
import numpy as np
import pandas as pd

from . import config

Encoder = Callable[[Sequence[str]], np.ndarray]

# bge models expect this prefix on short search queries (not on the documents)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def sentence_transformer_encoder(model_name: str = config.EMBED_MODEL) -> Encoder:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")

    def encode(texts: Sequence[str]) -> np.ndarray:
        return model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                            show_progress_bar=len(texts) > 500).astype(np.float32)

    return encode


def ensure_table(con: duckdb.DuckDBPyConnection, dim: int = config.EMBED_DIM) -> None:
    con.execute(f"""
        create table if not exists embeddings (
            book_id integer, model varchar, text_hash varchar, vec float[{dim}],
            primary key (book_id, model))""")


def embed_books(con: duckdb.DuckDBPyConnection, encode: Encoder, model: str = config.EMBED_MODEL,
                dim: int = config.EMBED_DIM, batch: int = 512) -> dict:
    ensure_table(con, dim)
    todo = con.execute("""
        select t.book_id, t.text, t.text_hash
        from gold_book_text t
        left join embeddings e on e.book_id = t.book_id and e.model = $model
        where e.text_hash is distinct from t.text_hash
        order by t.book_id""", {"model": model}).fetchall()
    total = con.execute("select count(*) from gold_book_text").fetchall()[0][0]
    for start in range(0, len(todo), batch):
        chunk = todo[start:start + batch]
        vecs = encode([text for _, text, _ in chunk])
        if vecs.shape != (len(chunk), dim):
            raise ValueError(f"encoder returned {vecs.shape}, expected {(len(chunk), dim)}")
        frame = pd.DataFrame({"book_id": [c[0] for c in chunk], "model": model,
                              "text_hash": [c[2] for c in chunk], "vec": list(vecs)})
        con.register("_new_vecs", frame)
        con.execute(f"insert or replace into embeddings select book_id, model, text_hash, "
                    f"vec::float[{dim}] from _new_vecs")
        con.unregister("_new_vecs")
    # books that left the catalog lose their vectors too
    removed = con.execute("""
        delete from embeddings where model = $model
          and book_id not in (select book_id from gold_book_text)""",
        {"model": model}).fetchall()[0]
    stats = {"books": total, "embedded": len(todo), "reused": total - len(todo),
             "removed": int(removed[0]) if removed else 0}
    print(f"  embeddings: {stats['embedded']:,} encoded, {stats['reused']:,} reused")
    return stats


def load_matrix(con: duckdb.DuckDBPyConnection, model: str = config.EMBED_MODEL,
                n_books: int | None = None) -> np.ndarray:
    """Dense (n_books + 1, dim) matrix indexed by book_id (row 0 unused)."""
    rows = con.execute("select book_id, vec from embeddings where model = $model order by book_id",
                       {"model": model}).fetchall()
    n = n_books or max(b for b, _ in rows)
    mat = np.zeros((n + 1, len(rows[0][1])), dtype=np.float32)
    for bid, vec in rows:
        mat[bid] = vec
    return mat
