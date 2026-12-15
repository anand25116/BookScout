"""A small read-only API over the warehouse.

    uvicorn bookscout.api:app            # uses data/warehouse.duckdb and the real model
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

from . import config, embed, search
from .transform import connect


def create_app(db_path: Path | str | None = None, encoder=None,
               model: str = config.EMBED_MODEL) -> FastAPI:
    app = FastAPI(title="BookScout", version="2.0")
    con = connect(db_path or config.WAREHOUSE, read_only=True)
    state: dict = {"encoder": encoder}

    def encode_query(text: str):
        if state["encoder"] is None:  # load the model on first search, not at import time
            state["encoder"] = embed.sentence_transformer_encoder(model)
        return state["encoder"]([embed.QUERY_PREFIX + text])[0]

    @app.get("/health")
    def health():
        cur = con.cursor()
        books = cur.execute("select count(*) from silver_books").fetchall()[0][0]
        vecs = cur.execute("select count(*) from embeddings where model = ?",
                           [model]).fetchall()[0][0]
        return {"status": "ok", "books": books, "embedded": vecs, "model": model}

    @app.get("/search")
    def search_books(q: str = Query(..., min_length=2, max_length=300),
                     k: int = Query(10, ge=1, le=50), genre: str | None = None):
        return {"query": q, "results": search.search(con.cursor(), encode_query(q), k, genre,
                                                     model=model)}

    @app.get("/books/lookup")
    def lookup(title: str = Query(..., min_length=1)):
        book = search.find_book(con.cursor(), title)
        if book is None:
            raise HTTPException(404, "no books loaded")
        return book

    @app.get("/books/{book_id}/similar")
    def similar(book_id: int, k: int = Query(10, ge=1, le=50)):
        results = search.similar_books(con.cursor(), book_id, k, model=model)
        if not results:
            raise HTTPException(404, f"book {book_id} not found")
        return {"book_id": book_id, "results": results}

    return app


def __getattr__(name):  # `uvicorn bookscout.api:app` builds the app lazily
    if name == "app":
        return create_app()
    raise AttributeError(name)
