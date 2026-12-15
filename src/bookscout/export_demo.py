"""Precompute a small JSON for the portfolio demo: for popular books, the nearest neighbours by
TF-IDF (the original BookScout), by sentence embeddings, and by readers (books liked by the same
people), plus a few plain-language searches."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import normalize

from . import config, embed, search
from .evaluate import load_ratings, to_csr
from .recommenders import tfidf_vectors

DEMO_QUERIES = [
    "a heist in a fantasy city",
    "a cozy mystery in a small english village",
    "surviving alone on mars",
    "a family saga across generations in india",
    "how habits work and how to change them",
    "a ghost story in an old house",
]


def _neighbours(vectors, seeds, k):
    vecs = normalize(vectors)
    sims = vecs[seeds] @ vecs.T
    sims = np.asarray(sims.todense()) if hasattr(sims, "todense") else sims
    sims[:, 0] = -np.inf
    sims[np.arange(len(seeds)), seeds] = -np.inf
    top = np.argsort(-sims, axis=1)[:, :k]
    return top


def export(con, out: Path, n_books: int = 300, k: int = 6, encoder=None,
           model: str = config.EMBED_MODEL) -> dict:
    n = con.execute("select max(book_id) from silver_books").fetchall()[0][0]
    meta = {row[0]: row[1:] for row in con.execute(
        "select book_id, title, authors, year, genres, ratings_count from silver_books").fetchall()}
    # the most-rated books in English, so the picker is full of titles people know
    seeds = np.array([row[0] for row in con.execute(
        "select book_id from silver_books where language_code like 'en%' or language_code is null "
        "order by ratings_count desc limit ?", [n_books]).fetchall()])

    books = con.execute("select t.book_id, t.text, s.genres from gold_book_text t "
                        "join silver_books s using (book_id) order by book_id").fetchall()
    tfidf = tfidf_vectors([b[1] for b in books], [b[2] for b in books], n)
    emb = embed.load_matrix(con, model, n)
    u, b, r = load_ratings(con)
    liked = (to_csr(u, b, r, int(u.max()), n) >= 4).astype(np.float32)
    # each book as the set of readers who liked it; cosine between books = shared fans
    readers = liked.T.tocsr()

    methods = {"words": tfidf, "meaning": emb, "readers": readers}
    def same_title(a, b):  # another edition of the seed book is not a recommendation
        return meta[int(a)][0].lower() == meta[int(b)][0].lower()

    tops = {}
    for m, v in methods.items():
        cand = _neighbours(v, seeds, k + 4)
        tops[m] = [[x for x in row if not same_title(x, seed)][:k] for row, seed in zip(cand, seeds,
                                                                                         strict=True)]

    def card(bid):
        title, authors, year, genres, _ = meta[int(bid)]
        return {"id": int(bid), "t": title, "a": authors.split(",")[0].strip(),
                "y": year, "g": list(genres[:3])}

    demo = {
        "books": [{**card(bid), **{m: [int(x) for x in tops[m][i]] for m in methods}}
                  for i, bid in enumerate(seeds)],
        "lookup": {},
        "queries": [],
    }
    needed = {x for bk in demo["books"] for m in methods for x in bk[m]} - set(seeds.tolist())
    demo["lookup"] = {str(bid): card(bid) for bid in sorted(needed)}

    if encoder is None:
        encoder = embed.sentence_transformer_encoder(model)
    for q in DEMO_QUERIES:
        hits = search.search(con, encoder([embed.QUERY_PREFIX + q])[0], k=5, model=model)
        demo["queries"].append({"q": q, "hits": [
            {"t": h["title"], "a": h["authors"].split(",")[0], "y": h["year"],
             "s": round(float(h["score"]), 3)} for h in hits]})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(demo, ensure_ascii=False, separators=(",", ":")))
    print(f"  demo: {len(demo['books'])} books, {len(demo['queries'])} searches -> {out}")
    return demo
