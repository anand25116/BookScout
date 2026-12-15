"""Offline evaluation on held-out ratings.

Warm start : 20% of each test user's ratings are hidden; models must rank the hidden 4-5 star
             books above the other ~10k books the user hasn't rated.
Cold start : 1,000 books lose every rating (as if just published). Models rank those 1,000 for
             users who went on to like at least one of them.

Hyperparameters and blend weights are picked on separate validation users, never on test users.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from . import config, embed
from .recommenders import (
    ALS,
    ContentCentroid,
    ContentKNN,
    EmbeddingBridge,
    Hybrid,
    Popularity,
    tfidf_vectors,
)

K = 10


@dataclass
class Split:
    train: sp.csr_matrix          # (n_users + 1, n_books + 1) star ratings the models may see
    users: np.ndarray             # evaluated users
    targets: list[np.ndarray]     # per user: book_ids to find
    candidates: np.ndarray        # book_ids eligible for ranking


def load_ratings(con) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = con.execute("select user_id, book_id, rating from silver_ratings").fetchnumpy()
    return (arr["user_id"].astype(np.int32), arr["book_id"].astype(np.int32),
            arr["rating"].astype(np.float32))


def to_csr(u, b, r, n_users, n_books) -> sp.csr_matrix:
    return sp.csr_matrix((r, (u, b)), shape=(n_users + 1, n_books + 1), dtype=np.float32)


def make_splits(u, b, r, n_users, n_books, n_val=2000, n_test=5000, holdout=0.2,
                n_cold=1000, seed=config.SEED):
    rng = np.random.default_rng(seed)
    liked_per_user = np.bincount(u[r >= 4], minlength=n_users + 1)
    eligible = np.flatnonzero(liked_per_user >= 10)
    chosen = rng.choice(eligible, size=n_val + n_test, replace=False)
    val_users, test_users = np.sort(chosen[:n_val]), np.sort(chosen[n_val:])

    in_eval = np.zeros(n_users + 1, dtype=bool)
    in_eval[chosen] = True
    hidden = in_eval[u] & (rng.random(len(u)) < holdout)

    cold_books = np.sort(rng.choice(np.arange(1, n_books + 1), size=n_cold, replace=False))
    is_cold = np.zeros(n_books + 1, dtype=bool)
    is_cold[cold_books] = True

    def warm(users, train_mask):
        train = to_csr(u[train_mask], b[train_mask], r[train_mask], n_users, n_books)
        pick = hidden & np.isin(u, users) & (r >= 4)
        return _split(train, u[pick], b[pick], users, np.arange(1, n_books + 1))

    warm_val = warm(val_users, ~hidden)
    warm_test = warm(test_users, ~hidden)

    # cold start: no model sees any rating of a cold book; eval users' hidden ratings stay hidden
    cold_train_mask = ~hidden & ~is_cold[b]
    cold_train = to_csr(u[cold_train_mask], b[cold_train_mask], r[cold_train_mask],
                        n_users, n_books)
    pick = is_cold[b] & (r >= 4) & np.isin(u, test_users)
    cold_test = _split(cold_train, u[pick], b[pick], test_users, cold_books)
    pick = is_cold[b] & (r >= 4) & np.isin(u, val_users)
    cold_val = _split(cold_train, u[pick], b[pick], val_users, cold_books)
    return warm_val, warm_test, cold_val, cold_test, cold_books


def _split(train, tu, tb, users, candidates) -> Split:
    order = np.argsort(tu, kind="stable")
    tu, tb = tu[order], tb[order]
    keep = np.isin(users, np.unique(tu))
    users = users[keep]
    starts = np.searchsorted(tu, users)
    ends = np.searchsorted(tu, users, side="right")
    targets = [tb[s:e] for s, e in zip(starts, ends, strict=True)]
    return Split(train, users, targets, candidates)


def rank_top_k(scores: np.ndarray, history: sp.csr_matrix, candidates: np.ndarray,
               k: int = K) -> np.ndarray:
    """Top-k book_ids per row among candidates, never recommending a book the user already rated."""
    s = np.full_like(scores, -np.inf)
    s[:, candidates] = scores[:, candidates]
    rows, cols = history.nonzero()
    s[rows, cols] = -np.inf
    top = np.argpartition(-s, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(s, top, axis=1), axis=1, kind="stable")
    return np.take_along_axis(top, order, axis=1)


def user_metrics(top: np.ndarray, targets: list[np.ndarray], k: int = K):
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    recall, ndcg = np.zeros(len(targets)), np.zeros(len(targets))
    for i, t in enumerate(targets):
        hits = np.isin(top[i], t)
        recall[i] = hits.sum() / min(k, len(t))
        ndcg[i] = (hits * discounts).sum() / discounts[: min(k, len(t))].sum()
    return recall, ndcg


def evaluate(model, split: Split, batch: int = 1000, k: int = K, rng=None) -> dict:
    recalls, ndcgs, recommended = [], [], set()
    for s in range(0, len(split.users), batch):
        users = split.users[s:s + batch]
        history = split.train[users]
        if model == "random":
            scores = rng.random((len(users), split.train.shape[1])).astype(np.float32)
        elif isinstance(model, Hybrid):
            scores = model.score(users, history, cols=split.candidates)
        else:
            scores = model.score(users, history)
        # ties (e.g. every cold book scored 0) are broken randomly rather than by book_id
        if rng is not None:
            scores = scores + rng.random(scores.shape).astype(np.float32) * 1e-6
        top = rank_top_k(scores, history, split.candidates, k)
        r, n = user_metrics(top, split.targets[s:s + batch], k)
        recalls.append(r)
        ndcgs.append(n)
        recommended.update(np.unique(top).tolist())
    recall, ndcg = np.concatenate(recalls), np.concatenate(ndcgs)
    return {"recall": recall, "ndcg": ndcg,
            "coverage": len(recommended) / len(split.candidates)}


def bootstrap_ci(values: np.ndarray, n: int = 1000, seed: int = config.SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(res: dict) -> dict:
    lo, hi = bootstrap_ci(res["ndcg"])
    return {"recall@10": round(float(res["recall"].mean()), 4),
            "ndcg@10": round(float(res["ndcg"].mean()), 4),
            "ndcg@10_ci95": [round(lo, 4), round(hi, 4)],
            "coverage": round(res["coverage"], 4)}


def paired_diff_ci(a: np.ndarray, b: np.ndarray, n: int = 1000, seed: int = config.SEED):
    d = a - b
    lo, hi = bootstrap_ci(d, n, seed)
    return {"mean": round(float(d.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)]}


def run(con, model_name: str = config.EMBED_MODEL, out_dir=None, quick: bool = False) -> dict:
    t0 = time.time()
    out_dir = out_dir or config.REPORTS_DIR
    n_books = con.execute("select max(book_id) from silver_books").fetchall()[0][0]
    u, b, r = load_ratings(con)
    n_users = int(u.max())
    sizes = dict(n_val=400, n_test=1000, n_cold=1000) if quick else {}
    warm_val, warm_test, cold_val, cold_test, cold_books = make_splits(
        u, b, r, n_users, n_books, **sizes)
    print(f"  split: {len(warm_test.users):,} test users, {len(warm_val.users):,} validation users")

    books = con.execute("select t.book_id, t.text, s.genres from gold_book_text t "
                        "join silver_books s using (book_id) order by book_id").fetchall()
    assert [row[0] for row in books] == list(range(1, n_books + 1))
    tfidf = tfidf_vectors([row[1] for row in books], [row[2] for row in books], n_books)
    emb = embed.load_matrix(con, model_name, n_books)

    # 1) neighbourhood size, sharpening and rating weights for content models, on validation users
    content = {}
    for name, vecs in [("tfidf", tfidf), ("embedding", emb)]:
        trials = []
        for k in (3, 5, 10, 20, 50):
            for power in (1.0, 3.0):
                m = ContentKNN(name, vecs, k, power)
                for scheme in ("liked", "signed"):
                    m.scheme = scheme
                    trials.append((evaluate(m, warm_val)["ndcg"].mean(), k, power, scheme))
        _, k, power, scheme = max(trials)
        content[name] = ContentKNN(name, vecs, k, power, scheme)
        print(f"  {name}: k={k} power={power} weights={scheme}")

    # 2) ALS hyperparameters on validation users
    grid = [dict(factors=f, regularization=reg, alpha=a)
            for f in (32, 64, 128) for reg in (0.01, 0.1) for a in (1.0, 5.0, 20.0)]
    if quick:
        grid = grid[:2]
    scored = []
    for params in grid:
        m = ALS(**params).fit(warm_val.train)
        scored.append((evaluate(m, warm_val)["ndcg"].mean(), params))
    best_als = max(scored, key=lambda x: x[0])[1]
    print(f"  als: best {best_als}")
    als = ALS(**best_als).fit(warm_test.train)  # same training data as val (all non-hidden)

    # 3) blend weight on validation users
    weights = [round(w, 2) for w in np.arange(0.0, 1.01, 0.1)]
    als_val = als  # validation and test users share one training matrix
    blend = {(c, w): evaluate(Hybrid(als_val, content[c], w), warm_val)["ndcg"].mean()
             for c in content for w in weights}
    best_c, best_w = max(blend, key=blend.get)
    print(f"  hybrid: ALS + {best_c}, content weight {best_w}")
    hybrid = Hybrid(als, content[best_c], best_w)

    warm = {}
    raw = {}
    warm_models = [Popularity().fit(warm_test.train), content["tfidf"], content["embedding"],
                   als, hybrid]
    for m in warm_models:
        raw[m.name] = evaluate(m, warm_test)
        warm[m.name] = summarise(raw[m.name])
        print(f"  warm  {m.name:<12} {warm[m.name]}")

    # cold start
    als_cold = ALS(**best_als).fit(cold_test.train)
    warm_items = np.setdiff1d(np.arange(1, n_books + 1), cold_books)
    bridge = EmbeddingBridge(als_cold, emb, warm_items)
    bridge_val = bridge  # same training matrix for cold validation and test users
    cold_blend = {(c, w): evaluate(Hybrid(bridge_val, content[c], w), cold_val,
                                   rng=np.random.default_rng(1))["ndcg"].mean()
                  for c in content for w in weights}
    cold_c, bridge_hybrid_w = max(cold_blend, key=cold_blend.get)
    print(f"  cold hybrid: bridge + {cold_c}, content weight {bridge_hybrid_w}")
    cold_models = [("random", "random"), ("popularity", Popularity().fit(cold_test.train)),
                   ("als", als_cold), ("tfidf", content["tfidf"]),
                   ("embedding", content["embedding"]), ("als_bridge", bridge),
                   ("hybrid", Hybrid(bridge, content[cold_c], bridge_hybrid_w))]
    cold, cold_raw = {}, {}
    for name, m in cold_models:
        cold_raw[name] = evaluate(m, cold_test, rng=np.random.default_rng(config.SEED))
        cold[name] = summarise(cold_raw[name])
        print(f"  cold  {name:<12} {cold[name]}")

    report = {
        "dataset": {"ratings": len(u), "users": n_users, "books": int(n_books)},
        "protocol": {"k": K, "test_users": len(warm_test.users),
                     "validation_users": len(warm_val.users),
                     "hidden_share": 0.2, "liked": "4-5 stars",
                     "cold_books": len(cold_books),
                     "cold_test_users": len(cold_test.users), "seed": config.SEED},
        "chosen": {**{f"{n}_knn": {"k": m.k, "power": m.power, "weights": m.scheme}
                      for n, m in content.items()},
                   "als": best_als,
                   "hybrid": {"content": best_c, "content_weight": best_w},
                   "cold_hybrid": {"content": cold_c, "content_weight": bridge_hybrid_w},
                   "embedding_model": model_name},
        "warm": warm,
        "cold": cold,
        "comparisons": {
            "warm_hybrid_minus_als_ndcg": paired_diff_ci(raw["hybrid"]["ndcg"], raw["als"]["ndcg"]),
            "warm_embedding_minus_tfidf_ndcg": paired_diff_ci(raw["embedding"]["ndcg"],
                                                              raw["tfidf"]["ndcg"]),
            "cold_embedding_minus_tfidf_ndcg": paired_diff_ci(cold_raw["embedding"]["ndcg"],
                                                              cold_raw["tfidf"]["ndcg"]),
            "cold_hybrid_minus_best_content_ndcg": paired_diff_ci(
                cold_raw["hybrid"]["ndcg"],
                max(cold_raw["tfidf"]["ndcg"], cold_raw["embedding"]["ndcg"], key=np.mean)),
        },
        "runtime_seconds": round(time.time() - t0, 1),
    }
    if not quick:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def run_ablations(con, model_name: str = config.EMBED_MODEL, out_dir=None) -> dict:
    """Two things that looked reasonable and weren't, measured on the same test split and with the
    settings chosen in results.json. Appends an "ablations" block to results.json."""
    out_dir = out_dir or config.REPORTS_DIR
    path = out_dir / "results.json"
    report = json.loads(path.read_text())
    n_books = con.execute("select max(book_id) from silver_books").fetchall()[0][0]
    u, b, r = load_ratings(con)
    _, warm_test, _, cold_test, _ = make_splits(u, b, r, int(u.max()), n_books)
    emb = embed.load_matrix(con, model_name, n_books)

    # 1) one averaged profile per reader instead of nearest neighbours
    centroid = summarise(evaluate(ContentCentroid("embedding", emb), warm_test))

    # 2) cold-start ties: ALS gives every unrated book the same score. Sorting ties by book_id
    #    quietly favours popular books, because goodbooks numbers its books roughly by popularity.
    als_cold = ALS(**report["chosen"]["als"]).fit(cold_test.train)

    class TiesByBookId:
        def score(self, users, history):
            s = als_cold.score(users, history).astype(np.float64)
            return s - np.arange(s.shape[1]) * 1e-9  # equal scores: lower book_id first

    ties_by_id = summarise(evaluate(TiesByBookId(), cold_test))

    report["ablations"] = {
        "warm_embedding_centroid": centroid,
        "cold_als_ties_broken_by_book_id": ties_by_id,
    }
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"  ablation centroid {centroid}\n  ablation ties-by-id {ties_by_id}")
    return report["ablations"]
