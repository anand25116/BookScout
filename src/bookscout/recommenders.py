"""The recommenders being compared. Every model scores all books for a batch of users.

Scores come back as a dense (n_users, n_books + 1) array indexed by book_id; column 0 is unused.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize


def profile_weights(history: sp.csr_matrix, scheme: str) -> sp.csr_matrix:
    """Turn a user's star ratings into weights for averaging the books they read.

    liked  : 4-5 stars count 1, everything else 0 (what the user enjoyed)
    signed : stars - 3, so a 1-star book pushes the profile away from similar books
    """
    w = history.copy().astype(np.float32)
    if scheme == "liked":
        w.data = (w.data >= 4).astype(np.float32)
    elif scheme == "signed":
        w.data = w.data - 3.0
    else:
        raise ValueError(scheme)
    w.eliminate_zeros()
    return w


class Popularity:
    name = "popularity"

    def fit(self, train: sp.csr_matrix) -> Popularity:
        self.counts = np.asarray((train >= 4).sum(axis=0)).ravel().astype(np.float32)
        return self

    def score(self, users: np.ndarray, history: sp.csr_matrix) -> np.ndarray:
        return np.tile(self.counts, (len(users), 1))


def content_neighbours(item_vectors, k: int, power: float) -> sp.csr_matrix:
    """For every book keep its k most similar books by cosine similarity (raised to `power`, which
    sharpens the gap between close and loose matches). Row 0 is padding and stays empty."""
    sims = item_vectors @ item_vectors.T
    sims = np.asarray(sims.todense() if sp.issparse(sims) else sims, dtype=np.float32)
    np.fill_diagonal(sims, 0.0)
    sims[0, :] = 0.0
    sims[:, 0] = 0.0
    idx = np.argpartition(-sims, k, axis=1)[:, :k]
    vals = np.take_along_axis(sims, idx, axis=1).clip(min=0.0) ** power
    rows = np.repeat(np.arange(sims.shape[0]), k)
    knn = sp.csr_matrix((vals.ravel(), (rows, idx.ravel())), shape=sims.shape)
    knn.eliminate_zeros()
    return knn


class ContentKNN:
    """Content-based item-kNN: a book scores highly when it is among the closest neighbours of
    books the user rated well. Shared by TF-IDF and the sentence embeddings so the two differ only
    in the item vectors. No ratings are used, so it works for books nobody has rated yet."""

    def __init__(self, name: str, item_vectors, k: int = 20, power: float = 3.0,
                 scheme: str = "liked"):
        self.name, self.k, self.power, self.scheme = name, k, power, scheme
        self.neighbours = content_neighbours(item_vectors, k, power)

    def fit(self, train: sp.csr_matrix) -> ContentKNN:
        return self

    def score(self, users: np.ndarray, history: sp.csr_matrix) -> np.ndarray:
        w = profile_weights(history, self.scheme)
        return np.asarray((w @ self.neighbours).todense(), dtype=np.float32)


class ContentCentroid:
    """Ablation: average the vectors of every book a user liked into one profile and rank by
    similarity to it. Kept to show why the neighbour version above replaced it."""

    def __init__(self, name: str, item_vectors, scheme: str = "liked"):
        self.name, self.items, self.scheme = name, item_vectors, scheme

    def fit(self, train):
        return self

    def score(self, users: np.ndarray, history: sp.csr_matrix) -> np.ndarray:
        profile = profile_weights(history, self.scheme) @ self.items
        out = profile @ self.items.T
        return np.asarray(out.todense() if sp.issparse(out) else out, dtype=np.float32)


def tfidf_vectors(texts: list[str], genres: list[list[str]], n_books: int) -> sp.csr_matrix:
    """The original BookScout features: word and bigram TF-IDF plus genre one-hots at weight 0.5.
    texts/genres are indexed by book_id - 1."""
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.8,
                            sublinear_tf=True, dtype=np.float32)
    words = tfidf.fit_transform(texts)
    genre = MultiLabelBinarizer(sparse_output=True).fit_transform(genres).astype(np.float32)
    items = normalize(sp.hstack([words, genre * 0.5]).tocsr())
    pad = sp.csr_matrix((1, items.shape[1]), dtype=np.float32)
    out = sp.vstack([pad, items]).tocsr()
    assert out.shape[0] == n_books + 1
    return out


class ALS:
    """Implicit-feedback matrix factorisation on 4-5 star ratings (Hu, Koren & Volinsky 2008)."""

    name = "als"

    def __init__(self, factors=128, regularization=0.05, alpha=10.0, iterations=20, seed=42):
        self.params = dict(factors=factors, regularization=regularization, alpha=alpha,
                           iterations=iterations, random_state=seed)

    def fit(self, train: sp.csr_matrix) -> ALS:
        from implicit.cpu.als import AlternatingLeastSquares

        liked = (train >= 4).astype(np.float32).tocsr()
        liked.eliminate_zeros()
        model = AlternatingLeastSquares(**self.params, calculate_training_loss=False)
        model.fit(liked, show_progress=False)
        self.user_factors = np.asarray(model.user_factors)
        self.item_factors = np.asarray(model.item_factors)
        return self

    def score(self, users: np.ndarray, history: sp.csr_matrix) -> np.ndarray:
        return self.user_factors[users] @ self.item_factors.T


class EmbeddingBridge:
    """Cold-start trick: learn a linear map from a book's text embedding to its ALS factors on
    books that have ratings, then give brand-new books predicted factors."""

    name = "als_bridge"

    def __init__(self, als: ALS, embeddings: np.ndarray, warm_items: np.ndarray, ridge=1.0):
        from sklearn.linear_model import Ridge

        reg = Ridge(alpha=ridge).fit(embeddings[warm_items], als.item_factors[warm_items])
        self.user_factors = als.user_factors
        self.item_factors = reg.predict(embeddings).astype(np.float32)

    def fit(self, train):
        return self

    def score(self, users: np.ndarray, history: sp.csr_matrix) -> np.ndarray:
        return self.user_factors[users] @ self.item_factors.T


def zscore_rows(x: np.ndarray, cols: np.ndarray) -> np.ndarray:
    sub = x[:, cols]
    mu = sub.mean(axis=1, keepdims=True)
    sd = sub.std(axis=1, keepdims=True) + 1e-9
    out = np.zeros_like(x)
    out[:, cols] = (sub - mu) / sd
    return out


class Hybrid:
    """Blend collaborative and content scores after putting each on a per-user z-scale."""

    def __init__(self, collab, content, weight: float, name: str = "hybrid"):
        self.collab, self.content, self.weight, self.name = collab, content, weight, name

    def fit(self, train):
        return self

    def score(self, users: np.ndarray, history: sp.csr_matrix, cols: np.ndarray | None = None):
        a = self.collab.score(users, history)
        b = self.content.score(users, history)
        cols = cols if cols is not None else np.arange(1, a.shape[1])
        return (1 - self.weight) * zscore_rows(a, cols) + self.weight * zscore_rows(b, cols)
