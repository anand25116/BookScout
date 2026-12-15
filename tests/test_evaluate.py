import numpy as np
import scipy.sparse as sp

from bookscout.evaluate import load_ratings, make_splits, rank_top_k, user_metrics
from bookscout.recommenders import ALS, ContentKNN, Hybrid, Popularity, zscore_rows


def test_metrics_on_known_ranking():
    top = np.array([[5, 3, 9], [1, 2, 4]])
    recall, ndcg = user_metrics(top, [np.array([3]), np.array([7, 8])], k=3)
    assert recall.tolist() == [1.0, 0.0]
    assert np.isclose(ndcg[0], 1 / np.log2(3))
    assert ndcg[1] == 0.0


def test_rank_top_k_never_returns_rated_or_non_candidate_books():
    scores = np.array([[0, 9, 8, 7, 6, 5]], dtype=np.float32)
    history = sp.csr_matrix(([5.0], ([0], [1])), shape=(1, 6))
    top = rank_top_k(scores, history, candidates=np.array([1, 2, 4, 5]), k=2)
    assert top.tolist() == [[2, 4]]


def test_split_hides_ratings_from_training():
    rng = np.random.default_rng(0)
    u = np.repeat(np.arange(1, 201), 30).astype(np.int32)
    b = np.concatenate([rng.choice(np.arange(1, 101), 30, replace=False) for _ in range(200)])
    r = rng.choice([3.0, 4.0, 5.0], size=len(u)).astype(np.float32)
    wv, wt, _cv, ct, cold = make_splits(u, b, r, 200, 100, n_val=40, n_test=80, n_cold=10)
    assert not set(wv.users) & set(wt.users)
    for split in (wv, wt):
        for user, targets in zip(split.users, split.targets, strict=True):
            assert split.train[user, targets].nnz == 0          # targets were hidden
    assert ct.train[:, cold].nnz == 0                           # no rating of a cold book
    assert set(ct.candidates) == set(cold)


def test_models_learn_taste_groups_on_fixture(warehouse):
    con, _ = warehouse
    u, b, r = load_ratings(con)
    train = sp.csr_matrix((r, (u, b)), shape=(u.max() + 1, 9))
    pop = Popularity().fit(train)
    assert pop.counts.argmax() in (1, 2, 6)  # odd users (sci-fi) are the larger group
    als = ALS(factors=4, iterations=10).fit(train)
    s = als.score(np.array([1, 2]), train[[1, 2]])
    assert s[0, 6] > s[0, 4] and s[1, 4] > s[1, 6]  # user 1 sci-fi, user 2 crime


def test_hybrid_is_a_blend_of_z_scores():
    x = np.array([[0, 1, 2, 3]], dtype=np.float32)
    z = zscore_rows(x, np.array([1, 2, 3]))
    assert z[0, 0] == 0 and np.isclose(z[0, 1:].mean(), 0)

    class Const:
        def __init__(self, v): self.v = v
        def score(self, users, history): return np.tile(self.v, (len(users), 1))
    h = Hybrid(Const(x[0]), Const(-x[0]), weight=0.5)
    assert np.allclose(h.score(np.array([0]), None, cols=np.array([1, 2, 3]))[0, 1:], 0)


def test_content_knn_scores_neighbours_only():
    items = np.eye(4, dtype=np.float32)
    items[2] = items[1] * 0.8 + items[3] * 0.6
    m = ContentKNN("t", items, k=1, power=1.0)
    hist = sp.csr_matrix(([5.0], ([0], [1])), shape=(1, 4))
    s = m.score(np.array([0]), hist)
    assert s[0, 2] > 0 and s[0, 3] == 0
