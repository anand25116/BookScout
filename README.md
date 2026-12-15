# BookScout

Semantic book search and recommendations, built as a tested data pipeline on 6 million real Goodreads ratings.

BookScout started as a Flask app that ran TF-IDF over a CSV it filled one Google Books lookup at a time. Version 2 keeps the idea (find books like the ones you loved) and rebuilds it properly. It uses a real dataset, a DuckDB warehouse with data checks on every build, and sentence embeddings searched inside DuckDB. An offline evaluation then shows which recommender actually works, and when.

**Headline results** (4,997 held-out readers, NDCG@10, 95% bootstrap CIs in [reports/results.md](reports/results.md)):

| | Books with ratings | Books nobody has rated yet |
|---|---:|---:|
| Random order | – | 0.009 |
| Most popular | 0.089 | 0.009 |
| TF-IDF neighbours (the original BookScout features) | 0.160 | 0.313 |
| Embedding neighbours (bge-small) | 0.174 | 0.297 |
| ALS collaborative filtering | 0.320 | 0.009 |
| **Hybrid** | **0.338** | **0.328** |

- On books with ratings, the hybrid (ALS plus embedding neighbours) beats ALS alone by +0.018 NDCG@10, with a paired 95% CI of +0.016 to +0.020. Recall@10 rises from 28.6% to 30.1%.
- On brand-new books, collaborative filtering is no better than random because nobody has rated them. Content carries the ranking there, and the hybrid scores 36 times random.
- Embeddings beat TF-IDF on warm books (+0.014), but TF-IDF wins on cold ones (+0.016). Titles and series names are strong signals, and TF-IDF matches them exactly. Both numbers are reported as they came out.

## What it does

```
goodbooks-10k (pinned commit, sha256-checked)
  └─ bronze   raw CSV → parquet, manifest with checksums and row counts
      └─ silver   ratings, books, genres; descriptions cleaned or quarantined (DuckDB SQL)
          └─ gold    one text per book + text hash
              ├─ embeddings   bge-small-en-v1.5, FLOAT[384] in DuckDB, re-encoded only when the hash changes
              ├─ evaluation   popularity · TF-IDF · embeddings · ALS · hybrid · cold-start bridge
              └─ API          FastAPI: /search, /books/{id}/similar, /books/lookup
```

- **Data:** [goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k), which has 5,976,479 ratings from 53,424 readers on 10,000 books, plus descriptions from the [extended edition](https://github.com/malcolmosh/goodbooks-10k-extended). Both are pinned to a commit, and every file is checked against a sha256 before it lands.
- **Warehouse:** DuckDB. The models are plain SQL files in [`src/bookscout/sql`](src/bookscout/sql), with small Python UDFs for text cleaning.
- **Vector search:** embeddings are stored next to the tables as `FLOAT[384]` and searched with `array_cosine_similarity`. At 10k books there is no need for a separate vector database.
- **Incremental embeddings:** each book's text has a hash. A rebuild re-encodes only books whose text changed, and a data check fails if any vector is stale.

## What the data checks caught

13 checks run after every build ([`checks.py`](src/bookscout/checks.py)). Building them turned up real problems:

- **171 descriptions belonged to a different book.** In the extended dataset, some rows carry a neighbouring book's blurb *and* authors. For example, *Dune Messiah* is credited to John Grisham with a Grisham blurb. The pipeline compares author surnames with goodbooks' own author list and quarantines the description when they disagree. Afterwards, no blurb is shared by books with different authors, and a check keeps it that way.
- **5,075 descriptions had sentences glued together** by the original scrape, like "FAME AND FORTUNE.LOSING MEANS CERTAIN DEATH". They are fixed in silver, and a check fails if any are left.
- **Shelf tags** had 6 rows with zero or negative counts and 8 duplicate (book, tag) pairs. Genres come from goodbooks' own shelves rather than the extended file, because the extended file's rows can be shifted.

## Two traps, measured

- **Averaging a reader into one vector** (the obvious content approach) scores NDCG@10 0.038, which is below popularity. A shelf with fantasy and true crime on it averages to a point close to neither. Scoring a book by whether it is among the 5 nearest neighbours of books the reader liked scores 0.174.
- **Breaking ties by id** makes ALS look like it can recommend new books. It gives every unrated book the same score. Sort those ties by `book_id` and it scores 0.179 on cold books, 20 times random, only because goodbooks numbers its books roughly by popularity. The evaluation breaks ties randomly.

## Evaluation protocol

- 7,000 readers with at least 10 liked books (4-5 stars) are drawn with seed 42: 2,000 for validation and 5,000 for test. 20% of each one's ratings are hidden, and every other rating is training data. Readers whose hidden ratings include no liked book drop out, which leaves 1,999 and 4,997.
- A hit is a hidden 4-5 star book in the top 10. Books the reader has already rated are never recommended.
- Every setting is chosen on validation readers only: neighbourhood size, similarity sharpening, rating weights, ALS factors, regularisation and alpha, and the blend weight. Test readers are scored once.
- **Cold start:** 1,000 random books lose all their ratings before training. Readers who liked at least one of them get a top 10 drawn from those 1,000. The *bridge* learns a ridge map from embeddings to ALS item factors on rated books, then predicts factors for the new ones.
- Confidence intervals come from 1,000 bootstrap resamples of test readers. Differences between methods use paired bootstraps.
- The evaluation takes about 8 minutes on a 4-core CPU, and a second run reproduced every number exactly.

## Run it

```bash
pip install -e ".[embed,dev]"
bookscout all          # ingest → build + checks → embed → evaluate → report  (~20 min on CPU, most of it embedding)
bookscout search "a heist in a fantasy city"
uvicorn bookscout.api:app
```

```
$ bookscout search "a heist in a fantasy city"
0.711  The Republic of Thieves (Gentleman Bastard, #3) — Scott Lynch
0.702  The Magic Thief (Magic Thief, #1) — Sarah Prineas
0.699  Making Money (Discworld, #36; Moist Von Lipwig, #2) — Terry Pratchett
```

Tests run on a small fixture warehouse with a deterministic fake encoder, so CI needs no model download:

```bash
pytest -q     # 26 tests: cleaning rules, quarantine, checks, incremental embedding, splits, metrics, API
```

## Layout

```
src/bookscout/
  ingest.py         bronze: pinned downloads, checksums, parquet, manifest
  sql/*.sql         silver and gold models
  clean.py          description cleaning and the author-agreement rule
  checks.py         data checks (fail the build on any bad row)
  embed.py          incremental embeddings
  search.py         vector search in DuckDB
  recommenders.py   popularity, content kNN, ALS, bridge, hybrid
  evaluate.py       splits, metrics, tuning on validation, bootstrap CIs, ablations
  report.py         reports/results.md
  export_demo.py    reports/demo.json for the portfolio page
  api.py            FastAPI service
```

## Caveats

- goodbooks-10k is the 10,000 most-rated books on Goodreads as of 2017, so it is dense and popular by design. Long-tail catalogues would favour content methods more.
- The ratings file has no timestamps, so the held-out split is random per reader rather than by time.
- Per its README, the extended dataset filled 1,833 books from the Goodreads API after the API was retired. This project uses the published file as-is and quarantines rows that fail the author check.

Data: [goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) by Zygmunt Zając ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)); descriptions from [goodbooks-10k-extended](https://github.com/malcolmosh/goodbooks-10k-extended).
