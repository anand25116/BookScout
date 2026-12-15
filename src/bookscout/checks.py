"""Data checks that run after every build. Each query returns the number of offending rows;
anything above zero fails the pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import duckdb


@dataclass(frozen=True)
class Check:
    name: str
    sql: str


CHECKS = [
    Check("books: one row per book_id",
          "select count(*) - count(distinct book_id) from silver_books"),
    Check("books: every bronze book reaches silver",
          "select (select count(*) from bronze_books) - (select count(*) from silver_books)"),
    Check("ratings: no (user, book) duplicates",
          "select count(*) from (select user_id, book_id from silver_ratings "
          "group by 1, 2 having count(*) > 1)"),
    Check("ratings: every rating is 1-5",
          "select count(*) from silver_ratings where rating not between 1 and 5"),
    Check("ratings: every rated book exists",
          "select count(*) from silver_ratings r anti join silver_books b using (book_id)"),
    Check("ratings: no rows silently dropped",
          "select (select count(*) from bronze_ratings) - (select count(*) from silver_ratings)"),
    Check("descriptions: no blurb shared by books with different authors",
          "select count(*) from (select description from silver_books "
          "where description is not null group by 1 having count(distinct authors) > 1)"),
    Check("descriptions: quarantined or missing for under 3% of books",
          "select greatest(0, count(*) filter (where description is null) - 0.03 * count(*)) "
          "from silver_books"),
    Check("descriptions: no glued sentences left ('word.Next')",
          "select count(*) from silver_books "
          "where regexp_matches(description, '[a-z][.!?][A-Z][a-z]')"),
    Check("genres: at most 0.1% of books without a genre",
          "select greatest(0, count(*) filter (where len(genres) = 0) - 0.001 * count(*)) "
          "from silver_books"),
    Check("book text: one non-empty text and hash per book",
          "select (select count(*) from silver_books) - count(distinct book_id) "
          "+ count(*) filter (where text is null or text = '' or text_hash is null) "
          "from gold_book_text"),
]

EMBEDDING_CHECKS = [
    Check("embeddings: every book embedded with the current text",
          "select count(*) from gold_book_text t anti join embeddings e "
          "on e.book_id = t.book_id and e.text_hash = t.text_hash and e.model = $model"),
    Check("embeddings: vectors are unit length",
          "select count(*) from embeddings where model = $model "
          "and abs(sqrt(array_inner_product(vec, vec)) - 1) > 1e-3"),
]


def run_checks(con: duckdb.DuckDBPyConnection, model: str | None = None,
               raise_on_fail: bool = True, skip: tuple[str, ...] = ()) -> list[tuple[str, int]]:
    """`skip` takes name prefixes; the tests use it for rate thresholds meant for the full data."""
    results = []
    for check in CHECKS:
        if check.name.startswith(skip):
            continue
        results.append((check.name, int(con.execute(check.sql).fetchall()[0][0])))
    if model is not None:
        for check in EMBEDDING_CHECKS:
            bad = con.execute(check.sql, {"model": model}).fetchall()[0][0]
            results.append((check.name, int(bad)))
    for name, bad in results:
        print(f"  {'PASS' if bad == 0 else 'FAIL'}  {name}" + (f"  ({bad} rows)" if bad else ""))
    failed = [r for r in results if r[1] != 0]
    if failed and raise_on_fail:
        raise RuntimeError(f"{len(failed)} data check(s) failed: {[n for n, _ in failed]}")
    return results
