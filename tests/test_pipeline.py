import pytest

from bookscout import checks, config
from bookscout.embed import embed_books
from conftest import fake_encoder

# 2 of 8 fixture books lack a usable description on purpose; that rate check is for full data
SKIP = ("descriptions: quarantined",)


def test_all_checks_pass_on_fixture(warehouse):
    con, _ = warehouse
    results = checks.run_checks(con, model=config.EMBED_MODEL, skip=SKIP)
    assert all(bad == 0 for _, bad in results)


def test_shifted_row_is_quarantined(warehouse):
    con, _ = warehouse
    status = dict(con.execute("select book_id, description_status from silver_books").fetchall())
    assert status[2] == "author_mismatch"  # Dune Messiah carrying a Grisham blurb
    assert status[3] == "ok"
    assert status[5] == "ok"               # Andre Dubus III still matches
    assert status[7] == "ok"               # Arabic names compare too
    assert status[8] == "missing"
    desc = con.execute("select description from silver_books where book_id = 2").fetchall()[0][0]
    assert desc is None


def test_descriptions_cleaned(warehouse):
    con, _ = warehouse
    d = dict(con.execute("select book_id, description from silver_books").fetchall())
    assert d[1] == "A desert planet. The spice must flow. Visit today."
    assert d[6] == "Stranded on MARS. ALONE he must survive."


def test_genres_from_shelves_skip_noise(warehouse):
    con, _ = warehouse
    g = dict(con.execute("select book_id, genres from silver_books").fetchall())
    assert g[1] == ["science-fiction", "fiction"]   # 'to-read' is not a genre
    assert g[4] == ["mystery", "fiction"]           # duplicate (book, tag) row counted once
    assert g[6] == ["science-fiction"]              # negative shelf count dropped


def test_check_fails_on_duplicate_rating(warehouse):
    con, _ = warehouse
    con.execute("insert into silver_ratings select * from silver_ratings limit 1")
    with pytest.raises(RuntimeError, match="data check"):
        checks.run_checks(con, skip=SKIP)


def test_embedding_is_incremental(warehouse):
    con, _ = warehouse
    assert embed_books(con, fake_encoder)["embedded"] == 0
    con.execute("update gold_book_text set text = text || ' New edition.', "
                "text_hash = text_hash(text || ' New edition.') where book_id = 4")
    stats = embed_books(con, fake_encoder)
    assert stats["embedded"] == 1 and stats["reused"] == 7
    checks.run_checks(con, model=config.EMBED_MODEL, skip=SKIP)


def test_stale_embedding_fails_check(warehouse):
    con, _ = warehouse
    con.execute("update gold_book_text set text_hash = 'changed' where book_id = 1")
    with pytest.raises(RuntimeError):
        checks.run_checks(con, model=config.EMBED_MODEL, skip=SKIP)
