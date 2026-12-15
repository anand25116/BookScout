from fastapi.testclient import TestClient

from bookscout.api import create_app
from conftest import fake_encoder


def client(warehouse):
    con, db = warehouse
    con.close()
    return TestClient(create_app(db, encoder=fake_encoder))


def test_health(warehouse):
    r = client(warehouse).get("/health")
    assert r.json()["books"] == 8 and r.json()["embedded"] == 8


def test_search_finds_the_matching_book(warehouse):
    r = client(warehouse).get("/search", params={"q": "stranded on mars alone", "k": 3})
    assert r.status_code == 200
    assert r.json()["results"][0]["title"] == "The Martian"


def test_search_genre_filter(warehouse):
    r = client(warehouse).get("/search", params={"q": "lawyer", "genre": "mystery"})
    assert {b["title"] for b in r.json()["results"]} == {"Murder on the Orient Express"}


def test_similar_excludes_seed_and_404s(warehouse):
    c = client(warehouse)
    r = c.get("/books/1/similar", params={"k": 3})
    assert r.status_code == 200 and 1 not in [b["book_id"] for b in r.json()["results"]]
    assert c.get("/books/999/similar").status_code == 404


def test_lookup_is_forgiving(warehouse):
    r = client(warehouse).get("/books/lookup", params={"title": "the martain"})
    assert r.json()["title"] == "The Martian"


def test_query_validation(warehouse):
    assert client(warehouse).get("/search", params={"q": "x"}).status_code == 422
