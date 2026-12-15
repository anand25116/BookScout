import hashlib
from pathlib import Path

import numpy as np
import pytest

from bookscout import config
from bookscout.embed import embed_books
from bookscout.ingest import ingest
from bookscout.transform import connect, transform

FIXTURES = Path(__file__).parent / "fixtures"
DIM = config.EMBED_DIM


def fake_encoder(texts):
    """Deterministic unit vectors: bag of hashed words, so shared words mean similar vectors."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in text.lower().split():
            out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
    return out


@pytest.fixture
def warehouse(tmp_path):
    bronze = tmp_path / "bronze"
    ingest(from_dir=FIXTURES, bronze_dir=bronze, verify=False)
    db = tmp_path / "warehouse.duckdb"
    con = connect(db)
    transform(con, bronze_dir=bronze)
    embed_books(con, fake_encoder)
    yield con, db
    con.close()
