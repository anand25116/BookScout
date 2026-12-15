"""Bronze layer: download the pinned source files, verify checksums, land them as parquet.

Re-running is a no-op when a file's checksum already matches the manifest.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from . import config


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(src: config.Source, dest: Path, from_dir: Path | None) -> None:
    if from_dir is not None:
        shutil.copyfile(from_dir / f"{src.name}.csv", dest)
        return
    req = urllib.request.Request(src.url, headers={"User-Agent": "bookscout-pipeline"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)


def _to_parquet(csv_path: Path, parquet_path: Path, all_varchar: bool) -> int:
    con = duckdb.connect()
    opts = "header=true, all_varchar=true" if all_varchar else "header=true"
    con.execute(
        f"copy (select * from read_csv('{csv_path}', {opts})) "
        f"to '{parquet_path}' (format parquet)"
    )
    return con.execute(f"select count(*) from '{parquet_path}'").fetchall()[0][0]


def ingest(sources=None, bronze_dir: Path | None = None, from_dir: Path | None = None,
           verify: bool = True) -> dict:
    sources = sources or config.SOURCES
    bronze_dir = bronze_dir or config.BRONZE_DIR
    raw_dir = bronze_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = bronze_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for src in sources:
        parquet = bronze_dir / f"{src.name}.parquet"
        prev = manifest.get(src.name)
        if prev and parquet.exists() and (not verify or prev["sha256"] == src.sha256):
            print(f"  {src.name}: unchanged, skipped")
            continue
        csv_path = raw_dir / f"{src.name}.csv"
        _fetch(src, csv_path, from_dir)
        digest = sha256_of(csv_path)
        if verify and digest != src.sha256:
            raise ValueError(f"{src.name}: checksum {digest} does not match pinned {src.sha256}")
        # the extended file has free text with stray quotes; keep it as text and type it in silver
        rows = _to_parquet(csv_path, parquet, all_varchar=src.name == "books_enriched")
        manifest[src.name] = {
            "url": src.url,
            "sha256": digest,
            "rows": rows,
            "ingested_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        print(f"  {src.name}: {rows:,} rows landed")

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
