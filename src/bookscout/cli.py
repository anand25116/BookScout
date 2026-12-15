"""bookscout <command>

  ingest     download pinned sources into data/bronze (skips unchanged files)
  build      silver + gold tables in DuckDB, then the data checks
  embed      encode new or changed book texts, then the embedding checks
  evaluate   compare the recommenders on held-out ratings -> reports/results.json
  report     render reports/results.md from results.json
  demo       write reports/demo.json for the portfolio page
  search     plain-language search from the terminal
  all        ingest, build, embed, evaluate, report
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from . import checks, config


def main(argv=None) -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # implicit's ALS prefers its own threads
    p = argparse.ArgumentParser(prog="bookscout", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["ingest", "build", "embed", "evaluate", "report", "demo",
                                       "search", "all"])
    p.add_argument("query", nargs="?", help="text for `search`")
    p.add_argument("--from-dir", type=Path, help="ingest from local CSVs instead of downloading")
    p.add_argument("--quick", action="store_true", help="evaluate on fewer users (smoke test)")
    args = p.parse_args(argv)

    from .transform import connect

    cmd = args.command
    if cmd in ("ingest", "all"):
        from .ingest import ingest
        ingest(from_dir=args.from_dir)
    con = connect() if cmd != "search" else connect(read_only=True)
    if cmd in ("build", "all"):
        from .transform import transform
        transform(con)
        checks.run_checks(con)
    if cmd in ("embed", "all"):
        from .embed import embed_books, sentence_transformer_encoder
        embed_books(con, sentence_transformer_encoder())
        checks.run_checks(con, model=config.EMBED_MODEL)
    if cmd in ("evaluate", "all"):
        from .evaluate import run, run_ablations
        run(con, quick=args.quick)
        if not args.quick:
            run_ablations(con)
    if cmd in ("report", "all"):
        from .report import write_markdown
        write_markdown(con)
    if cmd == "demo":
        from .export_demo import export
        export(con, config.REPORTS_DIR / "demo.json")
    if cmd == "search":
        from . import embed, search
        enc = embed.sentence_transformer_encoder()
        for hit in search.search(con, enc([embed.QUERY_PREFIX + (args.query or "")])[0]):
            print(f"{hit['score']:.3f}  {hit['title']} — {hit['authors']}")


if __name__ == "__main__":
    main()
