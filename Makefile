.PHONY: install all test lint serve

install:
	pip install -e ".[embed,dev]"

all:
	bookscout all

test:
	OPENBLAS_NUM_THREADS=1 pytest -q

lint:
	ruff check src tests

serve:
	uvicorn bookscout.api:app --reload
