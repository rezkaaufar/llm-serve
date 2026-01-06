PY_SRC=app scripts

.PHONY: install-dev format lint typecheck precommit

install-dev:
	pip install -r requirements.txt -r requirements-dev.txt

format:
	black $(PY_SRC)

lint:
	ruff check $(PY_SRC)

typecheck:
	mypy $(PY_SRC)

precommit: format lint typecheck
