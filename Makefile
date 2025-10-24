.PHONY: format lint test type

format:
	python -m pip install black && black .

lint:
	flake8 src

type:
	mypy src

test:
	pytest -q
