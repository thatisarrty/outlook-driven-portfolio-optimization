.PHONY: run download test

run:
	python main.py

download:
	python main.py --download

test:
	python -m pytest
