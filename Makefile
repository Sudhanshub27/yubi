IMAGE ?= yubi-bond-engine

.PHONY: run build test bench local

run: build
	docker run --rm $(IMAGE)

build:
	docker build -t $(IMAGE) .

test: build
	docker run --rm $(IMAGE) pytest -q

bench: build
	docker run --rm $(IMAGE) python bench/bench.py

local:
	PYTHONPATH=src python -m bondengine --input data/sample/bonds.csv
