.PHONY: install test run offline
install:
	pip install -e ".[dev,real]"
test:
	pytest -q
run:
	prompt-optimization-bench --json results.json
offline:
	prompt-optimization-bench --offline
