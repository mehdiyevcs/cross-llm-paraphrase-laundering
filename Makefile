.PHONY: help install check-keys sources generate launder factuality analyze sheepdog clean
PY ?= python

help:
	@echo "Targets: install check-keys sources generate launder factuality analyze sheepdog clean"

install:
	$(PY) -m pip install -r requirements.txt

check-keys:
	$(PY) scripts/00_check_keys.py

sources:
	$(PY) scripts/11_fetch_welfake.py
	$(PY) scripts/12_fetch_gossipcop.py
	$(PY) scripts/13_fetch_ifnd.py

generate:
	$(PY) scripts/30_generate_v0.py
	$(PY) scripts/31_generate_ar.py

launder:
	$(PY) scripts/40_launder.py

factuality:
	$(PY) scripts/50_factuality_check.py
	$(PY) scripts/20_filter_preserved.py

analyze:
	$(PY) scripts/83_results_overview.py
	$(PY) scripts/85_phase_comparison.py
	$(PY) scripts/87_statistical_analysis.py

sheepdog:
	$(PY) scripts/90_sheepdog_attack.py
	$(PY) scripts/91_evaluate_sheepdog.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
