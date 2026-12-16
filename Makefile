# Alvos do projeto. Kit da VM: scripts/vm/README.md
PY ?= .venv/bin/python

.PHONY: vm-kit vm-check vm-test

vm-kit:            ## gera vm_kit.zip para subir na VM pelo JupyterLab
	python3 scripts/vm/make_kit.py

vm-check:          ## sintaxe e dry-run de todo o kit (sem GPU, sem rede); falha se o dry-run gravar algo
	@set -e; T=$$(mktemp -d); \
	for f in scripts/vm/*.sh; do bash -n "$$f"; done; \
	PYTHONPYCACHEPREFIX="$$T/pycache" python3 -m py_compile scripts/vm/*.py; \
	export PYTHONDONTWRITEBYTECODE=1 VM_REPORTS_DIR="$$T/reports"; \
	bash scripts/vm/run_all.sh --dry-run; \
	python3 scripts/vm/make_report.py --dry-run --entrada "$$T/reports"; \
	python3 scripts/vm/03_lumi_smoke.py --bench --dry-run --precision bf16 --out "$$T/reports/bench.json"; \
	python3 scripts/vm/make_kit.py --dry-run > /dev/null; \
	python3 scripts/vm/vmlib.py --dry-run > /dev/null; \
	if [ -n "$$(ls -A "$$T/reports" 2>/dev/null)" ]; then echo "ERRO: o dry-run gravou: $$(ls -A "$$T/reports")"; exit 1; fi; \
	echo "vm-check: bash -n, py_compile e dry-runs ok, nada gravado (temporários em $$T)"

vm-test:           ## make_report.py com as fixtures (precisa de matplotlib e pytest no $(PY))
	PYTHONDONTWRITEBYTECODE=1 $(PY) -m pytest -q -p no:cacheprovider tests/test_make_report.py
