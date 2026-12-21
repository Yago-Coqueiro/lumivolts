# Alvos do projeto. Kit da VM: scripts/vm/README.md
PY ?= .venv/bin/python

.PHONY: vm-kit vm-check vm-test infer-kit qa-kit escala-kit eval-kit train-kit test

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
	python3 scripts/vm/05_carga.py --dry-run; \
	python3 scripts/vm/06_copia.py --dry-run; \
	python3 scripts/vm/make_kit.py --dry-run > /dev/null; \
	python3 scripts/vm/vmlib.py --dry-run > /dev/null; \
	if [ -n "$$(ls -A "$$T/reports" 2>/dev/null)" ]; then echo "ERRO: o dry-run gravou: $$(ls -A "$$T/reports")"; exit 1; fi; \
	echo "vm-check: bash -n, py_compile e dry-runs ok, nada gravado (temporários em $$T)"

vm-test:           ## make_report.py com as fixtures (precisa de matplotlib e pytest no $(PY))
	PYTHONDONTWRITEBYTECODE=1 $(PY) -m pytest -q -p no:cacheprovider tests/test_make_report.py tests/test_carga.py tests/test_copia.py

infer-kit:         ## infer_kit.zip para a VM: src/, configs/infer.yaml e data/raw/test.csv (fora do git)
	@test -f data/raw/test.csv || { echo "falta data/raw/test.csv (baixe do Kaggle)"; exit 1; }
	@python3 -c "import zipfile, pathlib as P; fs = sorted(p for p in P.Path('src').rglob('*.py') if '__pycache__' not in p.parts) + [P.Path('configs/infer.yaml'), P.Path('data/raw/test.csv')]; z = zipfile.ZipFile('infer_kit.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(f) for f in fs]; z.close(); print(f'infer_kit.zip: {len(fs)} arquivos')"

qa-kit:            ## qa_kit.zip para a VM: src/, configs/qa.yaml, chunks do piloto (fora do git) e scripts do piloto
	@test -f data/interim/qa_piloto_chunks.jsonl || { echo "falta data/interim/qa_piloto_chunks.jsonl (make_qa piloto)"; exit 1; }
	@python3 -c "import zipfile, pathlib as P; fs = sorted(p for p in P.Path('src').rglob('*.py') if '__pycache__' not in p.parts) + [P.Path(x) for x in ('configs/qa.yaml', 'data/interim/qa_piloto_chunks.jsonl', 'scripts/qa/piloto_vm.sh', 'scripts/vm/vmlib.py')]; z = zipfile.ZipFile('qa_kit.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(f) for f in fs]; z.close(); print(f'qa_kit.zip: {len(fs)} arquivos')"

escala-kit:        ## escala_kit.zip para a VM (Etapa D): src/, configs/qa.yaml, chunks da escala (fora do git) e o script
	@test -f data/interim/qa_escala_chunks.jsonl || { echo "falta data/interim/qa_escala_chunks.jsonl (make_qa escala)"; exit 1; }
	@python3 -c "import zipfile, pathlib as P; fs = sorted(p for p in P.Path('src').rglob('*.py') if '__pycache__' not in p.parts) + [P.Path(x) for x in ('configs/qa.yaml', 'data/interim/qa_escala_chunks.jsonl', 'scripts/qa/escala_vm.sh', 'scripts/vm/vmlib.py')]; z = zipfile.ZipFile('escala_kit.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(f) for f in fs]; z.close(); print(f'escala_kit.zip: {len(fs)} arquivos')"

eval-kit:          ## eval_kit.zip para a VM (validação local): src/, configs de eval e inferência, qa_val (fora do git) e o script
	@test -f data/processed/qa_val.jsonl || { echo "falta data/processed/qa_val.jsonl (make_qa split)"; exit 1; }
	@python3 -c "import zipfile, pathlib as P; fs = sorted(p for p in P.Path('src').rglob('*.py') if '__pycache__' not in p.parts) + [P.Path(x) for x in ('configs/eval.yaml', 'configs/infer.yaml', 'data/processed/qa_val.jsonl', 'scripts/eval/val_vm.sh', 'scripts/vm/vmlib.py', 'scripts/vm/escolher_python.sh')]; z = zipfile.ZipFile('eval_kit.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(f) for f in fs]; z.close(); print(f'eval_kit.zip: {len(fs)} arquivos')"

train-kit:         ## train_kit.zip para a VM (MVP 5): src/, configs de treino, eval e inferência, qa_train, qa_val e os vistos (fora do git) e os scripts
	@test -f data/processed/qa_val_vistos.jsonl || { echo "falta data/processed/qa_val_vistos.jsonl (make_qa split)"; exit 1; }
	@python3 -c "import zipfile, pathlib as P; fs = sorted(p for p in P.Path('src').rglob('*.py') if '__pycache__' not in p.parts) + sorted(P.Path('configs/train').glob('*.yaml')) + [P.Path(x) for x in ('configs/eval.yaml', 'configs/infer.yaml', 'data/processed/qa_train.jsonl', 'data/processed/qa_val.jsonl', 'data/processed/qa_train_menos_vistos.jsonl', 'data/processed/qa_val_vistos.jsonl', 'data/processed/qa_tudo.jsonl', 'scripts/train/sft_vm.sh', 'scripts/eval/val_vm.sh', 'scripts/vm/vmlib.py', 'scripts/vm/escolher_python.sh')]; z = zipfile.ZipFile('train_kit.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(f) for f in fs]; z.close(); print(f'train_kit.zip: {len(fs)} arquivos')"

test:              ## testes sem GPU (métrica, inferência e kit da VM)
	PYTHONDONTWRITEBYTECODE=1 $(PY) -m pytest -q -p no:cacheprovider tests/
