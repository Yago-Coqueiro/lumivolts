"""Gera vm_kit.zip na raiz do repositório, para subir pelo upload do JupyterLab.

Uso: python3 scripts/vm/make_kit.py   (ou: make vm-kit)
Na VM: python3 -m zipfile -e vm_kit.zip .   e depois   bash scripts/vm/run_all.sh

Entra só o que está na lista de permitidos (scripts e docs do kit). Nunca entram
env.sh gerado, .env, caches, dados ou relatórios.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
VM = RAIZ / "scripts" / "vm"
SAIDA = RAIZ / "vm_kit.zip"
EXTENSOES = {".sh", ".py", ".md"}
NUNCA = {"env.sh", "make_kit.py"}
EXTRAS = [RAIZ / "docs" / "infra" / "vm.md"]


def arquivos_do_kit() -> list[Path]:
    kit = [p for p in sorted(VM.iterdir()) if p.is_file() and p.suffix in EXTENSOES and p.name not in NUNCA]
    return kit + [p for p in EXTRAS if p.is_file()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="lista o que entraria no zip, sem gravar")
    args = ap.parse_args(argv)
    arquivos = arquivos_do_kit()
    if args.dry_run:
        for caminho in arquivos:
            print(f"  {caminho.relative_to(RAIZ)}")
        print(f"[dry-run] gravaria {SAIDA.name} com {len(arquivos)} arquivos")
        return 0
    with zipfile.ZipFile(SAIDA, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for caminho in arquivos:
            zf.write(caminho, caminho.relative_to(RAIZ).as_posix())
    for caminho in arquivos:
        print(f"  {caminho.relative_to(RAIZ)}")
    print(f"{SAIDA.name}: {len(arquivos)} arquivos, {SAIDA.stat().st_size / 1024:.1f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
