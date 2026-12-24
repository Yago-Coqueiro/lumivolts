"""Fixtures compartilhadas. O modelo mini só é criado se torch e transformers estiverem instalados."""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def modelo_mini(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from src.model.mini import criar

    return criar(tmp_path_factory.mktemp("mini"))


@pytest.fixture(scope="session")
def nemotron_mini(tmp_path_factory):
    """NemotronH minúsculo (padrão M-M*-M-: MLP nos blocos 1, 4 e 6) com o tokenizer do mini."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from src.model.mini import criar_nemotron

    return criar_nemotron(tmp_path_factory.mktemp("nemotron"))
