"""Fixtures compartilhadas. O modelo mini só é criado se torch e transformers estiverem instalados."""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def modelo_mini(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from src.model.mini import criar

    return criar(tmp_path_factory.mktemp("mini"))
