from __future__ import annotations

import pytest

from survive_somehow import GameEngine, load_scenario


@pytest.fixture()
def scenario():
    return load_scenario()


@pytest.fixture()
def engine(scenario):
    return GameEngine(scenario)


@pytest.fixture()
def game(engine):
    return engine.new_game(seed=42, session_id="test-session")
