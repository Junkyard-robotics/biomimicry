"""Shared fixtures: one synthetic project per capture set, built once per test session."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests_support import build


@pytest.fixture(scope="session")
def project_a(tmp_path_factory) -> Path:
    """Single side view of the synthetic quadruped with template proportions."""
    return build(tmp_path_factory.mktemp("a"), "synth_dog", "a")


@pytest.fixture(scope="session")
def project_c(tmp_path_factory) -> Path:
    """Four unsynchronised views of the same subject."""
    return build(tmp_path_factory.mktemp("c"), "synth_dog", "c")
