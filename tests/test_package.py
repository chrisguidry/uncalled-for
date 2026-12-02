"""Tests for how uncalled-for installs."""

from importlib.metadata import requires


def test_installs_without_dependencies() -> None:
    assert requires("uncalled-for") is None
