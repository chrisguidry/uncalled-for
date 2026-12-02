"""Tests for the Dependency base class."""

from __future__ import annotations

from types import TracebackType

import pytest

from uncalled_for import Dependency, resolved_dependencies


class Greeter(Dependency[str]):
    async def __aenter__(self) -> str:
        return "hello"


class Farewell(Dependency[str]):
    async def __aenter__(self) -> str:
        return "goodbye"

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        pass


def test_dependency_is_abstract() -> None:
    with pytest.raises(TypeError):
        Dependency()  # ty: ignore[abstract-class-instantiation]


def test_single_defaults_to_false() -> None:
    assert Greeter.single is False


async def test_aenter_produces_value() -> None:
    async with Greeter() as value:
        assert value == "hello"


async def test_aexit_runs_without_error() -> None:
    async with Farewell() as value:
        assert value == "goodbye"


def test_for_parameter_returns_self() -> None:
    greeter = Greeter()
    assert greeter.for_parameter("name") is greeter


def test_single_flag() -> None:
    class SingletonDep(Dependency[str]):
        single = True

        async def __aenter__(self) -> str:
            raise NotImplementedError

    assert SingletonDep.single is True


class Recorded(Dependency[str]):
    """Records when it is entered and exited, under its name."""

    def __init__(self, name: str, events: list[str]) -> None:
        self.name = name
        self.events = events

    async def __aenter__(self) -> str:
        self.events.append(f"enter {self.name}")
        return self.name

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.events.append(f"exit {self.name}")


async def test_dependencies_exit_in_reverse_order_when_the_call_completes() -> None:
    events: list[str] = []

    async def handler(
        first: str = Recorded("first", events),  # ty: ignore[invalid-parameter-default]
        second: str = Recorded("second", events),  # ty: ignore[invalid-parameter-default]
    ) -> None: ...

    async with resolved_dependencies(handler):
        assert events == ["enter first", "enter second"]

    assert events == ["enter first", "enter second", "exit second", "exit first"]
