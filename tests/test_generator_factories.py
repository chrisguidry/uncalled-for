"""Generator functions work as factories without a context manager decorator."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable, Generator, Iterator
from functools import partial, wraps
from typing import Any

import pytest

from uncalled_for import (
    Depends,
    Shared,
    SharedContext,
    resolved_dependencies,
    without_dependencies,
)

events: list[str] = []


@pytest.fixture(autouse=True)
def clear_events() -> None:
    events.clear()


def sync_resource() -> Generator[str]:
    events.append("open")
    try:
        yield "resource"
    finally:
        events.append("close")


async def async_resource() -> AsyncGenerator[str]:
    events.append("open")
    try:
        yield "resource"
    finally:
        events.append("close")


def _wrapped(function: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return function(*args, **kwargs)

    return wrapper


def _instance(function: Callable[..., Any]) -> Callable[..., Any]:
    return type("Forwarding", (), {"__call__": staticmethod(function)})()


generators = pytest.mark.parametrize("factory", [sync_resource, async_resource])


@generators
@pytest.mark.parametrize("adapt", [lambda f: f, partial, _wrapped, _instance])
async def test_generator_is_open_for_the_call(
    factory: Callable[..., Any], adapt: Callable[..., Any]
) -> None:
    @without_dependencies
    async def handler(value: str = Depends(adapt(factory))) -> str:
        events.append("call")
        return value

    assert await handler() == "resource"
    assert events == ["open", "call", "close"]


@generators
async def test_generator_runs_once_per_call(factory: Callable[..., Any]) -> None:
    def derived(value: str = Depends(factory)) -> str:
        return f"derived {value}"

    @without_dependencies
    async def handler(
        value: str = Depends(factory), other: str = Depends(derived)
    ) -> tuple[str, str]:
        return value, other

    assert await handler() == ("resource", "derived resource")
    assert events == ["open", "close"]


@generators
async def test_generator_closes_when_the_call_fails(
    factory: Callable[..., Any],
) -> None:
    @without_dependencies
    async def handler(value: str = Depends(factory)) -> None:
        raise ValueError(value)

    with pytest.raises(ValueError, match="resource"):
        await handler()

    assert events == ["open", "close"]


@generators
async def test_shared_generator_stays_open_between_calls(
    factory: Callable[..., Any],
) -> None:
    async def handler(value: str = Shared(factory)) -> None: ...

    async with SharedContext():
        for _ in range(2):
            async with resolved_dependencies(handler) as dependencies:
                assert dependencies == {"value": "resource"}
        assert events == ["open"]

    assert events == ["open", "close"]


async def test_generator_returned_by_a_function_is_the_value() -> None:
    def numbers() -> Iterator[int]:
        return (number for number in range(3))

    async def letters() -> AsyncGenerator[str]:
        yield "a"
        yield "b"

    def stream() -> object:
        return letters()

    async def handler(
        numbers: Iterator[int] = Depends(numbers),
        stream: Any = Depends(stream),
    ) -> tuple[list[int], list[str]]:
        return list(numbers), [letter async for letter in stream]

    assert await without_dependencies(handler)() == ([0, 1, 2], ["a", "b"])


async def test_factory_types() -> None:
    """The declared type of the parameter is what the generator yields."""

    async def handler(
        first: str = Depends(sync_resource), second: str = Depends(async_resource)
    ) -> None: ...

    async with resolved_dependencies(handler) as dependencies:
        assert dependencies == {"first": "resource", "second": "resource"}
