"""Decorated callables, and partials that bind a dependency's parameter."""

from __future__ import annotations

import asyncio
import functools
import inspect
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
from typing import Annotated, Any

import pytest

from uncalled_for import (
    Dependency,
    Depends,
    get_annotation_dependencies,
    get_dependency_parameters,
    get_signature,
    without_dependencies,
)


async def _ten() -> int:
    return 10


async def _async_n(n: Annotated[int, Depends(_ten)]) -> int:
    return n


def _sync_n(n: Annotated[int, Depends(_ten)]) -> int:
    return n


class _Decorator:
    """A class-based decorator that copies its function's metadata."""

    def __init__(self, function: Callable[..., Any]) -> None:
        functools.update_wrapper(self, function)
        self.function = function

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.function(*args, **kwargs)


def _function_decorator(function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return function(*args, **kwargs)

    return wrapper


def _async_function_decorator(function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        return await function(*args, **kwargs)

    return wrapper


def _runs_in_a_thread(function: Callable[..., Any]) -> Callable[..., Any]:
    """A sync wrapper that runs its async function's coroutine to completion."""

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, function(*args, **kwargs)).result()

    return wrapper


class _WrappedByClass:
    """An instance whose class names the function it forwards to."""

    __wrapped__ = staticmethod(_async_n)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return _async_n(*args, **kwargs)


class _Service:
    async def method(self, n: Annotated[int, Depends(_ten)]) -> int:
        return n


_WRAPPED: dict[str, Callable[..., Any]] = {
    "class decorator, async": _Decorator(_async_n),
    "class decorator, sync": _Decorator(_sync_n),
    "partial of a class decorator": functools.partial(_Decorator(_async_n)),
    "functools.wraps, sync": _function_decorator(_sync_n),
    "functools.wraps, async": _async_function_decorator(_async_n),
    "functools.wraps, sync, runs the coroutine": _runs_in_a_thread(_async_n),
    "class defines __wrapped__": _WrappedByClass(),
    "bound method": _Service().method,
}


@pytest.mark.parametrize("function", _WRAPPED.values(), ids=_WRAPPED.keys())
def test_the_dependencies_of_a_wrapped_callable(
    function: Callable[..., Any],
) -> None:
    assert list(get_signature(function).parameters) == ["n"]
    assert list(get_dependency_parameters(function)) == ["n"]


@pytest.mark.parametrize("function", _WRAPPED.values(), ids=_WRAPPED.keys())
async def test_without_dependencies_resolves_and_awaits_a_wrapped_callable(
    function: Callable[..., Any],
) -> None:
    wrapper = without_dependencies(function)

    assert list(inspect.signature(wrapper).parameters) == []
    assert await wrapper() == 10


class _Traced(Dependency[None]):
    """A dependency that wraps the call without supplying a value."""

    async def __aenter__(self) -> None: ...


async def _keyword(n: Annotated[int, Depends(_ten), _Traced()] = 0) -> int:
    return n


async def _positional(n: Annotated[int, Depends(_ten), _Traced()]) -> int:
    return n


async def _two(
    n: Annotated[int, Depends(_ten), _Traced()],
    m: Annotated[int, Depends(_ten), _Traced()],
) -> int:
    return n * 100 + m


_BOUND: dict[str, tuple[Callable[..., Any], list[str], int]] = {
    "by keyword": (functools.partial(_keyword, n=99), [], 99),
    "positionally": (functools.partial(_positional, 99), [], 99),
    "one of two": (functools.partial(_two, m=5), ["n"], 1005),
    "through a class decorator": (
        functools.partial(_Decorator(_keyword), n=99),
        [],
        99,
    ),
}


@pytest.mark.parametrize(
    ("function", "dependencies", "result"), _BOUND.values(), ids=_BOUND.keys()
)
def test_a_parameter_a_partial_binds_has_no_dependencies(
    function: Callable[..., Any], dependencies: list[str], result: int
) -> None:
    assert list(get_dependency_parameters(function)) == dependencies
    assert list(get_annotation_dependencies(function)) == dependencies


@pytest.mark.parametrize(
    ("function", "dependencies", "result"), _BOUND.values(), ids=_BOUND.keys()
)
async def test_without_dependencies_passes_the_value_a_partial_binds(
    function: Callable[..., Any], dependencies: list[str], result: int
) -> None:
    assert await without_dependencies(function)() == result


def _loops(n: Annotated[int, Depends(_ten)]) -> int:
    raise NotImplementedError


_loops.__wrapped__ = _loops  # ty: ignore[missing-attribute]


def test_a_wrapper_loop_has_no_annotation_dependencies() -> None:
    assert get_annotation_dependencies(_loops) == {}
