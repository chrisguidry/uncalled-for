"""Callable objects, such as a partial, in place of a function."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from functools import partial
from types import FunctionType
from typing import Annotated, Any

import pytest

from uncalled_for import (
    CallArgument,
    CycleError,
    Depends,
    Provided,
    frame_scope,
    get_call_argument_parameters,
    get_dependency_parameters,
    without_dependencies,
)


def _instance(function: Callable[..., Any]) -> Callable[..., Any]:
    """An instance of a class whose ``__call__`` is *function*.

    The class has no ``__qualname__`` that its instance can read, and its
    ``__call__`` carries *function*'s annotations and its async-ness.
    """
    return type("Forwarding", (), {"__call__": staticmethod(function)})()


def _callable_objects(function: Callable[..., Any]) -> list[Callable[..., Any]]:
    """The callable objects that take *function*'s parameters, in _IDS order."""
    return [partial(function), _instance(function)]


_IDS = ["partial", "instance"]


def _target(value: str) -> None: ...


@pytest.mark.parametrize("function", _callable_objects(_target), ids=_IDS)
@pytest.mark.parametrize(
    ("name", "provided_only", "message"),
    [
        ("missing", False, "has no parameter named 'missing'"),
        ("value", False, "received no value for parameter 'value'"),
        ("missing", True, "received no argument named 'missing'"),
    ],
)
async def test_resolve_names_a_callable_object(
    function: Callable[..., Any], name: str, provided_only: bool, message: str
) -> None:
    with frame_scope(function) as frame:
        with pytest.raises(LookupError, match=message) as caught:
            await frame.resolve(name, provided_only=provided_only)

    assert repr(function) in str(caught.value)


def _cyclic(x: str = CallArgument()) -> None: ...


@pytest.mark.parametrize("function", _callable_objects(_cyclic), ids=_IDS)
async def test_a_cycle_names_a_callable_object(function: Callable[..., Any]) -> None:
    with frame_scope(function) as frame:
        frame.resolving.append("x")
        with pytest.raises(CycleError, match="x -> x"):
            await frame.resolve("x")


def _provided(db: str = Provided) -> None: ...


@pytest.mark.parametrize("function", _callable_objects(_provided), ids=_IDS)
def test_provided_without_a_provider_names_a_callable_object(
    function: Callable[..., Any],
) -> None:
    with pytest.raises(TypeError, match="'db' .* defaults to Provided"):
        get_dependency_parameters(function)


def _text(workspace: str = CallArgument()) -> str:
    raise NotImplementedError


def _number(workspace: int = CallArgument()) -> int:
    raise NotImplementedError


def _annotations_conflict(a: str = Depends(_text), b: int = Depends(_number)) -> None:
    raise NotImplementedError


@pytest.mark.parametrize("function", _callable_objects(_annotations_conflict), ids=_IDS)
def test_conflicting_annotations_name_a_callable_object(
    function: Callable[..., Any],
) -> None:
    with pytest.raises(TypeError, match="different annotations"):
        get_call_argument_parameters(function)


def _defaulted_x(workspace: str = CallArgument(default="x")) -> str:
    raise NotImplementedError


def _defaulted_y(workspace: str = CallArgument(default="y")) -> str:
    raise NotImplementedError


def _defaults_conflict(
    a: str = Depends(_defaulted_x), b: str = Depends(_defaulted_y)
) -> None:
    raise NotImplementedError


@pytest.mark.parametrize("function", _callable_objects(_defaults_conflict), ids=_IDS)
def test_conflicting_defaults_name_a_callable_object(
    function: Callable[..., Any],
) -> None:
    with pytest.raises(TypeError, match="different defaults"):
        get_call_argument_parameters(function)


def _hello() -> str:
    return "Hello"


def _greet(name: str, greeting: str = Depends(_hello)) -> str:
    return f"{greeting}, {name}"


@pytest.mark.parametrize("function", _callable_objects(_greet), ids=_IDS)
async def test_without_dependencies_wraps_a_callable_object(
    function: Callable[..., Any],
) -> None:
    wrapper = without_dependencies(function)

    assert isinstance(wrapper, FunctionType)
    assert list(inspect.signature(wrapper).parameters) == ["name"]
    assert wrapper.__name__ == type(function).__name__
    assert await wrapper(name="World") == "Hello, World"


def _annotated_greet(name: str, greeting: Annotated[str, Depends(_hello)]) -> str:
    raise NotImplementedError


@pytest.mark.parametrize("function", _callable_objects(_annotated_greet), ids=_IDS)
def test_annotated_dependencies_of_a_callable_object(
    function: Callable[..., Any],
) -> None:
    assert list(get_dependency_parameters(function)) == ["greeting"]


async def _async_greet(name: str, greeting: str = Depends(_hello)) -> str:
    return f"{greeting}, {name}"


@pytest.mark.parametrize("function", _callable_objects(_async_greet), ids=_IDS)
async def test_without_dependencies_awaits_an_async_callable_object(
    function: Callable[..., Any],
) -> None:
    wrapper = without_dependencies(function)

    assert await wrapper(name="World") == "Hello, World"
