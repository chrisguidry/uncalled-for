"""The functions that run when a callable object is called."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from functools import partial
from typing import cast


def _call_chain(function: Callable[..., object]) -> Iterator[Callable[..., object]]:
    """Yield *function* and each callable it forwards its call to, outermost first.

    The chain follows a ``functools.partial`` to its ``func`` and a wrapper to
    its ``__wrapped__``, stopping at an object with its own ``__signature__``
    the way ``inspect.signature`` does, so the last item is the function whose
    parameters ``inspect.signature`` reads.  When that item is an instance of a
    class whose ``__call__`` is a Python function, the chain ends with its
    ``__call__``, because the instance has neither annotations nor a coroutine
    flag of its own.  A chain that comes back to a callable it already
    yielded raises ``ValueError``, as ``inspect.unwrap`` does.
    """
    yield function
    seen = {id(function)}
    while True:
        if isinstance(function, partial):
            function = function.func
        elif hasattr(function, "__wrapped__") and not hasattr(
            function, "__signature__"
        ):
            function = cast(Callable[..., object], function.__wrapped__)
        else:
            break
        if id(function) in seen:
            raise ValueError(f"wrapper loop when unwrapping {function!r}")
        seen.add(id(function))
        yield function
    if not inspect.isclass(function) and inspect.isfunction(type(function).__call__):
        yield function.__call__


def _called_function(function: Callable[..., object]) -> Callable[..., object]:
    """The function whose annotations describe the parameters of *function*."""
    *_, called = _call_chain(function)
    return called


def _is_async(function: Callable[..., object]) -> bool:
    """Whether calling *function* may return a coroutine to await.

    A wrapper can be async around a sync function, and a sync wrapper, such as
    a class-based decorator's ``__call__``, can return the coroutine of the
    async function it wraps, so any async function along the chain counts.  A
    sync wrapper can also run that coroutine itself and return its value, so
    the caller awaits the result only when it is awaitable.
    """
    return any(inspect.iscoroutinefunction(f) for f in _call_chain(function))


def _is_generator_function(function: Callable[..., object]) -> bool:
    """Whether *function* is, or forwards its call to, a sync or async generator."""
    return any(
        inspect.isgeneratorfunction(f) or inspect.isasyncgenfunction(f)
        for f in _call_chain(function)
    )


def _bound_by_partials(function: Callable[..., object]) -> set[str]:
    """The names of the parameters that the partials along the chain bind.

    A parameter a partial binds positionally leaves the partial's signature.
    One it binds by keyword stays, with the bound value as its default, and a
    caller who omits it passes the bound value.  Either way, the partial
    supplies the value, so the parameter takes no dependency.
    """
    bound: set[str] = set()
    for f in _call_chain(function):
        if isinstance(f, partial):
            positional = [
                parameter.name
                for parameter in inspect.signature(f.func).parameters.values()
                if parameter.kind
                in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
            ]
            bound.update(positional[: len(f.args)])
            bound.update(f.keywords)
    return bound
