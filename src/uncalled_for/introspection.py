"""Signature and dependency parameter introspection."""

from __future__ import annotations

import inspect
from collections.abc import Callable

from .annotations import _metadata_dependencies
from .base import Dependency, Provided, Provider
from .caching import FunctionCache

_signature_cache: FunctionCache[inspect.Signature] = FunctionCache()


def get_signature(function: Callable[..., object]) -> inspect.Signature:
    """Get a cached signature for a function."""
    cached = _signature_cache.get(function)
    if cached is not None:
        return cached

    signature_attr = getattr(function, "__signature__", None)
    if isinstance(signature_attr, inspect.Signature):
        _signature_cache[function] = signature_attr
        return signature_attr

    signature = inspect.signature(function)
    _signature_cache[function] = signature
    return signature


def _callable_name(function: Callable[..., object]) -> str:
    """The name that an error message gives *function*.

    A callable object, such as a ``functools.partial`` or an instance of a
    class with ``__call__``, has no ``__qualname__``, so its repr names it.
    """
    return getattr(function, "__qualname__", None) or repr(function)


_parameter_cache: FunctionCache[dict[str, Dependency[object]]] = FunctionCache()


def get_dependency_parameters(
    function: Callable[..., object],
) -> dict[str, Dependency[object]]:
    """Find parameters whose values come from a dependency.

    A parameter qualifies when its default is a ``Dependency``, or when its
    ``Annotated`` metadata holds a ``Provider``, such as ``Depends(...)``. The two
    forms are equivalent, and a parameter may use only one of them.
    """
    cached = _parameter_cache.get(function)
    if cached is not None:
        return cached

    dependencies: dict[str, Dependency[object]] = {}
    signature = get_signature(function)
    metadata = _metadata_dependencies(function)

    for name, parameter in signature.parameters.items():
        providers: list[Dependency[object]] = [
            dependency
            for dependency in metadata.get(name, [])
            if isinstance(dependency, Provider)
        ]
        if parameter.default is Provided and not providers:
            raise TypeError(
                f"Parameter {name!r} of {_callable_name(function)} defaults to "
                "Provided, but its annotation has no Provider, such as "
                "Depends(...), to supply the value"
            )
        if isinstance(parameter.default, Dependency):
            providers.append(parameter.default)
        if len(providers) > 1:
            raise TypeError(
                f"Parameter {name!r} of {_callable_name(function)} declares more "
                "than one dependency for its value"
            )
        if providers:
            dependencies[name] = providers[0]

    _parameter_cache[function] = dependencies
    return dependencies
