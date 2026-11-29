"""A cache keyed by function that lets a dropped function be collected."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from types import FunctionType, MethodType
from typing import Any, Generic, TypeVar, cast

V = TypeVar("V")

_ATTRIBUTE = "__uncalled_for__"


class _Attached:
    """The values that every cache holds for one function, stored on it.

    ``functools.wraps`` copies a function's ``__dict__`` to its wrapper, so the
    wrapper would read the wrapped function's values. Each ``_Attached`` refers
    weakly to the function it was made for, and a function that finds another
    function's ``_Attached`` treats it as empty. A strong reference here would
    make every function a reference cycle, freed only by the garbage collector
    instead of when its last reference goes.

    ``cloudpickle`` pickles a dynamic function's ``__dict__``, and a weak
    reference cannot be pickled, so an ``_Attached`` pickles as an empty one.
    """

    __slots__ = ("owner", "values")

    def __init__(self, owner: FunctionType | None = None) -> None:
        self.owner = None if owner is None else weakref.ref(owner)
        self.values: dict[_AttachedValues[Any], Any] = {}

    def __reduce__(self) -> tuple[type[_Attached], tuple[()]]:
        return (_Attached, ())


def _attached(function: FunctionType) -> _Attached | None:
    attached = function.__dict__.get(_ATTRIBUTE)
    if not isinstance(attached, _Attached) or attached.owner is None:
        return None
    if attached.owner() is not function:
        return None
    return attached


class _AttachedValues(Generic[V]):
    """One cache's values for plain functions, stored on the functions.

    A ``WeakKeyDictionary`` holds its values strongly, so a value that leads
    back to its function, such as a signature whose dependency's
    ``__globals__`` holds the function, keeps the function alive for as long
    as the cache. A value stored on its function is part of the function's
    own garbage, and the garbage collector frees the two together.
    """

    def __init__(self) -> None:
        # Only for ``len``: the functions that hold a value from this cache.
        self._functions: weakref.WeakSet[FunctionType] = weakref.WeakSet()

    def get(self, function: FunctionType) -> V | None:
        attached = _attached(function)
        if attached is None:
            return None
        return cast("V | None", attached.values.get(self))

    def __setitem__(self, function: FunctionType, value: V) -> None:
        attached = _attached(function)
        if attached is None:
            attached = _Attached(function)
            setattr(function, _ATTRIBUTE, attached)
        attached.values[self] = value
        self._functions.add(function)

    def pop(self, function: FunctionType, default: V | None) -> V | None:
        self._functions.discard(function)
        attached = _attached(function)
        if attached is None:
            return default
        return cast("V | None", attached.values.pop(self, default))

    def __len__(self) -> int:
        return len(self._functions)


class FunctionCache(Generic[V]):
    """Map a callable to a value computed from it, without keeping it alive.

    A server that builds its tools as closures per request, or a program that
    unloads and reloads plugin modules, would otherwise keep every function
    alive, with everything it holds.

    A plain function holds its values itself, in an attribute named
    ``__uncalled_for__``. Any other callable, such as a callable instance or a
    ``functools.partial``, is held weakly, and stays alive while its value
    refers back to it.

    A bound method is a new object on each attribute access, so a bound method
    is keyed by its ``__func__``, apart from the function itself. What is
    computed from a bound method depends only on its function, not on the
    instance it is bound to.

    A callable that cannot be weakly referenced, such as an instance of a class
    with ``__slots__`` and no ``__weakref__``, is held strongly.

    Values are never ``None``, so ``get`` returns ``None`` for a miss. FastMCP
    pops functions from ``introspection._signature_cache`` and
    ``introspection._parameter_cache`` after rewriting their ``__signature__``,
    and docket reports their sizes with ``len()``, so ``pop`` and ``len`` keep
    the behavior of a ``dict``.
    """

    def __init__(self) -> None:
        self._functions: _AttachedValues[V] = _AttachedValues()
        self._methods: _AttachedValues[V] = _AttachedValues()
        self._others: weakref.WeakKeyDictionary[Callable[..., object], V] = (
            weakref.WeakKeyDictionary()
        )
        self._other_methods: weakref.WeakKeyDictionary[Callable[..., object], V] = (
            weakref.WeakKeyDictionary()
        )
        self._unreferenceable: dict[Callable[..., object], V] = {}

    def _store(
        self, function: Callable[..., object]
    ) -> tuple[
        _AttachedValues[V] | weakref.WeakKeyDictionary[Callable[..., object], V],
        Callable[..., object],
    ]:
        if isinstance(function, MethodType):
            method = function.__func__
            if isinstance(method, FunctionType):
                return self._methods, method
            return self._other_methods, method
        if isinstance(function, FunctionType):
            return self._functions, function
        return self._others, function

    def get(self, function: Callable[..., object]) -> V | None:
        store, key = self._store(function)
        try:
            return store.get(key)  # pyright: ignore[reportArgumentType]
        except TypeError:
            return self._unreferenceable.get(function)

    def __setitem__(self, function: Callable[..., object], value: V) -> None:
        store, key = self._store(function)
        try:
            store[key] = value  # pyright: ignore[reportArgumentType]
        except TypeError:
            self._unreferenceable[function] = value

    def pop(
        self, function: Callable[..., object], default: V | None = None
    ) -> V | None:
        store, key = self._store(function)
        try:
            return store.pop(key, default)  # pyright: ignore[reportArgumentType]
        except TypeError:
            return self._unreferenceable.pop(function, default)

    def __len__(self) -> int:
        return (
            len(self._functions)
            + len(self._methods)
            + len(self._others)
            + len(self._other_methods)
            + len(self._unreferenceable)
        )
