"""App-scoped shared dependencies: Shared and SharedContext."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    AsyncExitStack,
)
from contextvars import ContextVar
from types import TracebackType
from typing import Any, ClassVar, TypeVar, cast, overload

from .base import Dependency
from .functional import (
    CacheKey,
    DependencyFactory,
    _FunctionalDependency,
)

R = TypeVar("R")


class _Shared(_FunctionalDependency[R]):
    """App-scoped dependency resolved once and reused across all calls.

    Unlike _Depends (which resolves per-call), _Shared dependencies initialize
    once within a SharedContext and the same instance is provided to all
    subsequent resolutions.
    """

    def __init__(self, factory: DependencyFactory[R], **bindings: Any) -> None:
        for name, value in bindings.items():
            # A call-scoped dependency would make the first call choose the
            # configuration for the entire SharedContext.
            if isinstance(value, Dependency):
                raise TypeError(f"Shared binding {name!r} cannot be a dependency")
            try:
                hash(value)
            except TypeError:
                raise TypeError(f"Shared binding {name!r} must be hashable") from None
        super().__init__(factory, **bindings)

    async def __aenter__(self) -> R:
        key = self._cache_key()
        resolved = SharedContext.resolved.get()

        if key in resolved:
            return resolved[key]

        stack = SharedContext.stack.get()
        arguments = await self._resolve_parameters(stack)

        async with SharedContext.lock.get():
            if key in resolved:  # pragma: no cover
                return resolved[key]

            raw_value = self.factory(**arguments)
            resolved_value = await self._resolve_factory_value(stack, raw_value)

            resolved[key] = resolved_value
            return resolved_value


class SharedContext:
    """Manages app-scoped Shared dependency lifecycle.

    Use as an async context manager to establish a scope for Shared
    dependencies. All Shared factories resolved within this scope will
    be cached and reused. Context managers are cleaned up when the
    SharedContext exits.

    Example::

        async with SharedContext():
            async with resolved_dependencies(my_func) as dependencies:
                # Shared dependencies are resolved once and cached here
                ...
            async with resolved_dependencies(my_func) as dependencies:
                # Same Shared instances reused
                ...
        # Shared context managers are cleaned up here
    """

    resolved: ClassVar[ContextVar[dict[CacheKey, Any]]] = ContextVar("shared_resolved")
    lock: ClassVar[ContextVar[asyncio.Lock]] = ContextVar("shared_lock")
    stack: ClassVar[ContextVar[AsyncExitStack]] = ContextVar("shared_stack")

    async def __aenter__(self) -> SharedContext:
        self._stack = AsyncExitStack()
        await self._stack.__aenter__()

        self._resolved_token = SharedContext.resolved.set({})
        self._lock_token = SharedContext.lock.set(asyncio.Lock())
        self._stack_token = SharedContext.stack.set(self._stack)

        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            await self._stack.__aexit__(exc_type, exc_value, traceback)
        finally:
            SharedContext.stack.reset(self._stack_token)
            SharedContext.lock.reset(self._lock_token)
            SharedContext.resolved.reset(self._resolved_token)


@overload
def Shared(
    factory: Callable[..., AbstractAsyncContextManager[R]], **bindings: Any
) -> R: ...
@overload
def Shared(factory: Callable[..., AbstractContextManager[R]], **bindings: Any) -> R: ...
@overload
def Shared(factory: Callable[..., AsyncGenerator[R, Any]], **bindings: Any) -> R: ...
@overload
def Shared(factory: Callable[..., Generator[R, Any, Any]], **bindings: Any) -> R: ...
@overload
def Shared(factory: Callable[..., Awaitable[R]], **bindings: Any) -> R: ...
@overload
def Shared(factory: Callable[..., R], **bindings: Any) -> R: ...
def Shared(factory: DependencyFactory[R], **bindings: Any) -> R:
    """Declare an app-scoped dependency shared across all calls.

    The factory initializes once within a ``SharedContext`` and the value is
    reused for all subsequent resolutions. Factories may be:

    - A sync function returning a value
    - An async function returning a value
    - A function returning a sync or async context manager
    - A sync or async generator function that yields a value once

    Context managers and generators are cleaned up when the SharedContext exits.
    With no bindings, all declarations for the same factory share a value.
    Keyword bindings override the factory's defaults. Two declarations share
    a value when their factory and bindings match, including the types of
    the bound values. Pass hashable configuration values. Dependency objects
    and unhashable values raise TypeError when you declare the dependency.
    """
    return cast(R, _Shared(factory, **bindings))
