"""What a SharedContext reuses when the caller configures a factory."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import pytest

from uncalled_for import (
    CallArgument,
    Depends,
    Shared,
    SharedContext,
    without_dependencies,
)


async def test_each_configuration_lives_until_the_shared_context_closes() -> None:
    events: list[str] = []

    @asynccontextmanager
    async def connect(host: str, port: int) -> AsyncGenerator[object]:
        events.append(f"open {host}:{port}")
        yield object()
        events.append(f"close {host}:{port}")

    async def first(client: object = Shared(connect, host="a", port=80)) -> object:
        return client

    async def second(client: object = Shared(connect, port=80, host="a")) -> object:
        return client

    async def third(client: object = Shared(connect, host="b", port=80)) -> object:
        return client

    async with SharedContext():
        a = await without_dependencies(first)()
        assert await without_dependencies(second)() is a
        assert await without_dependencies(third)() is not a
        assert events == ["open a:80", "open b:80"]

    assert events == ["open a:80", "open b:80", "close b:80", "close a:80"]
    async with SharedContext():
        assert await without_dependencies(first)() is not a


async def test_a_binding_skips_only_the_default_it_replaces() -> None:
    calls: list[str] = []

    def default_host() -> str:
        calls.append("default")
        return "remote"

    def port() -> int:
        return 80

    def address(host: str = Depends(default_host), number: int = Shared(port)) -> str:
        return f"{host}:{number}"

    async def read(url: str = Shared(factory=address, host="local")) -> str:
        return url

    async def unbound(url: str = Shared(address)) -> str:
        return url

    async with SharedContext():
        assert await without_dependencies(read)() == "local:80"
        assert calls == []
        assert await without_dependencies(unbound)() == "remote:80"
        assert calls == ["default"]


async def test_equal_values_of_distinct_types_get_their_own_clients() -> None:
    def describe(value: object) -> str:
        return type(value).__name__

    async def read(
        number: str = Shared(describe, value=1),
        flag: str = Shared(describe, value=True),
    ) -> tuple[str, str]:
        return number, flag

    async with SharedContext():
        assert await without_dependencies(read)() == ("int", "bool")


async def test_a_factory_without_bindings_keeps_its_original_key() -> None:
    def create() -> object:
        return object()

    async def read(client: object = Shared(factory=create)) -> object:
        return client

    async with SharedContext():
        assert (
            await without_dependencies(read)() is SharedContext.resolved.get()[create]
        )


@pytest.mark.parametrize(
    "value",
    [[], ([],), CallArgument("request"), Depends(str)],
    ids=["list", "nested-list", "argument", "depends"],
)
def test_unsafe_bindings_are_rejected_at_declaration(value: object) -> None:
    with pytest.raises(TypeError, match="Shared binding 'config'"):
        Shared(dict, config=value)
