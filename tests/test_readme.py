"""The README's examples run as written."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from uncalled_for import without_dependencies

README = Path(__file__).parent.parent / "README.md"


class Connection:
    """A connection that records what the README's example does with it."""

    def __init__(self) -> None:
        self.events: list[str] = []

    async def execute(self, statement: str) -> None:
        self.events.append(statement)

    async def close(self) -> None:
        self.events.append("close")


async def test_the_first_example_injects_the_connection_and_closes_it() -> None:
    first_example = re.findall(r"```python\n(.*?)```", README.read_text(), re.S)[0]
    connection = Connection()

    async def connect() -> Connection:
        return connection

    namespace: dict[str, Any] = {"connect": connect, "Connection": Connection}
    exec(first_example, namespace)

    await without_dependencies(namespace["handle_request"])()

    assert connection.events == ["SELECT 1", "close"]
