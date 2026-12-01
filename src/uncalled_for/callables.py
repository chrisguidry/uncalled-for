"""The function that runs when a callable object is called."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from functools import partial


def _called_function(function: Callable[..., object]) -> Callable[..., object]:
    """The function whose annotations and async-ness describe calling *function*.

    A ``functools.partial`` has no annotations of its own, so this follows it to
    the function it wraps.  An instance of a class whose ``__call__`` is a Python
    function has neither annotations nor a coroutine flag, so this returns its
    ``__call__``.  Anything else, such as a function, a method, a class, or a
    decorator's wrapper that copies the annotations it wraps, is returned as
    it is.
    """
    while isinstance(function, partial):
        function = function.func
    if not inspect.isclass(function) and inspect.isfunction(type(function).__call__):
        return function.__call__
    return function
