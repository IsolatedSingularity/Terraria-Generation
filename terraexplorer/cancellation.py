"""Cooperative cancellation primitives shared across generation passes."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar


class GenerationCancelledError(RuntimeError):
    """Raised when a caller cancels a running pipeline."""


_ACTIVE_CANCEL_EVENT: ContextVar[threading.Event | None] = ContextVar(
    "terraexplorer_cancel_event",
    default=None,
)


def check_cancelled() -> None:
    """Abort the active pass promptly if its thread-local cancel event is set."""

    event = _ACTIVE_CANCEL_EVENT.get()
    if event is not None and event.is_set():
        raise GenerationCancelledError("World generation was cancelled")


@contextmanager
def cancellation_scope(cancel: threading.Event | None) -> Iterator[None]:
    """Bind a cancellation event for cooperative checks inside pass loops."""

    token = _ACTIVE_CANCEL_EVENT.set(cancel)
    try:
        yield
    finally:
        _ACTIVE_CANCEL_EVENT.reset(token)
