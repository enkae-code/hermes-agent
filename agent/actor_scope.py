"""Whether the running turn acts for another bot (``SessionSource.is_bot``).

A ContextVar, so every thread the turn copies its context into (the agent worker via ``copy_context()``, title and
review threads via ``spawn_context_thread``, auxiliary calls) sees it. Process-spawning runtimes check it where they
spawn, so no route (primary, fallback, auxiliary, MoA, vision) can start one for a bot turn.
"""

from contextlib import contextmanager
from contextvars import ContextVar

bot_actor: ContextVar[bool] = ContextVar("hermes_bot_actor", default=False)


@contextmanager
def bot_turn_scope(agent):
    """Bind ``bot_actor`` for one public turn and restore it on every exit, so a later human turn or provider
    init in the same context never inherits a finished bot turn's scope."""
    token = bot_actor.set(getattr(agent, "bot_turn", False) is True)
    try:
        yield
    finally:
        bot_actor.reset(token)
