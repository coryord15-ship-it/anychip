"""Safety gates enforced in code.

Dry-run is the default. Live execution needs an explicit flag.
Destructive / hang tests need a human-confirmation token.
"""
from __future__ import annotations

from driver.confirm import require_token


class SafetyError(PermissionError):
    """A safety gate refused the requested action."""


def resolve_dry_run(*, live=False, dry_run=None):
    """Return True when the call must stay in dry-run.

    ``live=True`` is the explicit opt-in. ``dry_run=False`` alone is
    not enough; live still requires ``live=True``.
    """
    if live and dry_run is True:
        raise SafetyError("cannot combine live=true with dry_run=true")
    if live:
        return False
    return True


def gate_live(*, live=False, dry_run=None):
    dry = resolve_dry_run(live=live, dry_run=dry_run)
    if not dry and not live:
        raise SafetyError("live execution needs an explicit live flag")
    return dry


def gate_destructive(*, allow_destructive=False, confirmation_token=None,
                     action="destructive"):
    if not allow_destructive:
        return False
    try:
        require_token(confirmation_token, action=action)
    except PermissionError as exc:
        raise SafetyError(str(exc)) from exc
    return True


def refuse_network_post(action="post"):
    raise SafetyError(
        f"AnyChip driver tools never {action} to GitHub or upstream")
