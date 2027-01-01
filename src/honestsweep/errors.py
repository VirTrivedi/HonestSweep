"""One error tree for every failure honestsweep itself raises.

Catch ``HonestSweepError`` to handle any of them. For one release each subclass that replaces a
builtin raise also inherits that builtin (``ValueError``, ``KeyError``, ``RuntimeError``,
``FileNotFoundError`` ...), so existing ``except ValueError`` clauses keep working; catch the
honestsweep class instead, the builtin base will go away.

Exceptions raised by *your* strategy are not wrapped: they are recorded as text on the failed
trial. Each class carries ``exit_code``, the status ``honestsweep`` (the CLI) exits with.
"""
from __future__ import annotations

__all__ = [
    "AnalysisError", "BackendUnavailableError", "ExecutionError", "HonestSweepError",
    "IdentityError", "LedgerBusyError", "LedgerCorruptError", "LedgerError", "LedgerLostHistoryError",
    "LedgerReadOnlyError", "LedgerVersionError", "MissingDataError", "NoSuccessfulTrialsError", "StrategyNotRegisteredError",
    "StrategySourceError", "StudyNotFoundError", "UnknownTrialError", "UnstableCaptureError",
    "UnstableParamError",
    "UsageError", "UsageTypeError", "WorkerPoolError", "exit_code_for",
]


class HonestSweepError(Exception):
    """Base of every error honestsweep raises on purpose."""

    exit_code = 1  # the CLI exit status for this error


class UsageError(HonestSweepError, ValueError):
    """A bad argument or call order the caller can fix (invalid name, ppy, timeout, n_jobs ...)."""

    exit_code = 2


class UsageTypeError(UsageError, TypeError):
    """An argument of the wrong type."""


class StrategyNotRegisteredError(UsageError, RuntimeError):
    """``run()`` or ``results()`` was called before ``@study.strategy`` registered a function."""


class MissingDataError(UsageError, RuntimeError):
    """The study was created or reopened without ``data=...`` but the call needs it."""


class UnknownTrialError(UsageError, KeyError):
    """No trial matches the cache_key or params given (``annotate``)."""

    def __str__(self) -> str:  # KeyError would show the repr of the message
        return str(self.args[0]) if self.args else ""


class StudyNotFoundError(HonestSweepError, FileNotFoundError):
    """``Study.open`` found no study of that name."""


class IdentityError(HonestSweepError, ValueError):
    """A strategy or its parameters cannot be given a stable identity (hash)."""


class StrategySourceError(IdentityError):
    """The strategy's source code cannot be read, so it cannot be hashed."""


class UnstableParamError(IdentityError):
    """A parameter value has no stable canonical form (an arbitrary object, a function ...)."""


class UnstableCaptureError(IdentityError):
    """A value the strategy captures (closure variable, default argument) has no stable hash."""


class LedgerError(HonestSweepError, RuntimeError):
    """The ledger on disk is missing history it should have, or cannot be used as it is."""


class LedgerLostHistoryError(LedgerError):
    """Returns files exist but the ledger has no rows: the trial history appears to be lost."""


class LedgerReadOnlyError(LedgerError, PermissionError):
    """A write was attempted on read-only storage, or a read-only open was refused."""


class LedgerVersionError(LedgerError):
    """The ledger's format is newer than this honestsweep understands, or is not a 0.3.0+ ledger."""


class LedgerBusyError(LedgerError):
    """The ledger stayed locked by another process for longer than honestsweep is willing to wait."""


class LedgerCorruptError(LedgerError, ValueError):
    """Ledger contents are unusable (an invalid cache_key, a corrupt meta value)."""


class ExecutionError(HonestSweepError):
    """A trial backend failed (as opposed to a strategy failing inside a trial)."""


class WorkerPoolError(ExecutionError, RuntimeError):
    """The worker pool died or could not start."""


class BackendUnavailableError(ExecutionError, ImportError):
    """An optional backend or adapter needs a package that is not installed."""


class AnalysisError(HonestSweepError, ValueError):
    """The recorded trials cannot be analysed."""


class NoSuccessfulTrialsError(AnalysisError):
    """There is no successful trial to report on."""


def exit_code_for(exc: BaseException) -> int:
    """The CLI exit status for an exception: its class's ``exit_code``, 1 for anything else."""
    return getattr(exc, "exit_code", 1) if isinstance(exc, HonestSweepError) else 1
