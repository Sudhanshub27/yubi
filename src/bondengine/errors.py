"""Typed exceptions for the bond pricing engine."""


class BondEngineError(Exception):
    """Base exception for all bond pricing engine errors."""


class ValidationError(BondEngineError, ValueError):
    """Raised when an input fails domain or invariant validation."""


class UnsupportedFrequencyError(ValidationError):
    """Raised when coupon frequency is not in {1, 2, 4, 12}."""


class UnknownDayCountError(ValidationError):
    """Raised when a day-count convention is unrecognized."""


class ScheduleError(ValidationError):
    """Raised when coupon schedule parameters are inconsistent."""


class ConvergenceError(BondEngineError):
    """Raised when an iterative solver fails to converge."""

