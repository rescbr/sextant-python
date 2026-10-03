"""Exception type for all sextant-python errors."""


class SextantError(Exception):
    """Raised on any engine or binding failure (negative C return codes,
    bad arguments, library load failures)."""
