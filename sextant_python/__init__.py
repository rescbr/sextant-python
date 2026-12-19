"""sextant-python: Python client for the Sextant IVF-tree ANN index engine."""
from .errors import SextantError
from .options import BuildOptions, SearchOptions
from .filters import Filter
from .index import Hit, SextantIndex, set_threads, get_threads
from .scheduler import Scheduler, SchedulerStats

__all__ = ["SextantIndex", "Hit", "BuildOptions", "SearchOptions", "Filter",
           "SextantError", "set_threads", "get_threads",
           "Scheduler", "SchedulerStats"]
__version__ = "0.1.0"
