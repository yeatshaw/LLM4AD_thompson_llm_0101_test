"""Load components on demand, without importing optional method dependencies."""
from importlib import import_module

__all__ = ["base", "method", "task", "profiler", "llm"]


def __getattr__(name):
    if name in {"base", "method", "task"}:
        value = import_module(f".{name}", __name__)
    elif name in {"profiler", "llm"}:
        value = import_module(f".tools.{name}", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value

__version__ = '1.0.0'
