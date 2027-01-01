"""Lazy method exports: unrelated optional methods are never imported eagerly."""
from __future__ import annotations

import ast
from importlib import import_module
from pathlib import Path


def _class_exports():
    # Read class declarations without importing third-party dependencies.
    # Retain the existing package-level class API.
    exports = {}
    root = Path(__file__).resolve().parent
    for initializer in sorted(root.glob("*/__init__.py")):
        package = initializer.parent.name
        tree = ast.parse(initializer.read_text(encoding="utf-8-sig"))
        for node in tree.body:
            if not isinstance(node, ast.ImportFrom) or node.level != 1 or not node.module:
                continue
            source = initializer.parent.joinpath(*node.module.split(".")).with_suffix(".py")
            if not source.is_file():
                continue
            classes = {item.name for item in ast.parse(
                source.read_text(encoding="utf-8-sig")).body if isinstance(item, ast.ClassDef)}
            for alias in node.names:
                if alias.name in classes:
                    exports[alias.asname or alias.name] = (package, alias.name)
    return exports


_EXPORTS = _class_exports()
_EXPORTS.update({
    "MCTSPartEvoRecipe": ("mcts_recipe", "MCTSPartEvoRecipe"),
    "PartEvoBranch": ("mcts_recipe", "PartEvoBranch"),
})
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    package, original = _EXPORTS[name]
    value = getattr(import_module(f".{package}", __name__), original)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


def import_all_method_classes_from_subfolders(root_directory: str):
    """Retained compatibility hook; imports now happen on explicit access."""
    pass
