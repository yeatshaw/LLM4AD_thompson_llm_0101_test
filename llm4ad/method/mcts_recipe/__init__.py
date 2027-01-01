"""Recipe-level MCTS for EoH; kept separate from :mod:`mcts_ahd`."""

from .mcts_recipe import MCTSRecipe
from .eoh_adapter import (
    EoHRecipeExpander,
    NoReflectionEoHRecipeExpander,
    RefineEvoRecipeExpander,
)
from .refineevo_experience import RefineEvoExperienceManager
from .recipes import DEFAULT_RECIPES, get_default_recipes, validate_recipes

__all__ = ["MCTSRecipe", "MCTSPartEvoRecipe", "PartEvoBranch",
           "EoHRecipeExpander", "NoReflectionEoHRecipeExpander", "RefineEvoRecipeExpander",
           "RefineEvoExperienceManager"]
__all__ += ["DEFAULT_RECIPES", "get_default_recipes", "validate_recipes"]


def __getattr__(name):
    # EoH does not need PartEvo's clustering/scikit-learn dependencies.
    if name in {"MCTSPartEvoRecipe", "PartEvoBranch"}:
        from . import mcts_partevo_recipe
        value = getattr(mcts_partevo_recipe, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
