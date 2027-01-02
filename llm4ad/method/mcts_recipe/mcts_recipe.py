from __future__ import annotations

import copy
import json
import os
import base64
import concurrent.futures
import math
import inspect
import pickle
import random
import threading
from dataclasses import dataclass

from .budget import SampleBudgetExhausted
from ..recipe_selection import RecipeSelectionAdapter
from .mcts import RecipeMCTS, RecipeNode
from .population import RecipePopulation
from .persistence import RecipeStore
from .progress import RTProgress
from .recipes import validate_recipes

try:
    import numpy as np
except ImportError:  # pragma: no cover - NumPy is optional for the tree itself.
    np = None


@dataclass
class RecipeConfig:
    """A recipe is a complete reflection configuration.

    The fields are intentionally open-ended until the final recipe set is fixed.
    """

    recipe_id: str
    values: dict


class MCTSRecipe:
    """MCTS whose actions are reflection recipes and states are populations.

    ``expand_fn`` is injected so the EoH-specific prompt/operator pipeline can
    evolve independently of this tree implementation. It must have signature
    ``expand_fn(population, recipe_config, selection_num, target_size)`` and
    return a list of feasible Function objects. The callback owns the EoH
    reference selection, reflection prompt, operator scheduling, evaluation,
    and retry-until-a-generation-is-complete logic.
    """

    def __init__(self, recipes, pop_size=10, selection_num=2,
                 max_depth=50, exploration_constant=0.1,
                 depth_balance_weight=0.0,
                 node_batch_size=100, store_dir="recipe_mcts",
                 expand_fn=None, seed=None, max_sample_count=None,
                 elite_pool_size=0, adaptive_config=None,
                 population_class=RecipePopulation, track_best_population=False,
                 depth_bonus_weight=0.0, progress=None):
        self.adaptive_config = dict(adaptive_config or {})
        self.population_search = self.adaptive_config.get("population_search")
        if self.population_search not in (None, "tree", "flat"):
            raise ValueError("Unknown population search mode")
        self.single_population = self.population_search == "flat"
        if self.population_search and (
                self.adaptive_config.get("recipes_per_expansion") != 1
                or not self.adaptive_config.get("enabled") or not max_sample_count
                or (self.single_population and not self.adaptive_config.get("allow_repeated_recipes")) or elite_pool_size):
            raise ValueError("Matched search requires one adaptive decision per batch and no elite archive")
        recipes = validate_recipes(
            recipes, fixed_branching=self.adaptive_config.get("strategy") == "fixed_branching")
        self.recipes = {
            k: (v if isinstance(v, RecipeConfig) else RecipeConfig(k, dict(v)))
            for k, v in recipes.items()
        }
        self.pop_size = int(pop_size)
        self.selection_num = int(selection_num)
        self.max_depth = int(max_depth)
        self.expand_fn = expand_fn
        self.population_class = population_class
        self.elite_pool_size = int(elite_pool_size or 0)
        if self.elite_pool_size < 0:
            raise ValueError("elite_pool_size must be >= 0")
        self.use_elite_pool = self.elite_pool_size > 0
        self.recipe_adapter = RecipeSelectionAdapter(self.recipes, self.adaptive_config)
        # UNCERTAIN: the exact recipe definitions and EoH integration callback
        # are deliberately supplied by the task runner, not hard-coded here.
        self.depth_balance_weight = float(depth_balance_weight)
        self.tree = RecipeMCTS(
            self.recipes, exploration_constant, max_depth,
            depth_balance_weight=self.depth_balance_weight,
            depth_bonus_weight=depth_bonus_weight)
        self._sync_recipe_adapter()
        self.store = RecipeStore(store_dir, node_batch_size,
                                 track_best_population=track_best_population)
        self.progress = progress if progress is not None else RTProgress(self.store.directory)
        # All recipe-MCTS variants share the disk-backed tree index. The
        # selected node's population snapshot is loaded only when expanded.
        self._disk_tree_mode = True
        self._tree_checkpoint_pending = False
        # Compact, non-algorithm tree metadata generated after the last node
        # snapshot flush. It is committed only after the corresponding node
        # records are durable, preventing a checkpoint from pointing at a
        # node that still exists only in RecipeStore.buffer.
        self._tree_root_id = None
        self._pending_tree_updates = {}
        if max_sample_count is not None:
            max_sample_count = int(max_sample_count)
            if max_sample_count < 1:
                raise ValueError("max_sample_count must be >= 1")
        self.max_sample_count = max_sample_count
        self._sample_limit_logged = False
        self._next_population_node_id = 1
        self._checkpoint_index = max((
            int(entry.name[len("checkpoint_"):-5])
            for entry in os.scandir(self.store.directory)
            if entry.name.startswith("checkpoint_") and entry.name.endswith(".json")
            and entry.name[len("checkpoint_"):-5].isdigit()
        ), default=0)
        self._tree_lock = threading.RLock()
        self._elite_pool = self._load_elite_pool() if self.use_elite_pool else []
        self._best_score = float('-inf')
        self._cumulative_token_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        self._total_sample_count = 0
        self._seed = seed
        if seed is not None:
            random.seed(seed)
            if np is not None:
                np.random.seed(seed)

    def initialize(self, individuals, initial_samples_recorded=False,
                   initial_token_usage=None):
        population = self.population_class(copy.deepcopy(individuals), self.pop_size)
        if not population.individuals:
            raise ValueError("initial population cannot be empty")
        self._register_unordered_samples(population.individuals)
        best, mean, std = self._population_stats(population)
        root_id = self._next_population_node_id
        self._next_population_node_id += 1
        root = RecipeNode(
            root_id,
            best,
            depth=0,
            token_usage=initial_token_usage,
            stagnation_iteration=0,
            best_score=best,
            score_mean=mean,
            score_std=std,
        )
        self.tree.root = root
        if not initial_samples_recorded:
            self._record_evaluated_candidates(population.individuals, root)
        self._update_elite_pool(population.individuals)
        self._write_node(root, population, None, [], initial_token_usage)
        self.store.flush()
        self._set_pending_tree_state(root_id, [{
            "population_node_id": root_id,
            "parent_population_node_id": None,
            "depth": 0,
            "Q": float(root.Q),
            "visits": int(root.visits),
            "children_population_node_ids": [],
            "expanded_recipe_ids": [],
            "incoming_recipe_id": None,
            "token_usage": dict(initial_token_usage or {}),
            "stagnation_iteration": 0,
            "best_score": best,
            "score_mean": mean,
            "score_std": std,
        }])
        self._commit_pending_tree_state()
        self._checkpoint_index += 1
        self._write_checkpoint()
        self.tree.root = None
        return root

    def _register_unordered_samples(self, individuals):
        for item in individuals:
            if getattr(item, "_recipe_sample_order", None) is None:
                item._recipe_sample_order = self.reserve_sample_order()

    def _attach_parent_functions(self, functions):
        from .resume import function_from_record

        parent_ids = {
            parent_id
            for function in functions
            for parent_id in getattr(function, "_eoh_parent_ids", ())
            if parent_id is not None
        }
        parent_records = self.store.load_sample_records(parent_ids)
        parent_functions = {
            parent_id: function_from_record(parent_record)
            for parent_id, parent_record in parent_records.items()
        }
        for function in functions:
            function._recipe_parent_functions = tuple(
                parent_functions[parent_id]
                for parent_id in getattr(function, "_eoh_parent_ids", ())
                if parent_id in parent_functions
            )

    def _load_elite_pool(self, sample_orders=None):
        from .resume import function_from_record

        records = self.store.load_elite_pool_records()
        if not records and sample_orders:
            record_by_id = self.store.load_sample_records(sample_orders)
            records = [record_by_id[int(sample_order)]
                       for sample_order in sample_orders
                       if int(sample_order) in record_by_id]
        functions = []
        for record in records:
            try:
                functions.append(function_from_record(record))
            except Exception as exc:
                print(f"Skipping invalid elite-pool record: {exc}", flush=True)
        elite = RecipePopulation.best_unique(functions, self.elite_pool_size)
        self._attach_parent_functions(elite)
        return elite

    @staticmethod
    def _elite_signature(individuals):
        return tuple(
            (getattr(item, "_recipe_sample_order", None),
             float(getattr(item, "score", float("-inf"))),
             str(item))
            for item in individuals
        )

    def _update_elite_pool(self, individuals):
        if not self.use_elite_pool:
            return False
        old_signature = self._elite_signature(self._elite_pool)
        candidates = list(self._elite_pool) + copy.deepcopy(list(individuals))
        self._elite_pool = RecipePopulation.best_unique(
            candidates, self.elite_pool_size)
        self._attach_parent_functions(self._elite_pool)
        if self._elite_signature(self._elite_pool) == old_signature:
            return False
        self.store.write_elite_pool(self._elite_pool, self.elite_pool_size)
        return True

    def _reference_population(self, population, elite_snapshot):
        if not self.use_elite_pool or not elite_snapshot:
            return population
        return population.with_extra_reference_individuals(elite_snapshot)

    def reserve_sample_order(self):
        """Reserve one EoH-style sampling attempt before generation starts.

        The order counts calls to i1/e1/e2/m1/m2, including invalid code or
        failed evaluations.  It is intentionally independent of feasible
        algorithm IDs.
        """
        with self._tree_lock:
            if self.sample_budget_exhausted():
                self._log_sample_limit_once_locked()
                raise SampleBudgetExhausted(
                    f"sample limit reached: {self._total_sample_count}/"
                    f"{self.max_sample_count}")
            self._total_sample_count += 1
            return self._total_sample_count

    def sample_budget_exhausted(self):
        return (self.max_sample_count is not None
                and self._total_sample_count >= self.max_sample_count)

    def _log_sample_limit_once_locked(self):
        if not self._sample_limit_logged:
            print(
                f"Sample limit reached "
                f"({self._total_sample_count}/{self.max_sample_count}); "
                "no new samples will be started. Waiting for running "
                "evaluations to finish.",
                flush=True,
            )
            self._sample_limit_logged = True

    def _record_sample_progress(self, individual, population_node_id, depth):
        code = (individual.to_code_without_docstring()
                if hasattr(individual, "to_code_without_docstring") else str(individual))
        self.progress.record_evaluation(
            getattr(individual, "_recipe_sample_order", None),
            getattr(individual, "score", None), population_node_id=population_node_id,
            token_usage=getattr(individual, "_recipe_token_usage", None),
            depth=depth, operator=getattr(individual, "operator", None),
            recipe_id=getattr(individual, "_recipe_id", None),
            parent_sample_orders=list(getattr(individual, "_eoh_parent_ids", ())),
            algorithm=getattr(individual, "algorithm", ""), function=code, program=code)

    def record_evaluated_sample(self, individual, population_node_id, depth, *, record_progress=True):
        with self._tree_lock:
            self._register_unordered_samples([individual])
            if record_progress:
                self._record_sample_progress(individual, population_node_id, depth)
            score = getattr(individual, "score", None)
            if score is not None and math.isfinite(float(score)):
                self._best_score = max(self._best_score, float(score))

    def _record_evaluated_candidates(self, individuals, population_node):
        for individual in individuals:
            self.record_evaluated_sample(
                individual, population_node.population_node_id, population_node.depth)

    def _write_convergence_outputs(self, plot=False):
        if plot:
            self.progress.finish()
            self.store.write_population_convergence()

    def _write_node(self, node, population, recipe_id, experiences,
                    token_usage=None):
        if token_usage is None:
            token_usage = getattr(node, "token_usage", None)
        self._accumulate_token_usage(token_usage)
        flushed = self.store.add(
            node.population_node_id, node.parent_population_node_id,
            node.depth, recipe_id, population.generation, population,
            experiences, token_usage=token_usage)
        if flushed is not None:
            if self._disk_tree_mode:
                self._tree_checkpoint_pending = True
            else:
                self._checkpoint_index += 1
                self._write_checkpoint()

    def _accumulate_token_usage(self, usage):
        """Add one node/initialization aggregate to the checkpoint total."""
        if not isinstance(usage, dict):
            return
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        completion = int(usage.get("completion_tokens", 0) or 0)
        self._cumulative_token_usage["prompt_tokens"] += prompt
        self._cumulative_token_usage["completion_tokens"] += completion
        self._cumulative_token_usage["total_tokens"] += int(
            usage.get("total_tokens", prompt + completion) or prompt + completion)

    def _load_node_state(self, node_id):
        from .resume import function_from_record

        record = self.store.load_node(node_id)
        functions = [function_from_record(item)
                     for item in record.get("algorithms", [])]
        self._attach_parent_functions(functions)
        population = self.population_class(functions, self.pop_size,
                                      record.get("generation", 0))
        return population, list(record.get("experiences", []))

    def _sync_recipe_adapter(self):
        self.tree.allow_repeated_recipes = (
            self.recipe_adapter.allow_repeated_recipes or self.recipe_adapter.fixed_branching)
        self.adaptive_enabled = self.recipe_adapter.enabled
        self.adaptive_recipe_count = self.recipe_adapter.recipe_count
        self.adaptive_router = self.recipe_adapter.router
        self.adaptive_reward_best_weight = self.recipe_adapter.best_weight
        self.adaptive_reward_mean_weight = self.recipe_adapter.mean_weight

    @staticmethod
    def _population_stats(population):
        scores = np.asarray([
            float(item.score) for item in population.individuals
            if getattr(item, "score", None) is not None
        ], dtype=float)
        if scores.size == 0:
            raise ValueError("population has no scored individuals")
        return float(np.max(scores)), float(np.mean(scores)), float(np.std(scores))

    def _adaptive_state(self, node, population):
        state = self.recipe_adapter.context(
            node.depth, getattr(node, "stagnation_iteration", 0),
            [item.score for item in population.individuals if item.score is not None])
        if self.population_search:
            # Sample progress has the same meaning with and without a tree.
            state[0] = self._total_sample_count / self.max_sample_count
        return state

    def _adaptive_reward(self, parent_population, child_population):
        return self.recipe_adapter.reward(
            [item.score for item in parent_population.individuals if item.score is not None],
            [item.score for item in child_population.individuals if item.score is not None])

    def expand_node(self, node, population, experiences=None):
        """Expand pending recipes from one shared parent snapshot."""
        if self.expand_fn is None:
            raise NotImplementedError(
                "Provide expand_fn implementing EoH reflection + operator scheduling.")
        if self.sample_budget_exhausted():
            with self._tree_lock:
                self._log_sample_limit_once_locked()
            return []
        pending_recipes = [
            (recipe_id, recipe)
            for recipe_id, recipe in self.recipes.items()
            if self.tree.allow_repeated_recipes or recipe_id not in node.expanded_recipe_ids
        ]
        if not self.tree.has_pending_recipes(node.expanded_recipe_ids):
            raise RuntimeError(
                f"Population node {node.population_node_id} is already fully expanded")
        adaptive_state = None
        if self.adaptive_enabled:
            adaptive_state = self._adaptive_state(node, population)
        selected_ids, _ = self.recipe_adapter.select(
            adaptive_state, [recipe_id for recipe_id, _ in pending_recipes])
        if self.recipe_adapter.uniform or self.tree.allow_repeated_recipes:
            pending_recipes = [(recipe_id, self.recipes[recipe_id]) for recipe_id in selected_ids]
        else:
            selected_set = set(selected_ids)
            pending_recipes = [
                (recipe_id, recipe) for recipe_id, recipe in pending_recipes
                if recipe_id in selected_set
            ]
        if self.recipe_adapter.uniform:
            print(
                f"Uniform recipe selection node={node.population_node_id} selected={selected_ids}",
                flush=True,
            )
        if self.recipe_adapter.fixed_branching:
            print(
                f"No-reflection expansion node={node.population_node_id} "
                f"branches={len(pending_recipes)}",
                flush=True,
            )
        if self.adaptive_enabled:
            print(
                f"Adaptive recipe selection node={node.population_node_id} "
                f"state={adaptive_state} selected="
                f"{[recipe_id for recipe_id, _ in pending_recipes]}",
                flush=True,
            )
        children = []

        with self._tree_lock:
            first_child_id = self._next_population_node_id
            self._next_population_node_id += len(pending_recipes)
            elite_snapshot = (copy.deepcopy(self._elite_pool)
                              if self.use_elite_pool else [])

        def expand_recipe(child_id, recipe_id, recipe):
            with self._tree_lock:
                prior_record = self._best_score
                if self.sample_budget_exhausted():
                    self._log_sample_limit_once_locked()
                    return
            branch_experiences = copy.deepcopy(list(experiences or []))
            branch_population = population.clone()
            reference_population = self._reference_population(
                branch_population, elite_snapshot)
            expander = (self.expand_fn[recipe_id]
                        if isinstance(self.expand_fn, dict) else self.expand_fn)
            attempted_samples = 0

            def sample_order_callback():
                nonlocal attempted_samples
                order = self.reserve_sample_order()
                attempted_samples += 1
                return order

            sample_callback = lambda individual: self.record_evaluated_sample(
                individual, child_id, node.depth + 1)
            callbacks = dict(on_evaluated=sample_callback, reserve_sample_order=sample_order_callback)
            if "on_rejected" in inspect.signature(expander).parameters:
                callbacks["on_rejected"] = self.progress.record_rejection
            if recipe.values.get("refineevo_experience", False):
                result = expander(
                    reference_population, recipe, self.selection_num,
                    self.pop_size, experiences=branch_experiences,
                    **callbacks)
            else:
                result = expander(
                    reference_population, recipe, self.selection_num, self.pop_size,
                    **callbacks)
            if isinstance(result, tuple):
                offspring, new_experiences = result
            else:
                offspring, new_experiences = result, []
            node_token_usage = getattr(expander, "last_node_token_usage", None)
            if not offspring and attempted_samples == 0 \
                    and self.sample_budget_exhausted():
                return
            with self._tree_lock:
                if offspring:
                    for individual in offspring:
                        if getattr(individual, "_recipe_sample_order", None) is None:
                            self.record_evaluated_sample(individual, child_id, node.depth + 1)
                    child_population = branch_population.survival(offspring)
                else:
                    child_population = branch_population.inherited_next_generation()
                child_best, child_mean, child_std = self._population_stats(
                    child_population)
                stagnation_iteration = (
                    0 if child_best > node.best_score
                    else node.stagnation_iteration + 1
                )
                child = RecipeNode(
                    child_id,
                    child_best,
                    depth=0 if self.single_population else node.depth + 1,
                    parent=None if self.single_population else node,
                    incoming_recipe_id=recipe_id,
                    token_usage=node_token_usage,
                    stagnation_iteration=stagnation_iteration,
                    best_score=child_best,
                    score_mean=child_mean,
                    score_std=child_std,
                )
                if not self.single_population:
                    node.add_child(child)
                    self.tree.backpropagate(child)
                branch_experiences.extend(new_experiences)
                self._update_elite_pool(child_population.individuals)
                if self.adaptive_enabled:
                    reward = self._adaptive_reward(
                        population, child_population)
                    if self.recipe_adapter.cost_aware:
                        from ...tools.profiler.sample_convergence import reported_tokens
                        reward = self.recipe_adapter.credit(
                            reward, node.best_score, reported_tokens(node_token_usage), bool(offspring),
                            record=prior_record, child_best=child_best, attempted=attempted_samples,
                            unique_scores=len({round(float(f.score),7) for f in offspring
                                               if f.score is not None}) if self.recipe_adapter.frontier_credit else 0)
                        if self.adaptive_config.get("novelty_credit"):
                            # Credit new competitive scores once, including failed draws in the denominator.
                            old = {round(float(f.score), 8) for f in population.individuals}
                            valid = [float(f.score) for f in offspring if f.score is not None and math.isfinite(f.score)]
                            cutoff = min(f.score for f in population.individuals)
                            new = {round(s, 8) for s in valid if s > cutoff} - old
                            n = max(1, attempted_samples)
                            gain = max(0., child_best-node.best_score)
                            value = .75*math.tanh(gain/max(.002*abs(node.best_score), 1e-9)) + .25*len(new)/n
                            reward = value/math.sqrt(max(1, reported_tokens(node_token_usage)/10000)) - .2*(1-len(valid)/n)
                        print(f"Branch credit {recipe_id} {reward:.5f}", flush=True)
                    self.recipe_adapter.update(
                        recipe_id, adaptive_state, reward)
                self._write_node(child, child_population, recipe_id,
                                 branch_experiences, node_token_usage)
                elite_text = (f" elite_pool={len(self._elite_pool)}/"
                              f"{self.elite_pool_size}"
                              if self.use_elite_pool else "")
                print(
                    f"Generated population node {child_id} "
                    f"recipe={recipe_id} depth={child.depth} "
                    f"tokens={node_token_usage}{elite_text}",
                    flush=True,
                )
                children.append(child)

        with concurrent.futures.ThreadPoolExecutor(
                max_workers=len(pending_recipes)) as executor:
            futures = [
                executor.submit(expand_recipe, first_child_id + index, recipe_id, recipe)
                for index, (recipe_id, recipe) in enumerate(pending_recipes)
            ]
            for future in futures:
                future.result()
        return children

    def run(self, initial_individuals=None, checkpoint=None,
            initial_samples_recorded=False, initial_token_usage=None):
        if checkpoint is not None:
            self.restore(checkpoint)
            newest_node = self.store.restore_best_population(self._next_population_node_id)
            if newest_node is not None:
                self._next_population_node_id = max(self._next_population_node_id, newest_node + 1)
            print(f"Checkpoint restored: samples={self._total_sample_count}/{self.max_sample_count}, "
                  f"Thompson={self.adaptive_enabled}", flush=True)
        else:
            if initial_individuals is None:
                raise ValueError("initial_individuals is required for a new run")
            if self.store.has_population_nodes():
                raise FileExistsError(
                    f"{self.store.directory} already contains population nodes; "
                    "use a new LLM4AD_LOG_DIR or set LLM4AD_CHECKPOINT")
            self.initialize(initial_individuals, initial_samples_recorded,
                            initial_token_usage)
        while True:
            if self.sample_budget_exhausted():
                with self._tree_lock:
                    self._log_sample_limit_once_locked()
                break
            node = (self._select_disk_tree_node()
                    if self._disk_tree_mode else self.tree.select())
            if node is None:
                break
            if node.depth >= self.max_depth:
                break
            population, experiences = self._load_node_state(node.population_node_id)
            children = self.expand_node(node, population, experiences)
            if self._disk_tree_mode:
                self._write_disk_tree_transition(node, children)
                if self._disk_tree_mode:
                    self.store.flush()
                    self._commit_pending_tree_state()
                    self._checkpoint_index += 1
                    self._write_checkpoint()
                    self._tree_checkpoint_pending = False
                has_children = bool(children)
                for child in children:
                    child.parent = None
                node.children.clear()
                del children, population, node, experiences
                self.tree.root = None
                if self.sample_budget_exhausted():
                    with self._tree_lock:
                        self._log_sample_limit_once_locked()
                    break
                if not has_children:
                    break
                continue
            if self.sample_budget_exhausted():
                with self._tree_lock:
                    self._log_sample_limit_once_locked()
                break
            if not children or any(child.depth >= self.max_depth for child in children):
                break
        self.store.flush()
        self._commit_pending_tree_state()
        self._checkpoint_index += 1
        self._write_checkpoint()
        self._write_convergence_outputs(plot=True)
        return self.tree.root

    def _disk_tree_records(self):
        from .tree_index import DiskNodeMapping
        root_id = self._tree_root_id
        if root_id is None:
            root_id = self.store._tree_index.header().get('root_id')
        return root_id, DiskNodeMapping(self.store._tree_index, self._pending_tree_updates)

    def _disk_tree_payload(self):
        root_id, records = self._disk_tree_records()
        return {'root_id': root_id, 'nodes': records.values()}

    def _set_pending_tree_state(self, root_id, records, changed_ids=None):
        self._tree_root_id = int(root_id) if root_id is not None else None
        if hasattr(records, "get"):
            for node_id in changed_ids or ():
                if node_id in records:
                    self._pending_tree_updates[int(node_id)] = dict(
                        records[node_id])
        else:
            for item in records:
                if item.get("population_node_id") is not None:
                    self._pending_tree_updates[
                        int(item["population_node_id"])] = dict(item)

    def _commit_pending_tree_state(self):
        if self._pending_tree_updates:
            self.store.write_tree_state(self._tree_root_id, self._pending_tree_updates.values())
            self._pending_tree_updates.clear()

    def _select_disk_tree_node(self):
        from .mcts import RecipeNode
        root_id, records = self._disk_tree_records()
        if root_id is None:
            raise KeyError('disk-backed MCTS tree has no root')
        index = self.store._tree_index
        def has_pending_recipes(item):
            return self.tree.has_pending_recipes(item.get('expanded_recipe_ids', []))

        def expandable(item):
            return int(item['depth']) < self.max_depth and has_pending_recipes(item)
        def uct(item, siblings=None):
            parent_id = item.get('parent_node_id', item.get('parent_population_node_id'))
            if parent_id is None:
                if self.tree.allow_repeated_recipes:
                    return self.tree.root_expansion_priority(float(item['visits']))
                return float('inf')
            low, high = float('inf'), float('-inf')
            for sibling in (index.children(parent_id) if siblings is None else siblings):
                q = float(sibling['Q'])
                low, high = min(low, q), max(high, q)
            q = float(item['Q'])
            exploit = (q - low) / (high - low) if high > low else 0.0
            parent = records[parent_id]
            return exploit + self.tree.exploration_constant * math.sqrt(
                math.log(float(parent['visits']) + 1.0) / max(float(item['visits']), 1.0))
        selected = None
        if self.single_population:
            # Only the current snapshot is eligible. Never scan historical scores.
            selected = records[root_id]
        elif (self.depth_balance_weight == self.tree.depth_bonus_weight == 0.0
                and not self.tree.allow_repeated_recipes):
            selected = records[root_id]
            while not has_pending_recipes(selected):
                siblings = list(index.children(int(selected['population_node_id'])))
                if not siblings:
                    break
                selected = max(siblings, key=lambda item: uct(item, siblings))
            if not expandable(selected):
                selected = None
                for item in records.values():
                    if expandable(item) and (selected is None or float(item['Q']) > float(selected['Q'])):
                        selected = item
        else:
            depth_counts = {}
            deepest = 0
            for item in records.values():
                depth = int(item['depth'])
                depth_counts[depth] = depth_counts.get(depth, 0) + 1
                if expandable(item):
                    deepest = max(deepest, depth)
            max_count = max(depth_counts.values(), default=1)
            best_value = float('-inf')
            for item in records.values():
                if not expandable(item):
                    continue
                depth = int(item['depth'])
                value = uct(item) + self.tree.depth_selection_adjustment(
                    depth, depth_counts[depth], max_count, deepest)
                if selected is None or value > best_value:
                    selected, best_value = item, value
        if selected is None:
            return None
        # Load only the chosen snapshot for recipe-context and lineage metadata.
        snapshot = self.store.load_node(selected['population_node_id'])
        node = RecipeNode(selected['population_node_id'], selected['Q'],
                          depth=selected['depth'], visits=selected['visits'],
                          incoming_recipe_id=snapshot.get('incoming_recipe_id'),
                          best_score=snapshot.get('best_score', selected['Q']),
                          stagnation_iteration=selected.get('stagnation_iteration', 0))
        node.parent_population_node_id = selected.get('parent_population_node_id')
        node.expanded_recipe_ids = set(selected.get('expanded_recipe_ids', []))
        return node

    def _write_disk_tree_transition(self, parent_node, children):
        """Update only the on-disk tree index after a node expansion."""
        if self.single_population:
            if children:
                child, = children
                self._set_pending_tree_state(child.population_node_id, [dict(
                    population_node_id=child.population_node_id, parent_population_node_id=None,
                    depth=0, Q=float(child.Q), visits=1, expanded_recipe_ids=[],
                    incoming_recipe_id=child.incoming_recipe_id, token_usage=child.token_usage,
                    stagnation_iteration=child.stagnation_iteration, best_score=child.best_score,
                    score_mean=child.score_mean, score_std=child.score_std)])
            return
        root_id, records = self._disk_tree_records()
        if root_id is None:
            root_id = parent_node.population_node_id
        parent_id = int(parent_node.population_node_id)
        parent = records.setdefault(parent_id, {
            "population_node_id": parent_id,
            "parent_population_node_id": None,
            "depth": int(parent_node.depth),
            "Q": float(parent_node.Q),
            "visits": int(parent_node.visits),
            "expanded_recipe_ids": [],
            "incoming_recipe_id": parent_node.incoming_recipe_id,
            "token_usage": getattr(parent_node, "token_usage", None),
            "stagnation_iteration": int(parent_node.stagnation_iteration),
            "best_score": float(parent_node.best_score),
            "score_mean": parent_node.score_mean,
            "score_std": parent_node.score_std,
        })
        parent["expanded_recipe_ids"] = sorted(
            set(parent.get("expanded_recipe_ids", [])) |
            {child.incoming_recipe_id for child in children
             if child.incoming_recipe_id is not None}
        )
        parent["children_population_node_ids"] = sorted(
            set(parent.get("children_population_node_ids", []))
            | {int(child.population_node_id) for child in children}
        )
        for child in children:
            child_id = int(child.population_node_id)
            records[child_id] = {
                "population_node_id": child_id,
                "parent_population_node_id": parent_id,
                "depth": int(child.depth),
                "Q": float(child.Q),
                "visits": max(int(child.visits), 2),
                "expanded_recipe_ids": sorted(child.expanded_recipe_ids),
                "incoming_recipe_id": child.incoming_recipe_id,
                "token_usage": getattr(child, "token_usage", None),
                "stagnation_iteration": int(child.stagnation_iteration),
                "best_score": float(child.best_score),
                "score_mean": child.score_mean,
                "score_std": child.score_std,
            }
            # RecipeMCTS.backpropagate increments every ancestor once for
            # each newly created child. Apply the same update to disk
            # metadata without retaining those ancestors as Python objects.
            propagated_id = parent_id
            child_q = float(child.Q)
            while propagated_id is not None and propagated_id in records:
                propagated = records[propagated_id]
                propagated["Q"] = max(float(propagated.get("Q", child_q)),
                                       child_q)
                propagated["visits"] = int(propagated.get("visits", 1)) + 1
                records[propagated_id] = propagated
                propagated_id = propagated.get("parent_population_node_id")
        changed_ids = set()
        current_id = parent_id
        while current_id is not None and current_id in records:
            changed_ids.add(current_id)
            current_id = records[current_id].get(
                "parent_population_node_id")
        changed_ids.update(int(child.population_node_id) for child in children)
        self._set_pending_tree_state(root_id, records, changed_ids)

    def restore(self, checkpoint):
        """Restore tree metadata and RNG state for continued training."""
        from .resume import load_checkpoint, restore_tree
        state = load_checkpoint(checkpoint)
        adaptive_state = state.get("adaptive")
        restored_recipes = validate_recipes(
            state["recipes"], fixed_branching=isinstance(adaptive_state, dict)
            and adaptive_state.get("strategy") == "fixed_branching")
        missing_expanders = set(restored_recipes).difference(
            self.expand_fn if isinstance(self.expand_fn, dict) else restored_recipes)
        if missing_expanders:
            raise ValueError(
                f"checkpoint recipes have no expander: {sorted(missing_expanders)}")
        self.recipes = {
            key: RecipeConfig(key, dict(values))
            for key, values in restored_recipes.items()
        }
        self.tree.recipes = dict(self.recipes)
        self.pop_size = int(state["pop_size"])
        self.selection_num = int(state["selection_num"])
        self.max_depth = int(state["max_depth"])
        self.tree.max_depth = self.max_depth
        if "max_sample_count" in state:
            saved_limit = state.get("max_sample_count")
            self.max_sample_count = (None if saved_limit is None
                                     else int(saved_limit))
        if "exploration_constant" in state:
            self.tree.exploration_constant = float(state["exploration_constant"])
        self.depth_balance_weight = float(state.get(
            "depth_balance_weight", state.get("depth_bias", self.depth_balance_weight)))
        self.tree.depth_balance_weight = self.depth_balance_weight
        self.tree.depth_bonus_weight = float(state.get("depth_bonus_weight", 0.0))
        if "elite_pool_size" in state:
            self.elite_pool_size = int(state.get("elite_pool_size") or 0)
            if self.elite_pool_size < 0:
                raise ValueError("checkpoint elite_pool_size must be >= 0")
            self.use_elite_pool = self.elite_pool_size > 0
            self._elite_pool = (self._load_elite_pool(state.get("elite_sample_orders"))
                            if self.use_elite_pool else [])
        if isinstance(adaptive_state, dict):
            self.recipe_adapter.load_state_dict(adaptive_state)
            self._sync_recipe_adapter()
        if self._disk_tree_mode:
            tree_state = self.store.load_tree_state()
            if tree_state.get("root_id") is None and state.get("nodes"):
                nodes = list(state.get("nodes", []))
                root_id = state.get("tree_root_id")
                if root_id is None:
                    root_id = nodes[0].get("population_node_id")
                self.store.write_tree_state(root_id, nodes)
            self.tree.root = None
            self._tree_root_id = self.store.load_tree_state().get("root_id")
            self._pending_tree_updates = {}
        else:
            root, _ = restore_tree(state)
            if root is None:
                raise ValueError("checkpoint does not contain a root node")
            self.tree.root = root
        self._next_population_node_id = int(
            state.get("next_population_node_id",
                      state.get("last_population_node_id", 0) + 1))
        self._total_sample_count = int(state["total_sample_count"])
        self._best_score = float(state.get("best_score", self._best_score))
        saved_usage = state.get("cumulative_token_usage")
        if isinstance(saved_usage, dict):
            self._cumulative_token_usage = {
                "prompt_tokens": int(saved_usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(saved_usage.get("completion_tokens", 0) or 0),
                "total_tokens": int(saved_usage.get("total_tokens", 0) or 0),
            }
        self.progress.restore(state["rt_progress"])
        self.restore_random_state(state)

    def _write_checkpoint(self):
        self.progress.save()
        path = os.path.join(self.store.directory,
                            f"checkpoint_{self._checkpoint_index:06d}.json")
        nodes = []
        if self._disk_tree_mode:
            # The historical tree index remains in tree_state.json. The
            # checkpoint stores only its location and root ID.
            tree_root_id = self._tree_root_id
            if tree_root_id is None:
                tree_root_id = self.store.load_tree_state().get("root_id")
        elif self.tree.root is not None:
            stack = [self.tree.root]
            while stack:
                node = stack.pop()
                nodes.append({
                    "population_node_id": node.population_node_id,
                    "parent_population_node_id": node.parent_population_node_id,
                    "depth": node.depth,
                    "Q": node.Q,
                    "visits": node.visits,
                    "children_population_node_ids": [x.population_node_id for x in node.children],
                    "expanded_recipe_ids": sorted(node.expanded_recipe_ids),
                    "incoming_recipe_id": node.incoming_recipe_id,
                    "token_usage": getattr(node, "token_usage", None),
                    "stagnation_iteration": getattr(
                        node, "stagnation_iteration", 0),
                    "best_score": getattr(node, "best_score", node.Q),
                    "score_mean": getattr(node, "score_mean", None),
                    "score_std": getattr(node, "score_std", None),
                })
                stack.extend(node.children)
            tree_root_id = self.tree.root.population_node_id
        else:
            tree_root_id = None
        state = {
            # The counter always points to the next unused ID.  Keep both
            # fields for compatibility with older checkpoints.
            "last_population_node_id": max(0, self._next_population_node_id - 1),
            "next_population_node_id": self._next_population_node_id,
            "total_sample_count": self._total_sample_count,
            "max_sample_count": self.max_sample_count,
            "best_score": self._best_score,
            "max_depth": self.max_depth,
            "pop_size": self.pop_size,
            "selection_num": self.selection_num,
            "elite_pool_size": self.elite_pool_size if self.use_elite_pool else 0,
            "elite_pool_count": len(self._elite_pool),
            "elite_sample_orders": [
                getattr(item, "_recipe_sample_order", None)
                for item in self._elite_pool
            ],
            "exploration_constant": self.tree.exploration_constant,
            "depth_balance_weight": self.tree.depth_balance_weight,
            "depth_bonus_weight": self.tree.depth_bonus_weight,
            "nodes": nodes,
            "tree_root_id": tree_root_id,
            "recipes": {k: v.values for k, v in self.recipes.items()},
            "adaptive": self.recipe_adapter.state_dict(),
            # Pickled/base64 states preserve exact Python and NumPy RNG state;
            # they are local checkpoint data, not executable input.
            "python_random_state": self._encode_state(random.getstate()),
            "numpy_random_state": (
                self._encode_state(np.random.get_state()) if np is not None else None
            ),
            # Cumulative LLM cost up to this checkpoint.  This is deliberately
            # the final field so it is easy to inspect in large checkpoint
            # files without opening node records.
            "cumulative_token_usage": dict(self._cumulative_token_usage),
            "rt_progress": self.progress.state_dict(),
        }
        self.store.write_checkpoint(path, state)

    @staticmethod
    def _encode_state(value):
        return base64.b64encode(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)).decode("ascii")

    @staticmethod
    def _decode_state(value):
        return pickle.loads(base64.b64decode(value.encode("ascii")))

    def restore_random_state(self, checkpoint):
        """Restore RNG state from a checkpoint dictionary or file path."""
        if isinstance(checkpoint, (str, os.PathLike)):
            with open(checkpoint, encoding="utf-8") as f:
                checkpoint = json.load(f)
        encoded = checkpoint.get("python_random_state")
        if encoded:
            random.setstate(self._decode_state(encoded))
        encoded = checkpoint.get("numpy_random_state")
        if encoded and np is not None:
            np.random.set_state(self._decode_state(encoded))
