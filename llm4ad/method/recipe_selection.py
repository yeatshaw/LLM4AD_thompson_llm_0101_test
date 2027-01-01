from __future__ import annotations

import random

import numpy as np


class ContextualThompsonRouter:
    """Multiple-play contextual Thompson sampler for recipe selection.

    Each recipe owns a linear-Gaussian reward model. The router can rank one
    draw per recipe for distinct selections, or redraw the posteriors for each
    selection when repeats are allowed. Context features are kept raw.
    """

    STATE_DIM = 5

    def __init__(self, recipe_ids, prior_precision=1.0,
                 posterior_scale=0.5, discount=1.0):
        self.discount = float(discount)
        if not 0 < self.discount <= 1:
            raise ValueError("discount must lie in (0, 1]")
        self.recipe_ids = tuple(str(x) for x in recipe_ids)
        self.prior_precision = float(prior_precision)
        self.posterior_scale = float(posterior_scale)
        if self.prior_precision <= 0:
            raise ValueError("prior_precision must be positive")
        if self.posterior_scale <= 0:
            raise ValueError("posterior_scale must be positive")
        self._reset()

    def _reset(self):
        dimension = self.STATE_DIM + 1  # five raw features plus intercept
        self.A = {
            recipe_id: self.prior_precision * np.eye(dimension)
            for recipe_id in self.recipe_ids
        }
        self.b = {
            recipe_id: np.zeros(dimension, dtype=float)
            for recipe_id in self.recipe_ids
        }
        self.trials = {recipe_id: 0 for recipe_id in self.recipe_ids}

    @staticmethod
    def _features(state):
        values = np.asarray(list(state), dtype=float)
        if values.shape != (ContextualThompsonRouter.STATE_DIM,):
            raise ValueError(
                f"context state must contain exactly "
                f"{ContextualThompsonRouter.STATE_DIM} values")
        if not np.all(np.isfinite(values)):
            raise ValueError("context state must contain finite values")
        return np.concatenate(([1.0], values))

    def _sample_value(self, recipe_id, features):
        A = self.A[recipe_id]
        b = self.b[recipe_id]
        A_inv = np.linalg.pinv(A)
        theta_hat = A_inv @ b
        covariance = self.posterior_scale ** 2 * A_inv
        covariance = (covariance + covariance.T) / 2.0
        covariance += 1e-10 * np.eye(covariance.shape[0])
        theta_sample = np.random.multivariate_normal(
            theta_hat, covariance, check_valid="ignore")
        return float(features @ theta_sample)

    def select_top_k(self, state, candidate_ids, k=3):
        """Select k distinct recipes using multiple-play Thompson sampling."""
        candidates = [str(x) for x in candidate_ids]
        if not candidates:
            return [], {}
        k = min(int(k), len(candidates))
        features = self._features(state)

        # Guarantee cold-start coverage before relying on posterior samples.
        untried = [recipe_id for recipe_id in candidates
                   if self.trials.get(recipe_id, 0) == 0]
        selected = random.sample(untried, min(k, len(untried)))

        sampled_values = {}
        for recipe_id in candidates:
            if recipe_id in selected:
                sampled_values[recipe_id] = float("inf")
            else:
                sampled_values[recipe_id] = self._sample_value(
                    recipe_id, features)

        remaining = [recipe_id for recipe_id in candidates
                     if recipe_id not in selected]
        remaining.sort(key=lambda recipe_id: sampled_values[recipe_id],
                       reverse=True)
        selected.extend(remaining[:k - len(selected)])
        return selected, sampled_values

    def select_with_replacement(self, state, candidate_ids, k):
        """Draw a fresh posterior winner from all candidates for each slot."""
        candidates = [str(recipe_id) for recipe_id in candidate_ids]
        if not candidates:
            return []
        features = self._features(state)
        return [
            max(candidates, key=lambda recipe_id: self._sample_value(recipe_id, features))
            for _ in range(k)
        ]

    def update(self, recipe_id, state, reward):
        recipe_id = str(recipe_id)
        if recipe_id not in self.A:
            raise KeyError(f"Unknown recipe_id: {recipe_id}")
        features = self._features(state)
        reward = float(reward)
        if not np.isfinite(reward):
            raise ValueError("router reward must be finite")
        if self.discount < 1:
            # Age all evidence by one completed branch, keeping the ridge prior.
            prior = self.prior_precision * np.eye(len(features))
            for arm in self.recipe_ids:
                self.A[arm] = prior + self.discount * (self.A[arm] - prior)
                self.b[arm] *= self.discount
        self.A[recipe_id] += np.outer(features, features)
        self.b[recipe_id] += reward * features
        self.trials[recipe_id] += 1

    def state_dict(self):
        return {
            "recipe_ids": list(self.recipe_ids),
            "prior_precision": self.prior_precision,
            "posterior_scale": self.posterior_scale,
            "discount": self.discount,
            "state_dim": self.STATE_DIM,
            "A": {key: value.tolist() for key, value in self.A.items()},
            "b": {key: value.tolist() for key, value in self.b.items()},
            "trials": dict(self.trials),
        }

    def load_state_dict(self, state):
        if not isinstance(state, dict):
            return
        saved_ids = tuple(str(x) for x in state.get("recipe_ids", ()))
        if saved_ids and saved_ids != self.recipe_ids:
            raise ValueError(
                "adaptive router recipe ids do not match the checkpoint")
        saved_A = state.get("A", {})
        if float(state.get("discount", 1.0)) != self.discount:
            raise ValueError("router discount does not match checkpoint")
        saved_b = state.get("b", {})
        saved_trials = state.get("trials", {})
        for recipe_id in self.recipe_ids:
            if recipe_id in saved_A:
                self.A[recipe_id] = np.asarray(saved_A[recipe_id], dtype=float)
            if recipe_id in saved_b:
                self.b[recipe_id] = np.asarray(saved_b[recipe_id], dtype=float)
            if recipe_id in saved_trials:
                self.trials[recipe_id] = int(saved_trials[recipe_id])


class RecipeSelectionAdapter:
    """Shared all-recipes/linear-Thompson policy for all three tree frameworks.

    Context is [depth, stagnation, best, mean, std]. One completed recipe
    expansion produces one posterior update, using its own offspring and
    the same pre-expansion parent population as the other recipes.
    """

    def __init__(self, recipe_ids, config=None):
        self.recipe_ids = tuple(recipe_ids)
        self.config = dict(config or {})
        self.enabled = bool(self.config.get("enabled", False))
        self.strategy = self.config.get("strategy", "linear_thompson_sampling")
        self.cost_aware = self.strategy == "token_thompson"
        self.tie_aware = bool(self.config.get("tie_aware", False))
        self.frontier_credit = bool(self.config.get("frontier_credit", False))
        if self.cost_aware and not self.enabled:
            raise ValueError("token_thompson requires adaptive selection")
        if self.strategy not in ("linear_thompson_sampling", "uniform", "fixed_branching", "token_thompson"):
            raise ValueError(f"unknown recipe selection strategy: {self.strategy}")
        self.uniform = self.strategy == "uniform"
        self.fixed_branching = self.strategy == "fixed_branching"
        self.allow_repeated_recipes = bool(self.config.get("allow_repeated_recipes", False))
        if self.fixed_branching and (self.enabled or len(self.recipe_ids) != 1):
            raise ValueError("fixed branching requires one branch type and Thompson disabled")
        if self.uniform and self.enabled:
            raise ValueError("uniform recipe selection requires Thompson sampling to be disabled")
        if self.allow_repeated_recipes and not (self.uniform or self.enabled):
            raise ValueError("repeated recipes require Thompson or uniform selection")
        self.recipe_count = int(self.config.get("recipes_per_expansion", 3))
        if self.recipe_count < 1:
            raise ValueError("recipes_per_expansion must be >= 1")
        if self.uniform and not self.allow_repeated_recipes and self.recipe_count > len(self.recipe_ids):
            raise ValueError("recipes_per_expansion exceeds recipe count without replacement")
        self.best_weight = float(self.config.get("reward_best_weight", 0.8))
        self.mean_weight = float(self.config.get("reward_mean_weight", 0.2))
        if not np.all(np.isfinite([self.best_weight, self.mean_weight])):
            raise ValueError("reward weights must be finite")
        self.router = None
        if self.enabled:
            self.router = ContextualThompsonRouter(
                self.recipe_ids,
                prior_precision=float(self.config.get("prior_precision", 1.0)),
                posterior_scale=float(self.config.get("posterior_scale", 0.5)),
                discount=self.config.get("discount", 1.0))

    @staticmethod
    def statistics(scores):
        values = np.asarray(list(scores), dtype=float)
        if values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError("population must contain finite scores")
        return float(np.max(values)), float(np.mean(values)), float(np.std(values))

    def context(self, depth, stagnation, scores):
        scores = list(scores)
        best, mean, std = self.statistics(scores)
        if self.cost_aware:
            scale = max(abs(best), abs(mean), 1e-9)
            # On negative tour lengths best/scale duplicates the relative gap.
            # Use the fraction tied with the elite as a collapse signal instead.
            feature = (float(np.mean(np.isclose(scores, best, rtol=1e-7, atol=1e-10)))
                       if self.tie_aware else best/scale)
            return [depth/(depth+5), stagnation/(stagnation+2),
                    feature, np.tanh(10*(best-mean)/scale).item(),
                    np.tanh(10*std/scale).item()]
        return [float(depth), float(stagnation), best, mean, std]

    def credit(self, reward, parent_best, tokens, feasible, *, record=None,
               child_best=None, attempted=0, unique_scores=0):
        """Soft cost discount avoids singular gains on low-token branches."""
        if not self.cost_aware:
            return reward
        cost = max(0, tokens) / 10000
        if not feasible:
            return -1.0
        gain = np.tanh(reward / max(0.002 * abs(parent_best), 1e-9))
        if self.frontier_credit and record is not None and np.isfinite(record):
            # Compare against the best score before the branch, not the new record.
            advance = np.tanh(max(0,child_best-record)/max(.002*abs(record),1e-9))
            yield_fraction = min(1,unique_scores/max(1,attempted))
            gain = .65*advance + .25*gain - .10*(1-yield_fraction)
        return float(gain / max(1, cost)**0.5 - 0.1 * cost/(1+cost))

    def reward(self, parent_scores, child_scores):
        parent_best, parent_mean, _ = self.statistics(parent_scores)
        child_best, child_mean, _ = self.statistics(child_scores)
        return (self.best_weight * (child_best - parent_best)
                + self.mean_weight * (child_mean - parent_mean))

    def select(self, state, candidate_ids, k=None):
        candidates = list(candidate_ids)
        count = self.recipe_count if k is None else k
        if self.fixed_branching:
            return candidates * count, {}
        if self.uniform:
            if self.allow_repeated_recipes:
                return random.choices(candidates, k=count), {}
            return random.sample(candidates, k=min(count, len(candidates))), {}
        if not self.enabled:
            return candidates, {}
        if (self.cost_aware and self.tie_aware and state[2] >= 0.8 and
                'preserve' in candidates and len(candidates) > count):
            candidates.remove('preserve')
        if self.allow_repeated_recipes:
            if self.router.discount < 1 and count == 1:
                # Reuse across visits while keeping initial coverage across arms.
                return self.router.select_top_k(state, candidates, 1)
            return self.router.select_with_replacement(state, candidates, count), {}
        return self.router.select_top_k(state, candidates, count)

    def update(self, recipe_id, state, reward):
        if self.enabled:
            self.router.update(recipe_id, state, reward)

    def state_dict(self):
        return {
            "enabled": self.enabled,
            "strategy": self.strategy,
            "tie_aware": self.tie_aware,
            "frontier_credit": self.frontier_credit,
            "discount": self.router.discount if self.router else None,
            "allow_repeated_recipes": self.allow_repeated_recipes,
            "recipes_per_expansion": self.recipe_count,
            "prior_precision": (self.router.prior_precision if self.router else None),
            "posterior_scale": (self.router.posterior_scale if self.router else None),
            "reward_best_weight": self.best_weight,
            "reward_mean_weight": self.mean_weight,
            "router": self.router.state_dict() if self.router else None,
        }

    def load_state_dict(self, state):
        # Accept the envelope already written by the October 7 EoH/PartEvo.
        config = dict(self.config)
        config.update({key: value for key, value in state.items()
                       if key != "router" and value is not None})
        self.__init__(self.recipe_ids, config)
        if self.router is not None:
            self.router.load_state_dict(state.get("router") or {})
