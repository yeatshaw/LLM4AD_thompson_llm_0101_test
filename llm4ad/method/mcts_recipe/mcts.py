from __future__ import annotations

import math


class RecipeNode:
    """Lightweight in-memory tree node; full populations live on disk."""

    def __init__(self, population_node_id, q, depth=0, parent=None,
                 incoming_recipe_id=None, visits=1, token_usage=None,
                 stagnation_iteration=0, best_score=None, score_mean=None,
                 score_std=None):
        self.population_node_id = int(population_node_id)
        self.parent_population_node_id = (
            parent.population_node_id if parent is not None else None)
        self.depth = int(depth)
        self.Q = float(q)
        self.visits = int(visits)
        self.parent = parent
        self.children = []
        self.expanded_recipe_ids = set()
        self.incoming_recipe_id = incoming_recipe_id
        self.token_usage = dict(token_usage or {})
        self.stagnation_iteration = int(stagnation_iteration or 0)
        self.best_score = float(q if best_score is None else best_score)
        self.score_mean = None if score_mean is None else float(score_mean)
        self.score_std = None if score_std is None else float(score_std)

    def add_child(self, child):
        self.children.append(child)
        self.expanded_recipe_ids.add(child.incoming_recipe_id)


class RecipeMCTS:
    def __init__(self, recipes, exploration_constant=0.1, max_depth=50,
                 depth_balance_weight=0.0, depth_bonus_weight=0.0):
        self.recipes = dict(recipes)
        self.exploration_constant = float(exploration_constant)
        self.max_depth = int(max_depth)
        self.depth_balance_weight = float(depth_balance_weight)
        self.depth_bonus_weight = float(depth_bonus_weight)
        self.root = None
        self.allow_repeated_recipes = False

    def has_pending_recipes(self, expanded_recipe_ids):
        return self.allow_repeated_recipes or len(expanded_recipe_ids) < len(self.recipes)

    @staticmethod
    def _normalize(q, q_min, q_max):
        if q_max <= q_min:
            return 0.0
        return (q - q_min) / (q_max - q_min)

    def uct(self, node, q_min=None, q_max=None):
        if node.parent is None:
            if self.allow_repeated_recipes:
                return self.root_expansion_priority(node.visits)
            return float("inf")
        siblings = node.parent.children
        q_min = min((x.Q for x in siblings), default=node.Q) if q_min is None else q_min
        q_max = max((x.Q for x in siblings), default=node.Q) if q_max is None else q_max
        exploit = self._normalize(node.Q, q_min, q_max)
        explore = self.exploration_constant * math.sqrt(
            math.log(node.parent.visits + 1.0) / max(node.visits, 1))
        return exploit + explore

    def root_expansion_priority(self, visits):
        # The root stays eligible with replacement, so its priority must be finite.
        return self.exploration_constant * math.sqrt(
            math.log(visits + 1.0) / max(visits, 1))

    def depth_selection_adjustment(self, depth, count_at_depth, max_count, deepest):
        """Combine frontier balancing with a bonus scaled by the configured depth limit."""
        depth_scale = max(deepest, 1)
        balance = ((max_count - count_at_depth) / (max_count + 1.0)
                   + 0.25 * depth / depth_scale)
        return (self.depth_balance_weight * balance
                + self.depth_bonus_weight * (depth / max(self.max_depth, 1)))

    def _expandable_nodes(self):
        """Return all frontier nodes that can still expand a recipe."""
        if self.root is None:
            return []
        result = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            if node.depth >= self.max_depth:
                continue
            if self.has_pending_recipes(node.expanded_recipe_ids):
                result.append(node)
            stack.extend(node.children)
        return result

    def select(self):
        """Select an expandable node using UCT plus depth balancing.

        UCT remains the main value signal. The optional balance term compares
        frontier coverage across depths, so a heavily explored depth does not
        monopolize selection when another depth has fewer visits.
        """
        candidates = self._expandable_nodes()
        if not candidates:
            return self.root
        if self.depth_balance_weight == self.depth_bonus_weight == 0.0 and not self.allow_repeated_recipes:
            # Preserve the original root-to-leaf UCT behavior by default.
            node = self.root
            while node.children and node.depth < self.max_depth:
                if self.has_pending_recipes(node.expanded_recipe_ids):
                    return node
                node = max(node.children, key=self.uct)
            return node

        # ``visits`` cannot be used for this balance term in this tree design:
        # an expandable node has visits=1, and after expansion it becomes
        # non-expandable with visits=len(recipes)+1. Count generated nodes at
        # each depth instead, including nodes that have already been expanded.
        depth_counts = {}
        stack = [self.root]
        while stack:
            item = stack.pop()
            depth_counts[item.depth] = depth_counts.get(item.depth, 0) + 1
            stack.extend(item.children)
        max_count = max(depth_counts.values())
        deepest_frontier = max(item.depth for item in candidates)
        adjustment = {
            depth: self.depth_selection_adjustment(
                depth, depth_counts[depth], max_count, deepest_frontier)
            for depth in {item.depth for item in candidates}
        }
        return max(
            candidates,
            key=lambda item: self.uct(item) + adjustment[item.depth],
        )

    def backpropagate(self, node):
        child = node
        while child.parent is not None:
            # Count the selected node as well as every ancestor. Without this
            # increment, all non-root nodes remain at visits=1 forever.
            child.visits += 1
            parent = child.parent
            parent.Q = max(parent.Q, child.Q)
            parent.visits += 1
            child = parent
