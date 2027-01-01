from __future__ import annotations

import json
import math
import os
import re
import tempfile
import threading
import time
import warnings

from .tree_index import DiskTreeIndex
from ..mcts_recipe.disk_json import PendingJsonBatch, iter_json_nodes


class RecipeStore:
    """Batch persistence for population snapshots and MCTS checkpoints."""

    def __init__(self, directory, batch_size=100, *, track_best_population=False):
        self.directory = os.path.abspath(directory)
        self.batch_size = int(batch_size)
        self._track_best_population = track_best_population
        self._best_population = None
        self.buffer = []
        self._lock = threading.RLock()
        self._tree_index = DiskTreeIndex(self.directory)
        self._pending_batch = PendingJsonBatch(self.directory)
        # This is a persistence-record counter, not a population node id.
        # It keeps the filename format population_nodes_000001~000010.json
        # while allowing real node ids to have gaps.
        self.next_file_start = 1
        os.makedirs(self.directory, exist_ok=True)
        self.buffer = [int(record["population_node_id"]) for record in self._pending_batch.records()]
        for name in os.listdir(self.directory):
            old_format = re.match(
                r"^population_nodes_(\d+)~(\d+)\.json$", name)
            new_format = re.match(
                r"^population_nodes_batch_\d+_(\d+)~(\d+)\.json$", name)
            match = old_format or new_format
            if match:
                self.next_file_start = max(
                    self.next_file_start, int(match.group(2)) + 1)

    def has_population_nodes(self):
        """Return whether this directory already contains node snapshots."""
        with self._lock:
            if self.buffer:
                return True
            return any(
                name.startswith("population_nodes_")
                and name.endswith(".json")
                for name in os.listdir(self.directory)
            )

    @staticmethod
    def _algorithm_record(individual):
        return {
            "parent_sample_orders": list(getattr(individual, "_eoh_parent_ids", ())),
            "score": getattr(individual, "score", None),
            **({"instance_scores": individual.instance_scores}
               if hasattr(individual, "instance_scores") else {}),
            "thought": getattr(individual, "algorithm", ""),
            "suggestion": getattr(individual, "_eoh_generation_suggestion", None),
            "experience": getattr(individual, "_eoh_experience", None),
            "operator": getattr(individual, "operator", None),
            "evaluate_time": getattr(individual, "evaluate_time", None),
            "sample_time": getattr(individual, "sample_time", None),
            "token_usage": getattr(individual, "_recipe_token_usage", None),
            "sample_order": getattr(individual, "_recipe_sample_order", None),
            "code": (individual.to_code_without_docstring()
                     if hasattr(individual, "to_code_without_docstring")
                     else str(individual)),
            "recipe_id": getattr(individual, "_recipe_id", None),
        }

    def add(self, node_id, parent_id, depth, recipe_id, generation, population,
            experiences=None, token_usage=None, extra=None):
        record = {
            "population_node_id": node_id,
            "parent_population_node_id": parent_id,
            "depth": depth,
            "incoming_recipe_id": recipe_id,
            "generation": generation,
            "population_size": len(population.individuals),
            "best_score": max((x.score for x in population.individuals), default=float("-inf")),
            "token_usage": token_usage,
            "algorithms": [self._algorithm_record(x) for x in population.individuals],
            "experiences": list(experiences or []),
        }
        if extra:
            record.update(extra)
        # Parallel recipe branches enter here independently. The lock makes
        # the count-and-flush operation atomic: exactly batch_size completed
        # node records are written together.
        with self._lock:
            self._pending_batch.append(record)
            self.buffer.append(int(record["population_node_id"]))
            if self._track_best_population and self._consider_population(record):
                self._write_best_population()
            if len(self.buffer) >= self.batch_size:
                return self._flush_locked()
            return None

    @staticmethod
    def _population_fitness(record):
        rows = [item.get("instance_scores") for item in record["algorithms"]]
        if not rows or not all(rows) or any(len(row) != len(rows[0]) for row in rows):
            return None
        best_instance_scores = [max(scores) for scores in zip(*rows)]
        if not all(map(math.isfinite, best_instance_scores)):
            return None
        return math.fsum(best_instance_scores) / len(best_instance_scores), best_instance_scores

    def _consider_population(self, record):
        fitness = self._population_fitness(record)
        if fitness is None:
            return False
        score, best_instance_scores = fitness
        node_id = int(record["population_node_id"])
        best = self._best_population
        if best is not None and (score, -node_id) <= (
                best["population_score"], -int(best["population_node_id"])):
            return False
        self._best_population = dict(record, population_score=score,
                                     best_instance_scores=best_instance_scores)
        return True

    def _write_best_population(self):
        path = os.path.join(self.directory, "best_population.json")
        self.write_checkpoint(path, self._best_population)

    def restore_best_population(self, next_node_id):
        """Recover the checkpoint's best population and the highest persisted node ID."""
        with self._lock:
            self._best_population = None
            newest_id = max(self.buffer, default=0)
            with os.scandir(self.directory) as entries:
                for entry in entries:
                    if entry.name.startswith("population_nodes_") and entry.name.endswith(".json"):
                        for record in iter_json_nodes(entry.path):
                            node_id = int(record["population_node_id"])
                            newest_id = max(newest_id, node_id)
                            if self._track_best_population and node_id < next_node_id:
                                self._consider_population(record)
            if self._best_population is not None:
                self._write_best_population()
            return newest_id

    def flush(self):
        with self._lock:
            return self._flush_locked()

    def _flush_locked(self):
        if not self.buffer:
            return None
        start = self.next_file_start
        end = start + len(self.buffer) - 1
        path = os.path.join(self.directory, f"population_nodes_{start:06d}~{end:06d}.json")
        self._pending_batch.export(path)
        self._pending_batch.clear()
        self.next_file_start = end + 1
        self.buffer = []
        return path

    def load_node(self, node_id):
        node_id = int(node_id)
        with self._lock:
            for record in self._pending_batch.records():
                if int(record["population_node_id"]) == node_id:
                    return record
            with os.scandir(self.directory) as entries:
                for entry in entries:
                    if not entry.name.startswith("population_nodes_") or not entry.name.endswith(".json"):
                        continue
                    for record in iter_json_nodes(entry.path):
                        if int(record["population_node_id"]) == node_id:
                            return record
        raise KeyError(f"Node {node_id} is not persisted")

    @property
    def tree_state_path(self):
        return os.path.join(self.directory, "tree_state.json")

    def load_tree_state(self):
        """Load the small disk-backed MCTS index.

        The index contains only search metadata. Population and algorithm
        records remain in the node snapshot files and are loaded on demand.
        """
        return self._tree_index.load("population_node_id")

    def write_tree_state(self, root_id, nodes):
        self._tree_index.write(
            root_id, nodes, node_id_field="population_node_id")

    def load_sample_records(self, sample_orders):
        wanted = {int(value) for value in sample_orders if value is not None}
        found = {}
        def inspect(records):
            for node in records:
                for item in node.get("algorithms", []):
                    key = item.get('sample_order')
                    if key is not None and int(key) in wanted:
                        found[int(key)] = item
                if len(found) == len(wanted):
                    break
        if not wanted:
            return found
        with self._lock:
            inspect(self._pending_batch.records())
            with os.scandir(self.directory) as entries:
                for entry in entries:
                    if len(found) == len(wanted):
                        break
                    if entry.name.startswith('population_nodes_') and entry.name.endswith('.json'):
                        inspect(iter_json_nodes(entry.path))
        return found

    def write_checkpoint(self, path, state):
        fd, tmp = tempfile.mkstemp(prefix=".checkpoint_", dir=os.path.dirname(path) or ".")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def write_population_convergence(self):
        """Aggregate completed population snapshots by their branch generation."""
        if not self._track_best_population:
            return None
        generation_best = {}
        for entry in os.scandir(self.directory):
            if not entry.name.startswith("population_nodes_") or not entry.name.endswith(".json"):
                continue
            for node in iter_json_nodes(entry.path):
                generation = node.get("generation")
                fitness = self._population_fitness(node)
                if generation is not None and fitness is not None:
                    score, _ = fitness
                    generation_best[generation] = max(generation_best.get(generation, score), score)
        if not generation_best:
            return None

        records = []
        best = -math.inf
        for generation, score in sorted(generation_best.items()):
            best = max(best, score)
            records.append({
                "generation": generation,
                "best_population_score_in_generation": score,
                "best_population_score_so_far": best,
            })
        axes = dict(x_axis="generation", y_axis="best_population_score_so_far")
        return self.write_convergence_plot(
            records, **axes, plot_path=os.path.join(self.directory, "population_convergence.png"))

    def write_convergence_plot(self, records, x_axis, y_axis, *, plot_path):
        points = []
        count = len(records) if hasattr(records, '__len__') else 0
        stride = max(1, (count + 1999) // 2000)
        for index, record in enumerate(records):
            if index % stride and index != count - 1:
                continue
            if not isinstance(record, dict):
                continue
            x_value = record.get(x_axis)
            y_value = record.get(y_axis, record.get("best_score"))
            if x_value is None or y_value is None:
                continue
            try:
                points.append((int(x_value), float(y_value)))
            except (TypeError, ValueError):
                continue
        if not points:
            return None
        points.sort(key=lambda item: item[0])

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator

        x_values = [item[0] for item in points]
        y_values = [item[1] for item in points]
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        ax.step(x_values, y_values, where="post", linewidth=1.8)
        ax.scatter([x_values[-1]], [y_values[-1]], s=26, zorder=3)
        ax.set(xlabel="Generation", ylabel="Best population score so far",
               title="Population convergence")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, alpha=0.28)
        if len(x_values) == 1:
            ax.set_xlim(x_values[0] - 1, x_values[0] + 1)
        fig.tight_layout()
        fd, tmp = tempfile.mkstemp(prefix=".convergence_",
                                  suffix=".png", dir=self.directory)
        os.close(fd)
        try:
            fig.savefig(tmp, dpi=200)
            os.replace(tmp, plot_path)
        finally:
            plt.close(fig)
            if os.path.exists(tmp):
                os.remove(tmp)
        return plot_path

    @property
    def token_usage_path(self):
        return os.path.join(self.directory, "token_usage_total.json")

    def write_token_usage(self, usage):
        """Persist statistics without stopping search on Windows file locks.

        Keep the previous complete JSON if a reader temporarily prevents
        replacement. The caller retains cumulative totals in memory, so the
        next write (including finalization) includes the deferred counts.
        """
        with self._lock:
            fd, tmp = tempfile.mkstemp(prefix=".token_usage_", dir=self.directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(dict(usage or {}), f, ensure_ascii=False, indent=2)
                for attempt in range(6):
                    try:
                        os.replace(tmp, self.token_usage_path)
                        return True
                    except PermissionError as exc:
                        if getattr(exc, "winerror", None) not in (5, 32, 33):
                            raise
                        if attempt == 5:
                            warnings.warn(
                                f"Token statistics write deferred: {self.token_usage_path}: {exc}. "
                                "Cumulative totals remain in memory; the next write will retry.",
                                RuntimeWarning)
                            return False
                        time.sleep(0.05 * 2 ** attempt)
            finally:
                try:
                    os.remove(tmp)
                except FileNotFoundError:
                    pass
                except PermissionError:
                    # A scanner can briefly hold the temporary file too.
                    pass

    @property
    def elite_pool_path(self):
        return os.path.join(self.directory, "global_elite_pool.json")

    def load_elite_pool_records(self):
        try:
            with open(self.elite_pool_path, encoding="utf-8") as f:
                payload = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return []
        if isinstance(payload, dict):
            records = payload.get("algorithms", [])
        elif isinstance(payload, list):
            records = payload
        else:
            records = []
        return records if isinstance(records, list) else []

    def write_elite_pool(self, individuals, elite_pool_size):
        """Atomically replace the optional global elite algorithm pool."""
        payload = {
            "elite_pool_size": int(elite_pool_size),
            "population_size": len(individuals),
            "algorithms": [self._algorithm_record(x) for x in individuals],
        }
        fd, tmp = tempfile.mkstemp(prefix=".global_elite_pool_", dir=self.directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.elite_pool_path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
