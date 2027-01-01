"""Ordered score and token convergence for one training run."""

import json
import math
from numbers import Real
from pathlib import Path
from threading import RLock


def scalar_score(score):
    if isinstance(score, (list, tuple)):
        if not score or not all(isinstance(value, Real) and math.isfinite(value) for value in score):
            return None
        return math.fsum(score) / len(score)
    return float(score) if isinstance(score, Real) and math.isfinite(score) else None


def reported_tokens(usage):
    if not isinstance(usage, dict):
        return 0
    return int(usage.get("total_tokens") or
               ((usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)))


def plot_convergence(runs, directory, *, require_all=False):
    histories = []
    for label, run in runs:
        path = Path(run) / "sample_best.json"
        records = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
        points = [row for row in records if "cumulative_tokens" in row and "best_score_so_far" in row]
        if points:
            histories.append((label, points))
        elif require_all:
            raise ValueError(f"No sample-order convergence in {path}")
    if not histories:
        return []

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename, field, end_field, xlabel in (
        ("score_tokens.png", "cumulative_tokens", "last_cumulative_tokens", "Reported tokens before sample"),
        ("overall_convergence.png", "sample_order", "last_sample_order", "Sample order"),
    ):
        figure, ax = plt.subplots()
        try:
            for label, points in histories:
                x = [point[field] for point in points]
                y = [point["best_score_so_far"] for point in points]
                end = points[-1].get(end_field, x[-1])
                if end > x[-1]:
                    x.append(end)
                    y.append(y[-1])
                ax.step(x, y, where="post", marker=".", label=label)
            ax.set(xlabel=xlabel, ylabel="Best score so far")
            if field == "sample_order":
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.3)
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
            figure.tight_layout()
            path = directory / filename
            figure.savefig(path, dpi=160)
            paths.append(path)
        finally:
            plt.close(figure)
    return paths


class SampleConvergence:
    def __init__(self, directory):
        self.directory = Path(directory) if directory else None
        self.path = self.directory / "sample_best.json" if self.directory is not None else None
        self._lock = RLock()
        self._pending = {}
        self._records = []
        self.last_sample_order = 0
        self._reserved = 0
        self._tokens = 0
        self._last_prefix = 0
        self.best = None

    def reserve(self):
        with self._lock:
            self._reserved += 1
            return self._reserved

    def record(self, order, tokens, score=None, **details):
        if order is None:
            return
        with self._lock:
            if order <= self.last_sample_order or order in self._pending:
                raise ValueError(f"Sample {order} already recorded")
            self._reserved = max(self._reserved, order)
            self._pending[order] = (int(tokens or 0), scalar_score(score), details)
            improved = False
            while self.last_sample_order + 1 in self._pending:
                self.last_sample_order += 1
                usage, value, record = self._pending.pop(self.last_sample_order)
                self._last_prefix = self._tokens
                if value is not None and (self.best is None or value > self.best):
                    self.best = value
                    self._records.append(dict(record, sample_order=self.last_sample_order,
                                              score=value, best_score_so_far=value,
                                              cumulative_tokens=self._tokens))
                    improved = True
                self._tokens += usage
            if improved:
                self.save()

    def save(self):
        with self._lock:
            if not self._records or self.path is None:
                return
            self.directory.mkdir(parents=True, exist_ok=True)
            rows = [*self._records[:-1], dict(
                self._records[-1], last_sample_order=self.last_sample_order,
                last_cumulative_tokens=self._last_prefix, total_reported_tokens=self._tokens)]
            temporary = self.path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2,
                                            allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(self.path)

    def state_dict(self):
        with self._lock:
            return {"last_sample_order": self.last_sample_order, "total_tokens": self._tokens,
                    "last_cumulative_tokens": self._last_prefix,
                    "records": list(self._records), "pending": dict(self._pending)}

    def restore(self, state):
        with self._lock:
            self.last_sample_order = int(state["last_sample_order"])
            self._pending = {int(key): item for key, item in state.get("pending", {}).items()}
            self._reserved = max(self.last_sample_order, *self._pending) if self._pending else self.last_sample_order
            self._tokens = int(state["total_tokens"])
            self._last_prefix = int(state["last_cumulative_tokens"])
            self._records = list(state["records"])
            self.best = self._records[-1]["best_score_so_far"] if self._records else None
            self.save()

    def finish(self):
        self.save()
        import os
        if os.environ.get('TSP_DEFER_PLOTS') == '1':
            return []
        return plot_convergence([(None, self.directory)], self.directory) if self.directory else []
