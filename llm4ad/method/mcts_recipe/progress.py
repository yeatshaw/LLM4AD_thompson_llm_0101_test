"""Sample-order convergence and optional per-attempt diagnostics for RT runs."""

import json
import os
import time

from ...tools.profiler.sample_convergence import (
    SampleConvergence, plot_convergence as plot_rt_progress, reported_tokens,
)


class RTProgress(SampleConvergence):
    def record(self, order, tokens, score=None, **details):
        with self._lock:
            super().record(order, tokens, score=score, **details)
            if getattr(self, "audit_attempts", False) and order is not None:
                with (self.directory / 'attempts.jsonl').open('a', encoding='utf8') as file:
                    from ...tools.profiler.sample_convergence import scalar_score
                    file.write(json.dumps(dict(sample_order=order, tokens=tokens,
                                               score=scalar_score(score),
                                               recipe=details.get("recipe_id"))) + "\n")

    def __init__(self, directory, *, sample_batch_size=1):
        super().__init__(directory)
        self._sample_batch_size = sample_batch_size

    def record_evaluation(self, sample_order, score, *, token_usage=None, **details):
        self.record(sample_order, reported_tokens(token_usage), score, **details)

    def record_rejection(self, sample_order, token_usage):
        self.record(sample_order, reported_tokens(token_usage))

    def write_sample(self, sample_order, details):
        with self._lock:
            batch_size = self._sample_batch_size
            samples_dir = self.directory / "samples"
            samples_dir.mkdir(parents=True, exist_ok=True)
            if batch_size == 1:
                target = samples_dir / f"sample_{sample_order:06d}.json"
                record = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
            else:
                first = (sample_order - 1) // batch_size * batch_size + 1
                last = first + batch_size - 1
                target = samples_dir / f"sample_{first:06d}~{last:06d}.json"
                batch = json.loads(target.read_text(encoding="utf-8")) if target.exists() else []
                record = next((row for row in batch if row["sample_order"] == sample_order), None)
                if record is None:
                    record = {}
                    batch.append(record)
            record.update(details, sample_order=sample_order)
            payload = record if batch_size == 1 else batch
            temporary = target.with_suffix(".json.tmp")
            try:
                temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                                allow_nan=False), encoding="utf-8")
                for attempt in range(6):
                    try:
                        os.replace(temporary, target)
                        break
                    except OSError as exc:
                        if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 5:
                            raise
                        time.sleep(0.01 * (2 ** attempt))
            finally:
                temporary.unlink(missing_ok=True)
