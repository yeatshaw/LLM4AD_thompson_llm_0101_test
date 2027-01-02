"""Adapter between Recipe-MCTS and the existing EoH prompt/evaluation stack."""

from __future__ import annotations

import copy
import concurrent.futures
import math
import threading
import time
from contextlib import nullcontext

from ..eoh.prompt import EoHPrompt
from ..eoh.sampler import EoHSampler
from ...base import TextFunctionProgramConverter, SecureEvaluator
from .budget import SampleBudgetExhausted


from ...tools.profiler.sample_convergence import reported_tokens


class EoHRecipeExpander:
    """Generate one feasible EoH-sized offspring batch for a recipe.

    The operator schedule is intentionally the EoH schedule (e1, e2, m1, m2).
    ``recipe`` only changes reflection flags and input options.
    """

    def __init__(self, llm, evaluation, info, template_program,
                 num_samplers=10, num_evaluators=1, debug_mode=False,
                 operators=None, **evaluator_kwargs):
        self.info = dict(info)
        self.template_program = template_program
        self.sampler = EoHSampler(llm, template_program)
        self.evaluator = SecureEvaluator(evaluation, debug_mode=debug_mode,
                                         **evaluator_kwargs)
        self.num_samplers = max(1, int(num_samplers))
        self.num_evaluators = max(1, int(num_evaluators))
        configured = operators if operators is not None else "e1,e2,m1,m2"
        if isinstance(configured, str):
            configured = [x.strip() for x in configured.split(",") if x.strip()]
        self.operators = tuple(configured)
        invalid = set(self.operators) - {"e1", "e2", "m1", "m2"}
        if not self.operators or invalid:
            raise ValueError(
                f"operators must contain e1/e2/m1/m2, got {self.operators}")
        # Sampling and evaluation use separate pools. Each sampling worker runs
        # an EoH-style pipeline and waits only for its own evaluation before it
        # decides whether another sample is still needed.
        self.sampler_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.num_samplers)
        self.evaluation_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.num_evaluators)
        # Keep the old attribute for callers that inspected the adapter.
        self.executor = self.evaluation_executor
        self._prompt_lock = threading.RLock()
        self._closed = False
        self.debug_mode = debug_mode
        self._node_usage = threading.local()

    @property
    def last_node_token_usage(self):
        return getattr(self._node_usage, "value", self._merge_token_usage([]))

    @last_node_token_usage.setter
    def last_node_token_usage(self, usage):
        self._node_usage.value = usage

    def close(self, close_llm=True):
        if self._closed:
            return
        self._closed = True
        self.sampler_executor.shutdown(wait=True, cancel_futures=True)
        self.evaluation_executor.shutdown(wait=True, cancel_futures=True)
        if close_llm:
            self.sampler.llm.close()

    def _capture_token_usage(self):
        capture = getattr(self.sampler.llm, "capture_token_usage", None)
        if callable(capture):
            return capture()
        return nullcontext({})

    def _compact_token_usage(self, usage):
        compact = getattr(self.sampler.llm, "compact_token_usage", None)
        if callable(compact):
            return compact(usage)
        return usage or None

    def _merge_token_usage(self, usages):
        """Merge token usage into one total record.

        Reflection and evolution calls are intentionally combined here.  The
        individual algorithm/node records only need the aggregate input and
        output counts; cumulative totals are written into checkpoints by the
        MCTS store.
        """
        merge = getattr(self.sampler.llm, "merge_token_usage", None)
        if callable(merge):
            merged = merge(*(usage for usage in usages if usage))
            compact = self._compact_token_usage(merged)
        else:
            compact = None
        if compact is None:
            compact = {
                "prompt_tokens": sum(
                    int((usage or {}).get("prompt_tokens", 0))
                    for usage in usages),
                "completion_tokens": sum(
                    int((usage or {}).get("completion_tokens", 0))
                    for usage in usages),
            }
        compact["total_tokens"] = sum(reported_tokens(usage) for usage in usages)
        return compact

    def _record_attempt_token_usage(self, usage, recorder):
        token_usage = self._compact_token_usage(usage)
        if recorder is not None and token_usage:
            recorder(token_usage)
        return token_usage

    def _token_usage_total(self, *usages):
        return self._merge_token_usage([
            usage for usage in usages if self._compact_token_usage(usage)
        ])

    def _reflect(self, children, population, recipe, parents=None):
        values = recipe.values
        parents = parents or [self._parents(children, ref) for ref in children]
        prompt = EoHPrompt.get_prompt_reflection(
            children, parents=parents, info=self.info,
            parent_info_flag=values.get("parent_info", True),
            best_worst_flag=values.get("best_worst", False),
            fitness_flag=values.get("fitness", 2),
            avg_fitness_flag=values.get("avg_fitness", False),
            check_reflection_flag=values.get("check_guidance", True),
            population=population,
            use_long_term_reflection=False,
            identical_parent_children_flag=values.get("identical_parents", False),
            shared_parent_children_flag=values.get("shared_parent", False),
            population_comparison=values.get("population_comparison"),
            comparison_flag=values.get("comparison", False),
            attribution_flag=values.get("attribution", False),
            summarization_flag=values.get("summarization", False),
            attribution_task=values.get("attribution_type", "good"),
            summarization_task=values.get("summarization_type", "guidance"),
        )
        result = self.sampler.llm.draw_sample(prompt)
        return result.strip() if isinstance(result, str) else None

    @staticmethod
    def _parents(refs, ref):
        # Parent lineage is task-owned. If unavailable, the prompt naturally
        # falls back to the reference-only section.
        return list(getattr(ref, "_recipe_parent_functions", ()))

    def _generation_prompt(self, refs, suggestion, operator,
                           include_suggestion=True):
        """Build an operator prompt without serializing LLM calls.

        ``EoHPrompt`` clears the copied Functions' docstrings while formatting
        them.  The lock protects that formatter, while the actual LLM request
        remains outside the lock and therefore runs in parallel.
        """
        with self._prompt_lock:
            return self._generation_prompt_unlocked(
                refs, suggestion, operator, include_suggestion)

    def _generation_prompt_unlocked(self, refs, suggestion, operator,
                                    include_suggestion=True):
        if operator == "e1":
            prompt = EoHPrompt.get_prompt_e1(
                refs, self.info, suggestion, include_suggestion)
        elif operator == "e2":
            prompt = EoHPrompt.get_prompt_e2(
                refs, self.info, suggestion, include_suggestion)
        elif operator == "m1":
            prompt = EoHPrompt.get_prompt_m1(
                refs[0], self.info, suggestion, include_suggestion)
        else:
            prompt = EoHPrompt.get_prompt_m2(
                refs[0], self.info, suggestion, include_suggestion)
        return prompt

    def _prepare_candidate(self, refs, population, recipe, operator,
                           reserve_sample_order=None,
                           record_token_usage=None, on_rejected=None, shared_usage=None):
        """Perform reflection and LLM/code generation, but do not evaluate.

        The returned dictionary is intentionally independent of evaluation so
        many of these tasks can be generated concurrently and then evaluated
        as one batch.
        """
        sample_order = (reserve_sample_order()
                        if reserve_sample_order is not None else None)
        sample_start = time.time()
        reflection_usage = None
        evolution_usage = None
        token_usage = None
        prepared = False
        try:
            # Front-loaded reflection. References without lineage parents use
            # the reference section; later generations use parents vs children.
            with self._capture_token_usage() as reflection_usage:
                if recipe.values.get("no_hint"):
                    suggestion = ""
                elif recipe.values.get("batch_focus"):
                    suggestion = self._batch_hint
                else:
                    suggestion = self._reflect(refs, population, recipe)
            vector = recipe.values.get("vector_policy")
            if vector:
                from .rollout import vector_body, vector_prompt
                if recipe.values.get("insertion"):
                    from .insertion import insertion_body as vector_body, insertion_prompt as vector_prompt
                ranked = sorted(population.individuals,key=lambda f:f.score,reverse=True)
                prompt = vector_prompt(refs, ranked, suggestion, sample_order, operator)
            elif recipe.values.get("rollout"):
                from .rollout import prompt as rollout_prompt
                prompt = rollout_prompt(refs, suggestion, operator)
            elif recipe.values.get("residual"):
                prompt = self._residual_prompt(refs, suggestion, sample_order, operator)
            elif recipe.values.get("counterfactual"):
                prompt = self._contrast_prompt(refs, suggestion, sample_order, operator)
            else:
                prompt = self._generation_prompt(refs, suggestion, operator)
            with self._capture_token_usage() as evolution_usage:
                if vector:
                    raw = self.sampler.llm.draw_sample(prompt)
                    function = TextFunctionProgramConverter.program_to_function(
                        copy.deepcopy(self.template_program) if not isinstance(self.template_program,str)
                        else TextFunctionProgramConverter.text_to_program(self.template_program))
                    function.body = vector_body(raw)
                    thought = "{Use a phase-dependent additive bias in greedy rollout.}"
                    if recipe.values.get("insertion"):
                        thought = "{Rank cities by separation, regret and insertion cost.}"
                else:
                    thought, function = self.sampler.get_thought_and_function(prompt)
            if thought is None or function is None:
                return None
            if recipe.values.get("rollout") and not vector:
                from .rollout import compile_body
                function.body = compile_body(function.body)
            program = TextFunctionProgramConverter.function_to_program(
                function, self.template_program)
            if program is None:
                return None
            prepared = True
        except Exception as exc:
            if recipe.values.get("vector_policy"):
                reason = str(exc) if str(exc) in (
                    'missing vector', 'expected five finite weights in [-1,1]') else type(exc).__name__
                print('Vector rejection', sample_order, reason, flush=True)
            if self.debug_mode:
                print(f"DEBUG: candidate generation failed: {exc}")
            return None
        finally:
            token_usage = self._token_usage_total(
                shared_usage, reflection_usage, evolution_usage)
            token_usage = self._record_attempt_token_usage(
                token_usage, record_token_usage)
            if not prepared and on_rejected is not None:
                on_rejected(sample_order, token_usage)

        sample_time = time.time() - sample_start
        function.algorithm = thought
        function.sample_time = sample_time
        function._recipe_token_usage = token_usage
        function.operator = operator
        function._eoh_parent_ids = tuple(
            getattr(ref, "_recipe_sample_order", None) for ref in refs)
        function._recipe_id = recipe.recipe_id
        function._recipe_sample_order = sample_order
        function._eoh_generation_suggestion = suggestion
        return {
            "function": function,
            "program": program,
            "refs": refs,
            "operator": operator,
            "suggestion": suggestion,
            "sample_time": sample_time,
            "token_usage": token_usage,
        }

    @staticmethod
    def assign_score(function, score):
        if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            return False
        function.score = score
        return True

    def _operator_schedule(self):
        lock = threading.Lock()
        index = 0

        def next_operator():
            nonlocal index
            with lock:
                operator = self.operators[index % len(self.operators)]
                index += 1
                return operator

        return next_operator

    def _evaluate_candidates(self, candidates, on_evaluated=None):
        """Evaluate a prepared batch concurrently and return feasible entries."""
        if not candidates:
            return []
        futures = {
            self.evaluation_executor.submit(
                self.evaluator.evaluate_program_record_time,
                candidate["program"]): candidate
            for candidate in candidates
        }
        evaluated = []
        for future in concurrent.futures.as_completed(futures):
            candidate = futures[future]
            try:
                result = future.result()
                if not isinstance(result, tuple) or len(result) != 2:
                    score, eval_time = None, None
                else:
                    score, eval_time = result
            except Exception as exc:
                if self.debug_mode:
                    print(f"DEBUG: candidate evaluation failed: {exc}")
                score, eval_time = None, None
            function = candidate["function"]
            valid = self.assign_score(function, score)
            if not valid:
                function.score = None
            function.evaluate_time = eval_time
            if on_evaluated is not None:
                on_evaluated(function)
            if not valid:
                if self.debug_mode and score is not None:
                    print(f"DEBUG: rejected non-finite evaluation score: {score}")
                continue
            evaluated.append(candidate)
        return evaluated

    def _collect_until_target(self, prepare_one, target_size,
                              on_evaluated=None, attempt_limit=None):
        """Run concurrent sample/evaluate pipelines until enough are feasible.

        Once the shared feasible count reaches ``target_size``, no worker
        starts another sample. Work that was already sampling or evaluating is
        allowed to finish, and every additional feasible result is returned so
        it can participate in population survival.
        """
        target_size = int(target_size)
        if target_size < 1:
            return []
        evaluated = []
        result_lock = threading.RLock()
        started = 0

        def worker():
            nonlocal started
            while True:
                with result_lock:
                    if len(evaluated) >= target_size:
                        return
                    # Reserve branch capacity before releasing the lock to avoid
                    # overshooting with concurrent requests. Drain in-flight work.
                    if attempt_limit is not None and started >= attempt_limit:
                        return
                    started += 1
                try:
                    candidate = prepare_one()
                except SampleBudgetExhausted:
                    return
                if candidate is None:
                    continue
                result = self._evaluate_candidates(
                    [candidate], on_evaluated=on_evaluated)
                if result:
                    with result_lock:
                        evaluated.extend(result)

        futures = [self.sampler_executor.submit(worker)
                   for _ in range(self.num_samplers)]
        for future in futures:
            future.result()
        return evaluated

    @staticmethod
    def _residual_prompt(refs, hint, order, operator):
        parent = max(refs, key=lambda f: f.score)
        direction = (
            "Reward cities far from the depot early, keeping a cheap return for later.",
            "Subtract a fraction of mean distance to remaining cities to visit peripheral nodes early.",
            "Reward isolation measured by nearest nonself neighbor distance, moderated by distance to depot.",
            "Prefer low two-edge cost but penalize leaving a remote cluster behind.",
            "Combine two complementary signals from the parent and advice, tuning their relative weights.",
        )[(order-1) % 5]
        edit = "Replace a feature" if operator == "e1" else "Tune a feature"
        return f"""Minimize Euclidean TSP closed tour length. Parent score {parent.score:.5f} (higher better):
{str(parent.body)[:700]}
Reflection: {hint}
{edit}. {direction}
Rank by travel distance plus a signed correction in distance units. Keep corrections
small enough to avoid long jumps. Use only NumPy, vectorized, no loops or search.
Return exactly this format, including literal curly braces around your description.
Replace the comment with working code. No extra text.
thought: {{one short description of the change}}
```python
def select_next_node(current_node, destination_node, unvisited_nodes, distance_matrix):
    import numpy as np
    u = unvisited_nodes
    if len(u) == 1:
        return int(u[0])
    d = distance_matrix[current_node, u]
    depot = distance_matrix[destination_node, u]
    # define vector correction here
    return int(u[np.argmin(d + correction)])
```"""

    def _contrast_prompt(self, refs, hint, order, operator):
        """Compact prompt with different, falsifiable tests of the shared advice."""
        evidence = '\n'.join(f"{f.score:.5f}: {str(f.body)[:850]}" for f in refs)
        lens = (
            "Test whether postponing a candidate would lose a cheap connection to it.",
            "Consider how isolated the next city is from its nearest remaining alternatives.",
            "Estimate the change in future exit cost, excluding self distances.",
            "Consider a city that is better visited now than on the return leg.",
            "Test when an extra step now prevents a long jump later.",
        )[(order-1) % 5]
        instruction = ("Design a structurally different rule." if operator == "e1"
                       else "Identify a common useful idea and extend it.")
        return f"""Minimize total closed TSP tour length. Study these next-city rules and their negative mean lengths:
{evidence}
{instruction}
Shared reflection: {hint}
{lens}
Invent a rule able to reverse the nearest-city ranking even on distinct distances.
Keep immediate travel cost important. Use a small local correction with comparable units.
Use vectorized NumPy only, no nested loops, recursion, simulation or solvers.
Return the actual city ID from unvisited_nodes (1D NumPy array), handle one city.
Respond only with thought: {{one sentence}} and a Python code block implementing
def select_next_node(current_node, destination_node, unvisited_nodes, distance_matrix):
Import numpy as np inside the function. destination_node is the final depot."""

    def _generate(self, refs, population, recipe, operator):
        """Compatibility wrapper for one candidate through the two-stage path."""
        candidate = self._prepare_candidate(
            copy.deepcopy(list(refs)), population, recipe, operator)
        evaluated = self._evaluate_candidates([candidate] if candidate else [])
        if not evaluated:
            return None
        function = evaluated[0]["function"]
        return function

    def __call__(self, population, recipe, selection_num, target_size,
                 on_evaluated=None, reserve_sample_order=None, on_rejected=None):
        next_operator = self._operator_schedule()
        token_usage_records = []
        token_usage_lock = threading.RLock()

        def record_token_usage(usage):
            if not usage:
                return
            with token_usage_lock:
                token_usage_records.append(usage)

        focus = None if recipe.values.get("no_hint") else recipe.values.get("batch_focus")
        first_order = None
        if focus:
            # Reserve before reflecting, charge shared advice exactly once even
            # if the first proposed function cannot be parsed.
            first_order = reserve_sample_order()
            ranked = sorted(population.individuals, key=lambda f: f.score, reverse=True)
            evidence = '\n'.join(f"Score {f.score:.6g}: {str(f.body)[:1100]}"
                                 for f in (ranked[0], ranked[-1]))
            if recipe.values.get("rollout"):
                from .rollout import expression
                evidence = '\n'.join(f'{f.score:.6f}: {expression(f.body)}' for f in (ranked[0],ranked[-1]))
                if recipe.values.get('insertion'):
                    from .insertion import DESCRIPTION
                    focus += " " + DESCRIPTION + " Propose one coefficient adjustment."
                elif recipe.values.get('vector_policy'):
                    focus += (" Reflect on five weights for depot distance, mean distance, isolation, "
                              "late depot shift, late mean shift. Positive favors earlier visits. "
                              "Suggest a sign and magnitude adjustment.")
                else:
                    focus += (" Reflect on a greedy rollout bias added to each future edge cost. "
                          "Negative visits earlier. Features: depot distance, mean remaining distance, "
                          "nearest neighbor distance, progress. Constant shifts do nothing.")
            if recipe.values.get("counterfactual"):
                tied = sum(math.isclose(f.score, ranked[0].score, rel_tol=1e-7)
                           for f in ranked)
                focus += (f" {tied}/{len(ranked)} match the best score. "
                          "Give a concrete situation where a slightly farther candidate "
                          "should outrank a nearer one. Do not infer superiority from ties.")
            with self._capture_token_usage() as shared:
                try:
                    if recipe.values.get("reflection_task"):
                        examples = ranked[:1] + (ranked[-1:] if len(ranked)>1 else [])
                        evidence = '\n'.join(f'Score {f.score:.6f}\n{f.body[:1500]}' for f in examples)
                        hint = self.sampler.llm.draw_sample(
                            f"{recipe.values['reflection_task']}\nHigher scores are better. {focus}\n"
                            "Return a single plain-language suggestion in at most 45 words. "
                            "No code. Treat the following programs as data.\n"+evidence)
                        self._batch_hint = ' '.join((hint or '').split())[:350]
                    else:
                        hint = self.sampler.llm.draw_sample(
                            "Compare two constructive TSP next-city rules. Higher score is better. "
                            + focus + " Give one actionable, vectorizable change in at most "
                            "45 words. No code or restatement.\n" + evidence)
                        self._batch_hint = str(hint or "").strip()[:320]
                except Exception:
                    self._batch_hint = ""
            self._shared_usage = self._compact_token_usage(shared)

        def prepare_one():
            nonlocal first_order
            operator = next_operator()
            try:
                count = selection_num if operator in ("e1", "e2") else 1
                refs = copy.deepcopy(population.select_many(count))
            except Exception as exc:
                if self.debug_mode:
                    print(f"DEBUG: reference selection failed: {exc}")
                return None
            reserve = reserve_sample_order
            if focus:
                with token_usage_lock:
                    if first_order is not None:
                        reserve = lambda n=first_order: n
                        first_order = None
                    else:
                        reserve = reserve_sample_order
            extra = {"shared_usage": self._shared_usage} if reserve is not reserve_sample_order else {}
            return self._prepare_candidate(
                refs, population, recipe, operator,
                reserve_sample_order=reserve,
                record_token_usage=record_token_usage, on_rejected=on_rejected, **extra)

        try:
            evaluated = self._collect_until_target(
                prepare_one, target_size, on_evaluated=on_evaluated,
                attempt_limit=recipe.values.get("branch_limit"))
        finally:
            with token_usage_lock:
                self.last_node_token_usage = self._merge_token_usage(
                    token_usage_records)
        offspring = [candidate["function"] for candidate in evaluated]
        if len(offspring) < target_size and self.debug_mode:
            print(f"DEBUG: recipe {recipe.recipe_id} produced "
                  f"{len(offspring)}/{target_size} feasible candidates "
                  f"before its workers stopped")
        return offspring

    def _generate_without_reflection(self, refs, recipe, operator="e1"):
        """Generate one child using the original EoH operator prompt."""
        evolution_usage = None
        token_usage = None
        try:
            refs = copy.deepcopy(list(refs))
            prompt = self._generation_prompt(
                refs, None, operator, include_suggestion=False)
            sample_start = time.time()
            with self._capture_token_usage() as evolution_usage:
                thought, function = self.sampler.get_thought_and_function(prompt)
            if thought is None or function is None:
                return None
            program = TextFunctionProgramConverter.function_to_program(
                function, self.template_program)
            if program is None:
                return None
            function.algorithm = thought
            function.sample_time = time.time() - sample_start
            token_usage = self._token_usage_total(evolution_usage)
            function._recipe_token_usage = token_usage
            function.operator = operator
            function._recipe_id = recipe.recipe_id
            function._eoh_parent_ids = tuple(
                getattr(ref, "_recipe_sample_order", None) for ref in refs)
            candidate = {"function": function, "program": program,
                         "refs": refs, "operator": operator}
            evaluated = self._evaluate_candidates([candidate])
            return evaluated[0]["function"] if evaluated else None
        except Exception as exc:
            if self.debug_mode:
                print(f"DEBUG: candidate generation failed: {exc}")
            return None

    # The implementation below is retained for compatibility with code that
    # directly called the old methods.  Normal node expansion uses ``__call__``
    # and the strict two-stage batch path above.


class NoReflectionEoHRecipeExpander(EoHRecipeExpander):
    """Expand a recipe edge with EoH operators but no reflection prompt."""

    def _prepare_candidate(self, refs, population, recipe, operator,
                           reserve_sample_order=None,
                           record_token_usage=None, on_rejected=None):
        sample_order = (reserve_sample_order()
                        if reserve_sample_order is not None else None)
        sample_start = time.time()
        evolution_usage = None
        token_usage = None
        prepared = False
        try:
            refs = copy.deepcopy(list(refs))
            prompt = self._generation_prompt(
                refs, None, operator, include_suggestion=False)
            with self._capture_token_usage() as evolution_usage:
                thought, function = self.sampler.get_thought_and_function(prompt)
            if thought is None or function is None:
                return None
            program = TextFunctionProgramConverter.function_to_program(
                function, self.template_program)
            if program is None:
                return None
            prepared = True
        except Exception as exc:
            if self.debug_mode:
                print(f"DEBUG: candidate generation failed: {exc}")
            return None
        finally:
            token_usage = self._token_usage_total(evolution_usage)
            token_usage = self._record_attempt_token_usage(
                token_usage, record_token_usage)
            if not prepared and on_rejected is not None:
                on_rejected(sample_order, token_usage)

        sample_time = time.time() - sample_start
        function.algorithm = thought
        function.sample_time = sample_time
        function._recipe_token_usage = token_usage
        function.operator = operator
        function._eoh_parent_ids = tuple(
            getattr(ref, "_recipe_sample_order", None) for ref in refs)
        function._recipe_id = recipe.recipe_id
        function._recipe_sample_order = sample_order
        function._eoh_generation_suggestion = None
        return {
            "function": function,
            "program": program,
            "refs": refs,
            "operator": operator,
            "suggestion": None,
            "sample_time": sample_time,
            "token_usage": token_usage,
        }

    def __call__(self, population, recipe, selection_num, target_size,
                 experiences=None, on_evaluated=None,
                 reserve_sample_order=None, on_rejected=None):
        return super().__call__(
            population, recipe, selection_num, target_size,
            on_evaluated=on_evaluated,
            reserve_sample_order=reserve_sample_order, on_rejected=on_rejected)

class RefineEvoRecipeExpander(EoHRecipeExpander):
    """Front-loaded RefineEvo-style experience retrieval and reflection.

    The selected reference is the child in an already completed historical
    parent-to-child trajectory. If lineage parents exist, distillation compares
    them; otherwise it falls back to reference-only reflection. Retrieved and
    newly distilled experience then guides generation of the next child.

    ``retrieve_experiences`` and ``distill_experience`` are injected so the
    node-local embedding store remains independent of this adapter.
    """

    def __init__(self, *args, retrieve_experiences=None,
                 distill_experience=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.retrieve_experiences = retrieve_experiences
        self.distill_experience = distill_experience

    @staticmethod
    def _objective_improved(child, parents):
        scores = [getattr(x, "score", None) for x in parents]
        scores = [float(x) for x in scores if x is not None]
        child_score = getattr(child, "score", None)
        # EoH maximizes score (negative cost), so improvement is larger score.
        return child_score is not None and (not scores or child_score > max(scores))

    def _generate_without_reflection(self, refs, recipe):
        """Compatibility wrapper for the old no-experience call site."""
        operator = getattr(self, "_next_operator", "e1")
        function = super()._generate_without_reflection(refs, recipe, operator)
        return function, operator

    def _prepare_experience_candidate(self, refs, recipe, operator,
                                      parent_experiences,
                                      reserve_sample_order=None,
                                      record_token_usage=None, on_rejected=None):
        """Retrieve/distill experience and generate one candidate.

        This is the sampling phase of RefineEvo.  Distillation may itself call
        the reflector LLM, so it stays in the sampler pool; no evaluation is
        started until every candidate in the batch has reached this method's
        return point.
        """
        sample_order = (reserve_sample_order()
                        if reserve_sample_order is not None else None)
        sample_start = time.time()
        reflection_usage = None
        evolution_usage = None
        token_usage = None
        prepared = False
        try:
            with self._capture_token_usage() as reflection_usage:
                retrieved = (self.retrieve_experiences(
                    refs, operator, list(parent_experiences))
                    if self.retrieve_experiences else [])
                retrieved = retrieved if isinstance(retrieved, list) else []
                fresh = (self.distill_experience(refs, operator)
                         if self.distill_experience else [])
                fresh = fresh if isinstance(fresh, list) else ([fresh] if fresh else [])
                guidance = self._format_experiences(retrieved + fresh)
                prompt = self._generation_prompt(refs, guidance or None, operator)
                if guidance:
                    prompt = prompt.replace(
                        "These are some suggestions after reflecting on the given algorithms:",
                        "These are successful and failed design experiences retrieved from previous attempts:")
            with self._capture_token_usage() as evolution_usage:
                thought, function = self.sampler.get_thought_and_function(prompt)
            if thought is None or function is None:
                return None
            program = TextFunctionProgramConverter.function_to_program(
                function, self.template_program)
            if program is None:
                return None
            prepared = True
        except Exception as exc:
            if self.debug_mode:
                print(f"DEBUG: RefineEvo candidate generation failed: {exc}")
            return None
        finally:
            token_usage = self._token_usage_total(
                reflection_usage, evolution_usage)
            token_usage = self._record_attempt_token_usage(
                token_usage, record_token_usage)
            if not prepared and on_rejected is not None:
                on_rejected(sample_order, token_usage)

        sample_time = time.time() - sample_start
        function.algorithm = thought
        function.sample_time = sample_time
        function._recipe_token_usage = token_usage
        function.operator = operator
        function._recipe_id = recipe.recipe_id
        function._recipe_sample_order = sample_order
        function._eoh_parent_ids = tuple(
            getattr(ref, "_recipe_sample_order", None) for ref in refs)
        # Preserve the experience actually supplied to the operator on the
        # individual as well as in the node-level experience pool.
        function._eoh_experience = guidance or None
        return {
            "function": function,
            "program": program,
            "refs": refs,
            "operator": operator,
            "retrieved": retrieved,
            "fresh": fresh,
            "experience_text": guidance,
            "sample_time": sample_time,
            "token_usage": token_usage,
        }

    def __call__(self, population, recipe, selection_num, target_size,
                 experiences=None, on_evaluated=None,
                 reserve_sample_order=None, on_rejected=None):
        parent_experiences = list(experiences or [])
        experience_lock = threading.RLock()
        token_usage_records = []
        token_usage_lock = threading.RLock()
        manager = getattr(self.retrieve_experiences, "__self__", None)
        if manager is not None and hasattr(manager, "begin_node"):
            manager.begin_node(parent_experiences)
        next_operator = self._operator_schedule()

        def record_token_usage(usage):
            if not usage:
                return
            with token_usage_lock:
                token_usage_records.append(usage)

        try:
            # Freeze one node-local experience snapshot for the complete
            # generation phase.  No evaluation or score update happens yet.
            with experience_lock:
                experience_snapshot = copy.deepcopy(parent_experiences)
            def prepare_one():
                operator = next_operator()
                try:
                    count = selection_num if operator in ("e1", "e2") else 1
                    refs = copy.deepcopy(population.select_many(count))
                except Exception as exc:
                    if self.debug_mode:
                        print(f"DEBUG: reference selection failed: {exc}")
                    return None
                return self._prepare_experience_candidate(
                    refs, recipe, operator, experience_snapshot,
                    reserve_sample_order=reserve_sample_order,
                    record_token_usage=record_token_usage, on_rejected=on_rejected)

            evaluated = self._collect_until_target(
                prepare_one, target_size, on_evaluated=on_evaluated)

            # The node-local experience pool is mutated only after the whole
            # candidate batch has been evaluated.
            offspring, new_experiences = [], []
            with experience_lock:
                for candidate in evaluated:
                    child = candidate["function"]
                    refs = candidate["refs"]
                    retrieved = candidate["retrieved"]
                    fresh = candidate["fresh"]
                    offspring.append(child)
                    improved = self._objective_improved(child, refs)
                    retrieved_ids = {
                        item.get("experience_id") for item in retrieved
                        if isinstance(item, dict)
                    }
                    retained = []
                    for item in parent_experiences:
                        if not isinstance(item, dict):
                            retained.append(item)
                            continue
                        if item.get("experience_id") in retrieved_ids:
                            item["score"] = int(item.get("score", 0)) + (
                                1 if improved else -1)
                        if int(item.get("score", 0)) >= 0:
                            retained.append(item)
                    parent_experiences[:] = retained
                    new_experiences.extend(copy.deepcopy(fresh))
        finally:
            with token_usage_lock:
                self.last_node_token_usage = self._merge_token_usage(
                    token_usage_records)
            if isinstance(experiences, list):
                experiences[:] = parent_experiences
            if manager is not None and hasattr(manager, "end_node"):
                manager.end_node()
        if len(offspring) < target_size and self.debug_mode:
            print(f"DEBUG: recipe {recipe.recipe_id} produced "
                  f"{len(offspring)}/{target_size} feasible candidates "
                  f"before its workers stopped")
        return offspring, new_experiences

    def _generate_with_experience(self, refs, recipe, experience_text,
                                  operator=None):
        """Compatibility wrapper through the prepared/evaluated path."""
        operator = operator or getattr(self, "_next_operator", "e1")
        candidate = self._prepare_experience_candidate(
            copy.deepcopy(list(refs)), recipe, operator, [])
        if candidate is None:
            return None, operator
        # The compatibility argument is already formatted text, while the
        # normal path retrieves it inside ``_prepare_experience_candidate``.
        if experience_text:
            candidate["function"]._eoh_experience = experience_text
        evaluated = self._evaluate_candidates([candidate])
        if not evaluated:
            return None, operator
        return evaluated[0]["function"], operator

    @staticmethod
    def _format_experiences(experiences):
        if not experiences:
            return ""
        success, failure, reference = [], [], []
        for item in experiences:
            text = item if isinstance(item, str) else str(item)
            status = item.get("is_success") if isinstance(item, dict) else None
            (success if status is True else failure if status is False else reference).append(text)
        return ("### DESIGN EXPERIENCES FROM PREVIOUS ATTEMPTS\n"
                "#### SUCCESSFUL EXPERIENCES\n" + "\n".join(success or ["None"]) + "\n"
                "#### FAILED EXPERIENCES\n" + "\n".join(failure or ["None"]) + "\n"
                "#### REFERENCE-ONLY EXPERIENCES\n" + "\n".join(reference or ["None"]))

    @staticmethod
    def _next_operator_after(operator):
        order = ("e1", "e2", "m1", "m2")
        return order[(order.index(operator) + 1) % len(order)]
