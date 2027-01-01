# TSP constructive search with shared reflection

[中文版本说明 · v1–v11 的核心思想、代码版本与对照关系](TSP_REFLECTION_VERSIONS.md)

This research snapshot compares original LLM4AD EoH (E1/E2) and a
recipe tree on 50 TSP100 instances. Higher scores mean shorter tours.
The original operator prompts and tree prompts have separate parsers.
This is an end-to-end comparison, not a controlled ablation of the router.

## Search

Each expansion chooses one of three directions: preserve a useful signal,
repair a greedy failure, or explore a different geometric assumption.
The reflector sees the best and worst parent scores and up to 1100 characters
of each function body. One short suggestion is shared across the branch.
Only the first reserved slot pays its tokens, even on a parse failure.
There is no embedding call. Population, worker counts and node batch size
are 10. Already dispatched workers finish after the feasible target is met.

After cold start, a separate Gaussian linear Thompson model per action uses
bounded depth, stagnation, relative best, relative elite gap and dispersion.
Let d be 0.8 times the change in best score plus 0.2 times the change in mean,
and c the reported branch tokens divided by 10000. Credit is
`tanh(d/max(0.002*abs(parent_best),1e-9))/sqrt(max(1,c)) - 0.1*c/(1+c)`.
Infeasible branches receive -1. These constants are experimental choices.

With `--rt --counterfactual` (v2), the fraction of the population tied with
the elite replaces the relative best feature. When at least 80% tie,
the router avoids preservation if another action is available. Five
counterfactual questions rotate inside the selected branch.
With `--rt --residual` (v3), the same router uses the best selected parent
and an explicit NumPy next-city scaffold. The model generates a signed
distance correction. The scaffold adds TSP-specific prior knowledge,
so gains cannot be attributed solely to the reflection policy.

With `--rt --rollout` (v4), the model edits a vector expression that
changes how a simulated greedy continuation ranks unvisited cities.
At each step four nearby first moves compete on actual completed tour cost.
This applies the idea of [rollout for combinatorial optimization](https://www.mit.edu/~jnt/Papers/J066-97-rollout.pdf).
Run `python rollout_control.py TRAIN_PICKLE` for the zero-bias control.
The v4 router replaces the raw gain term with 65% normalized improvement
over the pre-branch global record plus 25% normalized parent gain, minus
10% times the fraction of attempts without a distinct feasible score.
Scores rounded to seven decimals approximate diversity. This variant
spends additional evaluation CPU and changes the search space.

With `--rt --vector` (v5), the model searches a five-parameter family
instead of writing a whole Python function. Inspired by
[OPRO](https://arxiv.org/abs/2309.03409), each prompt includes previous
vectors and their training scores. Three coefficients weight depot,
periphery and isolation, and two shift the first two weights with tour
progress. Biases are centered before clipping. The router is unchanged
from v4. Each proposed vector costs one attempt, even when invalid.

## Reproduction

Use Python 3.12, NumPy, matplotlib and pytest. Supply a trusted pickle
containing 50 (coordinates, distance matrix[, reference length]) entries.
The reference field is ignored. Do not pass untrusted pickle files.
Run generated code in an isolated environment without sensitive files.

* Check the data with `python tsp_study.py deepseek --check --data PATH`.
* Online TSP runs use the existing local HTTPS endpoint at 127.0.0.1:19484.
  Set TSP_GATEWAY_CA to its public PEM certificate path or place the public
  certificate in batch_status/loopback-public.pem under the code directory.
  The client bypasses HTTP proxies and rejects other gateway hosts.
  Supply its 64-character experiment credential via standard input from a
  secret manager. Never put it into the command line or a tracked file.
* Run `python tsp_study.py gpt --data PATH` and repeat with `--advice adaptive`.
  Use `deepseek` for the Ark route after checking local gateway readiness.
  Use a fresh run directory.
  Windows supervisors can use `python study_guard.py LABEL gpt --data PATH`
  in a shared working directory per host. Reuse that directory for admission checks.
* Copy each run's attempts.jsonl into a comparison directory as
  ds_base.jsonl, ds_rt.jsonl, gpt_base.jsonl and gpt_rt.jsonl.
  Include ds_v2.jsonl and gpt_v2.jsonl for the counterfactual variant
  and ds_v3.jsonl and gpt_v3.jsonl for the residual variant. Use ds_v4.jsonl
  and gpt_v4.jsonl for rollout, ds_v5.jsonl and gpt_v5.jsonl for vector search.
  For runs 2 and 3 append _r2 and _r3 before .jsonl respectively.
  Run `python study_compare.py DIRECTORY` for a progress summary only.
  Use `python study_compare.py DIRECTORY --final` after all 36 runs complete.
  For a single finished variant across both models use `--version v3`.
  The plots show the three-run mean with one sample standard deviation
  on either side. CSVs retain the three observations and sample variance.
  Set TSP_DEFER_PLOTS=1 to skip end-of-run plots during training.
* Run `python -m pytest tests/test_tsp_study.py` for offline checks.

Every generation attempt counts toward 1000. Only contiguous completed
prefixes enter summaries. Use three_run_token_inclusive.png and the *_token_inclusive
summary for matched budgets. They count reported input and output tokens through
sample n, including rejected attempts and reflection. The legacy *_token metric
excludes the current attempt and can show gains too early.
Unreported provider costs are unknown. At matched budgets the
last observed best is carried forward without interpolation.
One run per condition cannot establish statistical significance.

## Frozen-winner evaluation

Copy the RT run's sample_best.json as NAME.best.json next to NAME.jsonl.
Use `python study_test.py DIRECTORY NAME DATA_DIRECTORY` to inspect the
first training-best program in sample order and its SHA256. After review,
repeat with `--reviewed-sha256 DIGEST` in isolation. This checks training
replay before evaluating the same program on TSP50/100/200/500/1000.
The datasets follow tsp_instances_train_100.pkl and tsp_instances_test_N.pkl.
Missing routes invalidate a split. The digest verifies program identity
only and does not sandbox the code.

For trusted winners, use `--workers 10` to evaluate independent instances
in separate processes. Use the reserved name `rollout_control` to evaluate
the included non-LLM heuristic. Use `--summary` after all three test runs.

## Concurrent runs on Windows

In a shared study working directory with tsp_instances_train_100.pkl,
`python study_replicas.py deepseek --vector --parallel-versions` admits
three independent v5 trials alongside other TSP technical variants.
Use `--rollout` for v4. A positional base, rt, v2 or v3 runs only trials
2 and 3 for an existing initial trial. Each condition has a separate output
directory. Coordinators share the admission lock and memory stop marker.
The parallel flag applies to technical variants of this TSP study only.
