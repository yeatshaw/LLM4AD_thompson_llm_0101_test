# TSP constructive search with shared reflection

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

## Reproduction

Use Python 3.12, NumPy, matplotlib and pytest. Supply a trusted pickle
containing 50 (coordinates, distance matrix[, reference length]) entries.
The reference field is ignored. Do not pass untrusted pickle files.
Run generated code in an isolated environment without sensitive files.

* Check the data with `python tsp_study.py deepseek --check --data PATH`.
* Set TSP_GATEWAY_HOST to your trusted HTTPS chat gateway hostname.
  Supply its 64-character experiment credential via standard input from a
  secret manager. Never put it into the command line or a tracked file.
* Run `python tsp_study.py deepseek --data PATH` and repeat with `--rt`.
  Replace deepseek with gpt for the second pair. Use a fresh run directory.
  Windows supervisors can use `python study_guard.py LABEL deepseek --data PATH`
  in a shared working directory per host. Reuse that directory for admission checks.
* Copy each run's attempts.jsonl into a comparison directory as
  ds_base.jsonl, ds_rt.jsonl, gpt_base.jsonl and gpt_rt.jsonl.
  Run `python study_compare.py DIRECTORY` for the two charts and summary.
* Run `python -m pytest tests/test_tsp_study.py` for offline checks.

Every generation attempt counts toward 1000. Only contiguous completed
prefixes enter the plots. Sample n is plotted at the sum of reported input
and output tokens strictly before n, including rejected attempts and
reflection. Unreported provider costs are unknown. At matched budgets the
last observed best is carried forward without interpolation.
One run per condition cannot establish statistical significance.
