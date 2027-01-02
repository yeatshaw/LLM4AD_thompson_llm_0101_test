"""TSP100 experiment: enforce a shared cap on generation attempts."""
import argparse
import copy
import json
import os
import pickle
import sys
import threading
from pathlib import Path

from llm4ad.method.eoh_original.eoh import EoH
from llm4ad.task.optimization.tsp_construct import TSPEvaluation
from llm4ad.tools.llm.llm_api_https import HttpsApi
from llm4ad.tools.profiler.sample_convergence import SampleConvergence, reported_tokens

MODELS = {"deepseek": "deepseek-v4-flash-ga-260731", "gpt": "gpt-4o-mini"}


def experiment_client(model, key):
    host = '127.0.0.1:19484'
    if os.environ.get('TSP_GATEWAY_HOST', host) != host:
        raise ValueError('TSP experiments require the local HTTPS gateway')
    if model not in MODELS.values():
        raise ValueError('Model not enabled on the local chat gateway')
    return HttpsApi(host=host, key=key, model=model, timeout=600)


def rt_config(model, pairs, root, *, counterfactual=False, residual=False, rollout=False, vector=False, capped=False, discounted=False, insertion=False, plain=False, topology=None):
    insertion = insertion or plain
    discounted = discounted or insertion
    capped = capped or discounted
    vector = vector or capped
    rollout = rollout or vector
    from example.tasks.tsp_construct.mcts_recipe_config import MCTS_RECIPE_CONFIG
    config = copy.deepcopy(MCTS_RECIPE_CONFIG)
    config.update(log_dir=str(root.resolve()), operators=("e1", "e2"))
    config["mcts"].update(max_sample_count=1000, pop_size=10, num_samplers=10,
                          num_evaluators=10, node_batch_size=10, init_pop_size=10,
                          initialization_mode="eoh", elite_pool_size=0)
    config["evaluation"].update(mode="original", dataset_path=str(pairs.resolve()), timeout_seconds=600)
    config["llm"].update(host="gateway", model=model, api_key_env=[], timeout=600)
    config["adaptive"].update(strategy="token_thompson", enabled=True,
                              recipes_per_expansion=1, posterior_scale=0.25)
    if topology:
        from llm4ad.method.eoh_original.reflection_batch import FOCUS
        from llm4ad.task.optimization.tsp_construct.template import task_description
        if topology not in ("tree", "flat", "novel", "distinct", "novel-distinct") or any((counterfactual, residual, rollout)):
            raise ValueError("Invalid topology or mixed study conditions")
        config["adaptive"].update(discount=.95, allow_repeated_recipes=topology not in ("distinct", "novel-distinct"),
                                  tie_aware=True, frontier_credit=True,
                                  population_search="flat" if topology=="flat" else "tree",
                                  novelty_credit=topology in ("novel", "novel-distinct"))
        config["recipes"] = {
            name: dict(batch_focus=focus, reflection_task=task_description,
                       comparison=True, refineevo_experience=False)
            for name, focus in FOCUS.items()}
        return config
    if discounted:
        config["adaptive"].update(discount=0.95, allow_repeated_recipes=True)
    focuses = {
        "preserve": "Isolate a successful local ranking signal and refine its scale.",
        "repair": "Identify a failure of greedy ranking that leaves an isolated city or costly final edge. Propose a safeguard.",
        "diversify": "Challenge a shared assumption. Suggest an alternative using remaining-city geometry without expensive nested loops.",
    }
    config["recipes"] = {name: dict(batch_focus=focus, comparison=True, refineevo_experience=False)
                         for name, focus in focuses.items()}
    if rollout:
        config["adaptive"]["frontier_credit"] = True
        config["recipes"]["preserve"]["batch_focus"] = "Suggest a small change of sign, coefficient or decay schedule based on the stronger bias."
        config["recipes"]["repair"]["batch_focus"] = "Identify when the weaker bias leaves a long final jump. Suggest a phase-dependent fix."
        config["recipes"]["diversify"]["batch_focus"] = "Find a signal missing in both policies that guards isolated cities without big detours."
    if counterfactual or residual or rollout:
        config["adaptive"]["tie_aware"] = True
        for recipe in config["recipes"].values():
            recipe["counterfactual"] = True
            if rollout:
                recipe["rollout"] = True
                if vector:
                    recipe["vector_policy"] = True
                    if capped:
                        recipe["branch_limit"] = 2 * config["mcts"]["node_batch_size"]
            if residual:
                recipe["residual"] = True
    if insertion:
        for name, focus in {
            "preserve": "Preserve the best early priorities and tune late insertion.",
            "repair": "Identify a tradeoff causing expensive late insertions.",
            "diversify": "Challenge the dominant feature and vary its relative scale.",
        }.items():
            config["recipes"][name].update(batch_focus=focus, insertion=True, no_hint=plain)
    return config


class Recorder:
    def __init__(self, root):
        self.root = root
        self.progress = SampleConvergence(root)
        self.local = threading.local()
        self.lock = threading.Lock()

    def record_parameters(self, *args):
        pass  # Never serialize the client or its credentials.

    def register_function(self, func, program):
        self.local.score = func.score
        self.local.program = program

    def finish(self):
        self.progress.finish()


class BudgetedEoH(EoH):
    issued = 0
    reflection = None

    def _iteratively_use_eoh_operator(self):
        self._profiler.local.evolving = True
        return super()._iteratively_use_eoh_operator()

    def _continue_loop(self):
        return self.issued < self._max_sample_nums

    def _sample_evaluate_register(self, prompt):
        rec = self._profiler
        with rec.lock:
            if not self._continue_loop():
                return
            self.issued += 1
            order = rec.progress.reserve()
            branch = None
            if self.reflection and getattr(rec.local, 'evolving', False):
                branch = self.reflection.reserve(order, self._population, self._max_sample_nums)
        rec.local.score = rec.local.program = None
        with self._sampler.llm.capture_token_usage() as usage:
            advice_tokens = 0
            try:
                if branch is not None:
                    prompt = self.reflection.advise(branch, order, self._sampler.llm,
                                                    self._task_description_str, prompt)
                    advice_tokens = reported_tokens(usage)
                super()._sample_evaluate_register(prompt)
            except Exception as exc:
                print('candidate error', order, type(exc).__name__, flush=True)
            finally:
                tokens = reported_tokens(usage)
                with rec.lock:
                    row = dict(sample_order=order, tokens=tokens, score=rec.local.score,
                               program=rec.local.program)
                    if branch is not None:
                        reward = self.reflection.observe(branch, rec.local.score, tokens)
                        row.update(branch=branch.start, recipe=branch.arm, reward=reward,
                                   hint_used=bool(branch.hint.result()))
                        if self.reflection.optional or self.reflection.memory:
                            row['reflection_tokens'] = advice_tokens
                        if self.reflection.reuse:
                            row['hint_origin'] = branch.origin or (branch.start if row['hint_used'] else None)
                    with (rec.root / 'attempts.jsonl').open('a', encoding='utf8') as f:
                        f.write(json.dumps(row) + '\n')
                    rec.progress.record(order, tokens, score=rec.local.score)
                    print(order, tokens, rec.local.score, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--rt', action='store_true')
    parser.add_argument('--resume-tree', action='store_true')
    topology = parser.add_mutually_exclusive_group()
    for name in ('tree', 'flat', 'novel', 'distinct', 'novel-distinct'):
        topology.add_argument('--'+name, dest='topology', action='store_const', const=name)
    parser.add_argument('--advice', choices=['adaptive','uniform','pending','optional','memory','reuse'])
    parser.add_argument('--counterfactual', action='store_true')
    parser.add_argument('--residual', action='store_true')
    parser.add_argument('--rollout', action='store_true')
    parser.add_argument('--vector', action='store_true')
    parser.add_argument('--insertion', action='store_true')
    parser.add_argument('--plain', action='store_true')
    parser.add_argument('--discounted', action='store_true')
    parser.add_argument('--capped', action='store_true')
    parser.add_argument('--data', default='tsp_instances_train_100.pkl')
    args = parser.parse_args()
    if args.resume_tree and (args.topology not in ('tree','novel','distinct','novel-distinct') or args.check):
        parser.error('Use a tree condition with a prepared recovery directory')
    if args.rt and args.advice:
        parser.error("Batch advice runs on original EoH")
    variants = (args.counterfactual, args.residual, args.rollout, args.vector, args.capped, args.discounted, args.insertion, args.plain, bool(args.topology))
    if any(variants) and not args.rt:
        parser.error("RT variants require --rt")
    if sum(variants) > 1:
        parser.error("Choose one RT variant")
    with open(args.data, 'rb') as f:
        rows = pickle.load(f)
    assert len(rows) == 50 and all(row[1].shape == (100, 100) for row in rows)
    # Discard only the optional reference length, never alter distances.
    pairs = Path('train_pairs_' + args.model + ('_v3' if args.residual else '_rt' if args.rt else '') + '.pkl')
    pairs.write_bytes(pickle.dumps([row[:2] for row in rows], protocol=4))
    evaluation = TSPEvaluation(dataset_path=pairs, timeout_seconds=600)
    model = MODELS[args.model]
    root = Path('logs/tsp/eoh/constructive') / model / 'run_1'
    key = 'unused' if args.check else sys.stdin.readline().strip()
    if not args.check and len(key) != 64:
        raise ValueError('Missing gateway token')
    llm = (HttpsApi(host='unused', key=key, model=model, timeout=600)
           if args.check else experiment_client(model, key))
    if args.rt:
        from example.tasks.mcts_recipe_runner import common_options, run_task
        root = Path('logs/tsp/eoh_rt/constructive') / model / 'run_1'
        if args.counterfactual:
            root = Path('counterfactual') / root
        if args.residual:
            root = Path('residual') / root
        if args.rollout:
            root = Path('rollout') / root
        if args.vector:
            root = Path('vector') / root
        if args.insertion or args.plain:
            root = Path('plain' if args.plain else 'insertion') / root
        if args.discounted:
            root = Path('discounted') / root
        if args.capped:
            root = Path('capped') / root
        if args.topology:
            root = Path(args.topology) / root
        cfg = rt_config(model, pairs, root, counterfactual=args.counterfactual, residual=args.residual, rollout=args.rollout, vector=args.vector, capped=args.capped, discounted=args.discounted, insertion=args.insertion, plain=args.plain, topology=args.topology)
        if args.check:
            print('RT template', evaluation.evaluate(evaluation.template_program))
            return
        if args.resume_tree:
            saved = json.loads((root/'experiment_config.json').read_text(encoding='utf8'))['config']
            if saved['adaptive'] != cfg['adaptive'] or saved['llm']['model'] != model or saved['recipes'] != cfg['recipes']:
                raise ValueError('Incompatible tree experiment')
            checkpoint = root/'resume.json'
            if not checkpoint.is_file() or (root/'started.lock').exists():
                raise ValueError('Missing recovery or already started')
            (root/'started.lock').touch(exist_ok=False)
            cfg['checkpoint'] = str(checkpoint.resolve())
        else:
            root.mkdir(parents=True, exist_ok=False)
        return run_task(method_name="select_next_node",
                        template_module="llm4ad.task.optimization.tsp_construct.template",
                        evaluation=evaluation, llm=llm, task_type="tsp",
                        **common_options(str(root), cfg))
    if args.advice:
        root = Path(args.advice) / root
    method = BudgetedEoH(llm=llm, evaluation=evaluation, profiler=Recorder(root),
                         max_sample_nums=1000, max_generations=None, pop_size=10,
                         num_samplers=10, num_evaluators=10)
    if args.advice:
        from llm4ad.method.eoh_original.reflection_batch import BatchReflection
        method.reflection = BatchReflection(uniform=args.advice=='uniform',
                                            pending_aware=args.advice=='pending',
                                            optional=args.advice=='optional', memory=args.advice=='memory', reuse=args.advice=='reuse')
    if args.check:
        print('template', evaluation.evaluate(evaluation.template_program))
        return
    root.mkdir(parents=True, exist_ok=False)
    method.run()
    if method._profiler.progress.last_sample_order != 1000:
        raise RuntimeError('Incomplete baseline')


if __name__ == '__main__':
    main()
