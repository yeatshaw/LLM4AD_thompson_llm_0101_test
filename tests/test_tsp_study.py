import itertools
import json
import pytest
from pathlib import Path

from tsp_study import HttpsApi, TSPEvaluation, rt_config
from llm4ad.method.recipe_selection import RecipeSelectionAdapter
from example.tasks.mcts_recipe_runner import run_task, common_options


def test_router():
    ids = ['a','b','c']
    policy = RecipeSelectionAdapter(ids, dict(strategy="token_thompson", enabled=True,
                                               recipes_per_expansion=1))
    state = policy.context(100, 200, [-10, -9])
    assert max(map(abs,state)) <= 1
    assert policy.credit(.1,-9,10000,True) > policy.credit(.1,-9,50000,True)
    assert policy.credit(0,-9,10000,False) < policy.credit(0,-9,10000,True)
    for _ in ids:
        selected, _ = policy.select(state, ids)
        policy.update(selected[0], state, .2)
    assert list(policy.router.trials.values()) == [1,1,1]
    restored = RecipeSelectionAdapter(ids)
    restored.load_state_dict(policy.state_dict())
    assert restored.state_dict() == policy.state_dict()


def test_tied_route():
    policy = RecipeSelectionAdapter(['preserve','repair','diversify'], dict(
        strategy='token_thompson', enabled=True, tie_aware=True, recipes_per_expansion=1))
    state = policy.context(1, 0, [-9]*8 + [-10, -12])
    assert state[2] == .8
    assert policy.select(state, ['preserve','repair'])[0] == ['repair']
    assert policy.select(state, ['preserve'])[0] == ['preserve']


@pytest.mark.parametrize('variant', ['v1', 'v2', 'v3'])
def test_shared_reflection(tmp_path, variant):
    config = rt_config('mock', Path('unused'), tmp_path, counterfactual=variant=='v2', residual=variant=='v3')
    config['mcts'].update(max_sample_count=12, num_samplers=2, num_evaluators=2,
                          pop_size=3, node_batch_size=3)
    evaluation = TSPEvaluation(n_instance=3, problem_size=12)
    evaluation.safe_evaluate = False
    llm = HttpsApi(host='unused', key='', model='mock')
    sequence = itertools.count()
    hints = []
    def draw(prompt, **kwargs):
        llm._record_token_usage(dict(prompt_tokens=4,completion_tokens=5,total_tokens=9))
        if str(prompt).startswith('Compare two constructive'):
            hints.append(prompt)
            return 'Prefer short edges'
        i = next(sequence)
        return ('thought: {choose city}\n```python\ndef select_next_node(current_node, destination_node, unvisited_nodes, distance_matrix):\n'
                f'    return unvisited_nodes[{i} % len(unvisited_nodes)]\n```')
    llm.draw_sample = draw
    run_task(method_name='select_next_node', evaluation=evaluation, llm=llm, task_type='tsp',
             template_module='llm4ad.task.optimization.tsp_construct.template',
             **common_options(str(tmp_path),config))
    last = json.loads((tmp_path/'sample_best.json').read_text())[-1]
    assert 0 < len(hints) < 9
    assert last['last_sample_order'] == 12
    assert last['total_reported_tokens'] == (12 + len(hints))*9


def test_inclusive_cost_by_order(tmp_path):
    from study_compare import history
    path = tmp_path / 'attempts.jsonl'
    path.write_text('{"sample_order":2,"tokens":324,"score":-9.64}\n'
                    '{"sample_order":1,"tokens":403,"score":null}\n'
                    '{"sample_order":4,"tokens":100,"score":-8}\n', encoding='utf8')
    assert history(path)[0] == [(1, 0, None, 403), (2, 403, -9.64, 727)]
