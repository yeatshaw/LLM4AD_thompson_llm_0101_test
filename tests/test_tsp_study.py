import itertools
import json
import pytest
from pathlib import Path

from tsp_study import HttpsApi, TSPEvaluation, rt_config
from llm4ad.method.recipe_selection import RecipeSelectionAdapter
from example.tasks.mcts_recipe_runner import run_task, common_options


def test_local_gateway_only(monkeypatch, tmp_path):
    from tsp_study import experiment_client, MODELS
    from llm4ad.tools.llm import llm_api_https as api
    from unittest.mock import MagicMock
    monkeypatch.setenv('TSP_GATEWAY_HOST', 'other.invalid')
    with pytest.raises(ValueError):
        experiment_client(MODELS['gpt'], 'fake')
    monkeypatch.delenv('TSP_GATEWAY_HOST')
    with pytest.raises(ValueError):
        experiment_client('unsupported-model', 'fake')
    monkeypatch.setenv('HTTPS_PROXY','http://other.invalid')
    monkeypatch.setenv('TSP_GATEWAY_CA', str(tmp_path/'missing.pem'))
    with pytest.raises(FileNotFoundError):
        experiment_client(MODELS['gpt'], 'fake')
    ctx = MagicMock()
    monkeypatch.setattr(api.ssl,'create_default_context',ctx)
    assert experiment_client(MODELS['deepseek'], 'fake')._model == 'deepseek-v4-flash-ga-260731'
    connect = MagicMock()
    monkeypatch.setattr(api.http.client,'HTTPSConnection',connect)
    conn = connect.return_value
    response = conn.getresponse.return_value
    response.status = 200
    response.read.return_value = b'{"choices":[{"message":{"content":"ok"}}]}'
    client = experiment_client(MODELS['gpt'], 'fake')
    assert client.draw_sample('hello') == 'ok'
    connect.assert_called_once_with('127.0.0.1',19484,timeout=600,context=ctx.return_value)
    conn.set_tunnel.assert_not_called()
    assert conn.request.call_args.args[3]['Authorization'] == 'Bearer fake'


def test_discounted_router(tmp_path):
    import numpy as np
    cfg = rt_config('mock', Path('unused'), tmp_path, discounted=True)
    arms = list(cfg['recipes'])
    policy = RecipeSelectionAdapter(arms, cfg['adaptive'])
    assert policy.allow_repeated_recipes and policy.router.discount == .95
    x = [0.0] * 5
    order = []
    for _ in arms:
        ids, _ = policy.select(x, arms)
        order.extend(ids)
        policy.update(ids[0], x, .5)
    assert set(order) == set(arms)
    first = order[0]
    assert np.allclose(policy.router.A[first], np.diag([1+.95**2]+[1]*5))
    assert policy.router.b[first][0] == pytest.approx(.5*.95**2)
    restored = RecipeSelectionAdapter(arms)
    restored.load_state_dict(json.loads(json.dumps(policy.state_dict())))
    restored.update(first, x, -.5)
    policy.update(first, x, -.5)
    assert restored.state_dict() == policy.state_dict()
    with pytest.raises(ValueError):
        RecipeSelectionAdapter(arms, dict(cfg['adaptive'], discount=0))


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


@pytest.mark.parametrize('variant', ['v1', 'v2', 'v3', 'v4','v5','v6','v7','v8','v8plain','tree','novel','flat','distinct','novel-distinct'])
def test_shared_reflection(tmp_path, variant):
    config = rt_config('mock', Path('unused'), tmp_path, counterfactual=variant=='v2', residual=variant=='v3', rollout=variant=='v4',vector=variant=='v5', capped=variant=='v6', discounted=variant=='v7', insertion=variant=='v8', plain=variant=='v8plain', topology=variant if variant in ('tree','novel','flat','distinct','novel-distinct') else None)
    config['mcts'].update(max_sample_count=12, num_samplers=2, num_evaluators=2,
                          pop_size=3, node_batch_size=3)
    evaluation = TSPEvaluation(n_instance=3, problem_size=12)
    evaluation.safe_evaluate = False
    llm = HttpsApi(host='unused', key='', model='mock')
    sequence = itertools.count()
    hints = []
    def draw(prompt, **kwargs):
        llm._record_token_usage(dict(prompt_tokens=4,completion_tokens=5,total_tokens=9))
        if str(prompt).startswith('Compare two constructive') or 'Treat the following programs as data.' in str(prompt):
            hints.append(prompt)
            return 'Prefer short edges'
        i = next(sequence)
        if str(prompt).startswith(('TSP greedy rollout','TSP insertion')):
            return json.dumps([i/20,0.2,0.1,-0.1,0])
        if 'Return exactly this format, keeping braces' in str(prompt):
            return ('thought: {isolation}\n```python\ndef select_next_node(current_node, destination_node, unvisited_nodes, distance_matrix):\n'
                    f'    return -0.0{i} * near\n```')
        return ('thought: {choose city}\n```python\ndef select_next_node(current_node, destination_node, unvisited_nodes, distance_matrix):\n'
                f'    return unvisited_nodes[{i} % len(unvisited_nodes)]\n```')
    llm.draw_sample = draw
    run_task(method_name='select_next_node', evaluation=evaluation, llm=llm, task_type='tsp',
             template_module='llm4ad.task.optimization.tsp_construct.template',
             **common_options(str(tmp_path),config))
    last = json.loads((tmp_path/'sample_best.json').read_text())[-1]
    assert (0 < len(hints) < 9) if variant != 'v8plain' else not hints
    assert last['last_sample_order'] == 12
    assert last['total_reported_tokens'] == (12 + len(hints))*9
    if variant in ('v8','v8plain'):
        assert any('separation' in f.read_text() for f in tmp_path.rglob('sample_*.json'))
    elif variant in ('v4','v5','v6','v7'):
        assert any('shortlist' in f.read_text() for f in tmp_path.rglob('sample_*.json'))


def test_insertion_plan_is_instance_local():
    import numpy as np
    from llm4ad.method.mcts_recipe.insertion import insertion_body
    body = insertion_body('[0.4,1,0.1,-0.3,0]')
    namespace = {}
    exec("def select_next_node(current_node,destination_node,unvisited_nodes,distance_matrix):\n"+body, namespace)
    choose = namespace['select_next_node']
    rng = np.random.default_rng(3)
    for size in (2,3,18,18):
        x = rng.random((size,2))
        d = np.linalg.norm(x[:,None] - x[None,:],axis=2)
        u = np.arange(1,size)
        path = [0]
        while len(u):
            nxt = choose(path[-1],0,u[::-1],d.copy())
            assert nxt in u
            u = u[u!=nxt]
            path.append(nxt)
        assert path+[0] == choose._path[1].tolist()
        assert np.array_equal(d, choose._path[0])
    first = path[1]
    altered = d*2
    assert choose(first,0,np.array(path[2:]),altered) in path[2:]
    assert np.array_equal(choose._path[0],altered)


def test_capped_parallel_rejections(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from llm4ad.method.mcts_recipe.eoh_adapter import EoHRecipeExpander
    limits = rt_config('mock', Path('unused'), tmp_path, capped=True)['recipes']
    assert all(r['branch_limit'] == 20 and r['vector_policy'] for r in limits.values())
    assert all('branch_limit' not in r for r in
               rt_config('mock', Path('unused'), tmp_path, vector=True)['recipes'].values())
    expander = object.__new__(EoHRecipeExpander)
    expander.num_samplers = 10
    expander._evaluate_candidates = lambda batch, **kw: batch
    with ThreadPoolExecutor(10) as pool:
        expander.sampler_executor = pool
        for n in (0, 3):
            calls = itertools.count()
            def prepare():
                i = next(calls)
                return i if i < n else None
            results = expander._collect_until_target(prepare, 10, attempt_limit=20)
            assert next(calls) == 20
            assert sorted(results) == list(range(n))


def test_frontier_credit():
    policy = RecipeSelectionAdapter(['repair'], dict(strategy='token_thompson',enabled=True,frontier_credit=True))
    def credit(child, unique):
        return policy.credit(.01,-9,8000,True,record=-8.6,child_best=child,attempted=10,unique_scores=unique)
    assert credit(-8.55,1) > credit(-8.7,10) > credit(-8.7,1)


def test_inclusive_cost_by_order(tmp_path):
    from study_compare import history
    path = tmp_path / 'attempts.jsonl'
    path.write_text('{"sample_order":2,"tokens":324,"score":-9.64}\n'
                    '{"sample_order":1,"tokens":403,"score":null}\n'
                    '{"sample_order":4,"tokens":100,"score":-8}\n', encoding='utf8')
    assert history(path)[0] == [(1, 0, None, 403), (2, 403, -9.64, 727)]


def test_three_runs_only():
    from study_compare import aggregate
    trials = [[(i,None,-9+j,i*(j+1)) for i in range(1,1001)] for j in range(3)]
    with pytest.raises(ValueError):
        list(aggregate(trials[:2],0))
    with pytest.raises(ValueError):
        list(aggregate([*trials[:2],trials[2][:-1]],0))
    result = list(aggregate(trials,3))
    assert result[0] == (3,-8,1,-9,-8,-7)
    assert result[-1][0] == 1000
    assert len(list(aggregate(trials,0))) == 1000


def test_separate_replica_paths(tmp_path,monkeypatch):
    for n in (2,3):
        path = tmp_path / str(n)
        path.mkdir()
        monkeypatch.chdir(path)
        cfg = rt_config('mock',Path('unused'),Path('logs'),residual=True)
        assert common_options('unused', cfg)['store_dir'] == path/'logs'


def test_equal_budgets_include_current_attempt():
    from study_compare import matched_metrics
    a = [(i,0,-10,i) for i in range(1,1001)]
    b = [(i,0,-9 if i<=500 else -8,2*i) for i in range(1,1001)]
    metrics = matched_metrics([a]*3,[b]*3)
    assert metrics['token']['cutoff'] == 1000
    assert metrics['token']['gain_pct'] == 10
    assert metrics['sample']['gain_pct'] == 20


def test_rollout_control_equivalence():
    import numpy as np
    from rollout_control import select_next_node
    from llm4ad.method.mcts_recipe.rollout import policy, compile_body
    ev = TSPEvaluation(n_instance=4, problem_size=15)
    assert ev.evaluate(select_next_node) == ev.evaluate(policy)
    for invalid in ['return open("abc")','return np.load("file")','return np.ones(19)','return d ** 100']:
        with pytest.raises(ValueError):
            compile_body(invalid)


def test_parallel_versions_only_for_tsp():
    from study_replicas import admit
    recent = [dict(start=True,time=1,label='ds_v4_triple',memory=10)]
    assert admit(recent,'ds_v5',True)
    assert not admit(recent,'other_task',True)
    assert not admit([dict(recent[0], memory=90)],'ds_v5',True)
    assert not admit(recent,'ds_v5',False)
    recent[0]['label'] = 'other_task'
    assert not admit(recent,'ds_v5',True)


def test_pending_feedback_is_not_a_reward():
    from llm4ad.method.eoh_original.reflection_batch import BatchReflection
    from threading import Lock
    from types import SimpleNamespace
    pop = SimpleNamespace(_lock=Lock(), population=[SimpleNamespace(score=-9.,body='pass')])
    policy = BatchReflection(pending_aware=True)
    first = [policy.reserve(i, pop, 32) for i in (1,11,21)]
    assert len({b.arm for b in first}) == 3
    assert policy.reserve(30, pop, 32) is first[-1]
    assert set(policy.pending.values()) == {1}
    for _ in range(9):
        assert policy.observe(first[1], None, 10) is None
    assert sum(policy.router.router.trials.values()) == 0
    assert policy.observe(first[1], -8., 10) is not None
    last = policy.reserve(31, pop, 32)
    assert last.size == 2 and last.arm == first[1].arm
    for b in [last,first[2],first[0]]:
        for _ in range(b.size):
            policy.observe(b, None, 10)
    assert sum(policy.router.router.trials.values()) == 4
    assert set(policy.pending.values()) == {0}


@pytest.mark.parametrize('mode', ['adaptive', 'uniform', 'base','pending','optional','memory','reuse'])
def test_original_eoh_advice(tmp_path, mode, monkeypatch):
    from tsp_study import BudgetedEoH, Recorder
    from llm4ad.method.eoh_original.reflection_batch import BatchReflection
    monkeypatch.setenv('TSP_DEFER_PLOTS','1')
    ev = TSPEvaluation(n_instance=2, problem_size=12)
    ev.safe_evaluate = False
    llm = HttpsApi(host='unused', key='', model='mock')
    hints, proposed = [], []
    def draw(prompt, **kwargs):
        llm._record_token_usage(dict(prompt_tokens=4, completion_tokens=5, total_tokens=9))
        if 'Return a single plain-language' in prompt:
            hints.append(prompt)
            return 'Compare alternatives.'
        proposed.append(prompt)
        return ('{Pick one}\n```python\ndef select_next_node(current_node, destination_node, unvisited_nodes, distance_matrix):\n'
                '    return unvisited_nodes[0]\n```')
    llm.draw_sample = draw
    method = BudgetedEoH(llm=llm, evaluation=ev, profiler=Recorder(tmp_path),
                         max_sample_nums=43, max_generations=None, pop_size=10,
                         num_samplers=10, num_evaluators=10)
    if mode!='base':
        method.reflection = BatchReflection(uniform=mode=='uniform',pending_aware=mode=='pending',
                                            optional=mode=='optional', memory=mode=='memory', reuse=mode=='reuse')
    method.run()
    rows = [json.loads(line) for line in (tmp_path/'attempts.jsonl').read_text().splitlines()]
    assert len(proposed)==len(rows)==43
    assert all(r['score'] is not None for r in rows)
    assert sum(r['tokens'] for r in rows)==9*(43+len(hints))
    branches = [r for r in rows if 'branch' in r]
    if mode in ('optional','reuse'):
        assert sum(r['reflection_tokens'] for r in branches)==9*len(hints)
        assert sum('Optional design insight' in p for p in proposed)==sum(r['recipe']!='skip' for r in branches)
        assert all(r['reflection_tokens']==0 for r in branches if r['recipe']=='skip')
        assert method.reflection.observed_samples == len(branches)
        assert sum(method.reflection.router.router.trials.values())==(len(branches)+9)//10
        assert not any(method.reflection.pending.values())
        return
    assert sum('Optional design insight' in p for p in proposed)==len(branches)
    assert len(hints)==(len(branches)+9)//10
    assert sum(r['reward'] is not None for r in branches)==len(hints)
    if mode=='base':
        assert not branches
    else:
        assert len(hints)>=3
        assert sum(method.reflection.router.router.trials.values())==(0 if mode=='uniform' else len(hints))
        if mode=='pending':
            assert not any(method.reflection.pending.values())


def test_main_comparison_only_full_functions():
    from study_compare import MAIN, reflection_metrics
    assert set(MAIN) == {'v9','v9u','v9b'}
    def trial(cost):
        return [(i,(i-1)*cost,-10+i/1000,i*cost) for i in range(1,1001)]
    groups = {m+'_'+v:[trial(2)]*3 for m in ('ds','gpt') for v in MAIN}
    groups['gpt_v9u'] = [trial(1),trial(2),trial(2)]
    metrics = reflection_metrics(groups)
    assert len(metrics)==6
    assert all(r['token']['cutoff']==1000 for r in metrics.values())
    assert metrics['ds_v9_vs_v9b']['token']['variant']==-9.5
    with pytest.raises(ValueError):
        reflection_metrics(dict(groups, ds_v8=[trial(1)]*3))
    with pytest.raises(ValueError):
        reflection_metrics(groups, pending=True)
    extended = dict(groups, ds_v10=[trial(3)]*3, gpt_v10=[trial(3)]*3)
    with pytest.raises(ValueError):
        reflection_metrics(extended)
    pending = reflection_metrics(extended, pending=True)
    assert len(pending)==12
    assert all(r['token']['cutoff']==1000 for r in pending.values())
    assert pending['ds_v10_vs_v9']['token']['variant']==pytest.approx(-9.667)
    assert pending['gpt_v10_vs_v9b']['sample']['cutoff']==1000


def test_memory_uses_only_finished_batches():
    from llm4ad.method.eoh_original.reflection_batch import BatchReflection
    from threading import Lock
    from types import SimpleNamespace
    pop = SimpleNamespace(_lock=Lock(), population=[SimpleNamespace(score=s,body=str(s))
                                                   for s in (-9,-9,-10,-20)])
    policy = BatchReflection(memory=True)
    old = policy.reserve(1,pop,50)
    assert 'Score -10.' in old.evidence and 'Score -20.' not in old.evidence
    old.hint.set_result('old idea')
    new = policy.reserve(11,pop,50)
    assert 'old idea' not in new.evidence
    new.hint.set_result('new idea')
    for b in (new,old):
        for _ in range(10):
            policy.observe(b,-8.,90)
    third = policy.reserve(21,pop,50)
    assert 'new idea' in third.evidence and 'old idea' not in third.evidence
    third.hint.set_result('failed idea')
    for _ in range(10):
        policy.observe(third,None,100)
    evidence = policy.reserve(31,pop,50).evidence
    assert 'failed idea' in evidence and 'new idea' in evidence
    assert not BatchReflection(memory=True).lessons


def test_recovery_targets():
    from study_replicas import replica_targets
    assert replica_targets('gpt_v9b',True,True)==[Path('local_replicas/gpt_v9b'),Path('local_replicas/gpt_v9b_r3')]
    for label in ('ds_v9','ds_v9u','ds_v9b','gpt_v9','gpt_v9u'):
        assert len(replica_targets(label,True,True))==3
        assert not set(replica_targets(label,True,True)) & set(replica_targets(label,True))
    with pytest.raises(ValueError):
        replica_targets('gpt_v11',True,True)


def test_optional_comparison():
    from study_compare import optional_metrics
    def group(cost):
        return [[(i,(i-1)*cost,-10+i/1000,i*cost) for i in range(1,1001)]]*3
    groups = {'gpt_v10':group(4),'gpt_v11':group(2)}
    single = optional_metrics(groups,['gpt'])['gpt_v11_vs_v10']
    assert single['token']['cutoff']==2000
    assert single['token']['baseline']==-9.5
    assert single['sample']['gain_pct']==0
    with pytest.raises(ValueError):
        optional_metrics(groups,['ds','gpt'])
    both = optional_metrics(dict(groups,ds_v10=group(1),ds_v11=group(3)),['ds','gpt'])
    assert all(r['token']['cutoff']==1000 for r in both.values())


def test_single_model_plot_guards(tmp_path):
    from study_compare import final_charts
    with pytest.raises(ValueError, match='both models'):
        final_charts(tmp_path, pending=True, model='gpt')
    lines = [json.dumps(dict(sample_order=i,score=-9,tokens=9))+'\n' for i in range(1,1001)]
    for suffix in ('','_r2','_r3'):
        path = tmp_path/('gpt_v10'+suffix+'.jsonl')
        path.write_text(''.join(lines if suffix!='_r3' else lines[:-1]))
    with pytest.raises(ValueError, match='Incomplete triplet'):
        final_charts(tmp_path, version='v10', model='gpt')
    path.write_text(''.join(lines).replace('"tokens": 9','"tokens": 0',1))
    with pytest.raises(ValueError, match='missing token'):
        final_charts(tmp_path, version='v10', model='gpt')
    assert not list(tmp_path.glob('*.png'))


def test_vector_bounds():
    from llm4ad.method.mcts_recipe.rollout import vector_body, expression
    assert expression(vector_body('[0,0,0,1,-1]')) == '[0, 0, 0, 1, -1]'
    for raw in ('[1,2]', '[1,2,0,0,0]', '[0,0,0,0,NaN]', '[true,0,0,0,0]'):
        with pytest.raises(ValueError):
            vector_body(raw)


def test_reuse_metrics_require_shared_cutoff():
    from study_compare import reuse_metrics
    groups = {m+'_'+v: [[(i,0,-10.,i*2) for i in range(1,1001)] for _ in range(3)]
              for m in ('ds','gpt') for v in ('v9b','v11','v13')}
    groups['gpt_v11'][1] = [(i,0,-10.,i) for i in range(1,1001)]
    groups['ds_v13'][1][-1] = (1000,0,-7.,2000)
    metrics = reuse_metrics(groups)
    assert len(metrics)==6 and all(v['token']['cutoff']==1000 for v in metrics.values())
    assert metrics['ds_v13_vs_v9b']['token']['gain_pct']==0
    assert metrics['ds_v13_vs_v9b']['sample']['gain_pct']==10
    groups['ds_v13'][1].pop()
    with pytest.raises(ValueError):
        reuse_metrics(groups)


def test_monitor_empty_separators_preserve_real_gaps(tmp_path):
    from study_replicas import monitoring_window, admit
    path = tmp_path/'memory.jsonl'
    rows = [json.dumps(dict(time=t, label='other', start=False, memory=30))
            for t in range(0,1201,20)]
    path.write_bytes('\r\n\r\n'.join(rows).encode())
    assert admit(monitoring_window(path),'ds_v16',True)
    rows[20] = ''
    path.write_bytes('\r\n'.join(rows).encode())
    assert not admit(monitoring_window(path),'ds_v16',True)


def test_damaged_monitor_history_breaks_continuity(tmp_path):
    from study_replicas import monitoring_window, admit
    path = tmp_path/'memory.jsonl'
    def row(t):
        return json.dumps(dict(time=t, label='other', start=False, memory=30))+'\n'
    path.write_text(row(0)+'84}\n'+''.join(row(t) for t in range(20,1201,20)))
    assert not admit(monitoring_window(path),'ds_v9', True)
    with path.open('a') as f:
        f.write(row(1220))
    assert admit(monitoring_window(path),'ds_v9',True)
    with path.open('a') as f:
        f.write('{')
    assert not admit(monitoring_window(path),'ds_v9',True)


def test_reuse_has_bounded_lifetime_and_no_extra_call():
    from llm4ad.method.eoh_original.reflection_batch import BatchReflection
    from threading import Lock
    from types import SimpleNamespace
    pop = SimpleNamespace(_lock=Lock(), population=[SimpleNamespace(score=-9,body='a')])
    policy = BatchReflection(reuse=True)
    policy.router.select = lambda state, choices: (['reuse' if 'reuse' in choices else choices[0]],None)
    first = policy.reserve(1,pop,300)
    first.hint.set_result('idea')
    for _ in range(9):
        policy.observe(first,-8.,15)
    assert policy.cached is None
    policy.observe(first,-8.,15)
    assert policy.cached == (1,'idea')
    for arm in policy.arms:
        policy.router.router.trials[arm] = 1
    for i in (11,21):
        b = policy.reserve(i,pop,300)
        assert b.arm=='reuse' and b.origin==1
        assert policy.advise(b,i,None,'task','prompt').startswith('Optional design insight: idea')
        for _ in range(10):
            policy.observe(b,-7.,12)
    assert policy.reserve(31,pop,300).arm!='reuse'
    policy.uses = 0
    assert policy.reserve(161,pop,300).arm!='reuse'
