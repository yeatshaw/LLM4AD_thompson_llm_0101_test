"""Windows coordinator for the two remaining independent trials per condition."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from study_guard import memory

FLAGS = {'v3': ['--rt','--residual'], 'base': [], 'rt': ['--rt'], 'v2': ['--rt','--counterfactual']}


def replica_targets(label, rollout, local_retry=False):
    if local_retry and label not in {m+'_'+v for m in ('gpt','ds') for v in ('v9b','v9u','v9')}:
        raise ValueError('Local recovery applies to interrupted v9 runs only')
    runs = (1,2,3) if rollout else (2,3)
    if local_retry and label == 'gpt_v9b':
        runs = (1,3)  # run 2 already has all 1000 samples
    root = Path('local_replicas' if local_retry else 'replicas')
    return [root/(label if r == 1 else f'{label}_r{r}') for r in runs]


def monitoring_window(history):
    """A damaged line breaks the continuity needed for admission."""
    events = []
    for line in history.read_bytes().splitlines():
        # Concurrent Windows appenders can leave an extra CR/LF separator.
        # Missing heartbeats are still detected by the 25 s gap in admit().
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            if not isinstance(event, dict) or not {'start','time','memory','label'} <= event.keys():
                raise ValueError
        except (UnicodeError, ValueError):
            events.clear()
        else:
            events.append(event)
    return events


def admit(events, label, parallel_versions=False):
    start = None
    last = None
    previous = None
    for e in events:
        if e['start']:
            last = e['label']
        if e['start'] or previous is None or e['time']-previous > 25 or e['memory'] >= 90:
            start = e['time']
        previous = e['time']
    versions = {f'{prefix}_{mode}' for prefix in ('ds','gpt')
                for mode in ('base','rt','v2','v3','v4','v5','v6','v7','v8','v8plain','v9','v9u','v9b','v10','v11','v12','v13','v14','v14f','v15','v16','v17')}
    same_task = label in versions and last in ({v+s for v in versions for s in ('','_pair','_triple')} | {'test_v5','test_ds8','test_gpt8','test_batch9controls','test_batch9gpt9'})
    return previous is not None and events[-1]['memory'] < 90 and (last in (label, label+'_pair') or previous-start >= 1200
                                     or (parallel_versions and same_task))


def main():
    import msvcrt
    model = sys.argv[1]
    short = {'gpt':'gpt', 'deepseek':'ds'}[model]
    key = sys.stdin.buffer.readline().strip()
    if len(key) != 64:
        raise ValueError('Missing token')
    directory = Path('guard')
    history = directory/'memory.jsonl'
    stop = directory/'stop'
    data = Path('tsp_instances_train_100.pkl').resolve(strict=True)
    script = Path(__file__).with_name('tsp_study.py').resolve(strict=True)
    os.environ['TSP_DEFER_PLOTS'] = '1'
    parallel_versions = '--parallel-versions' in sys.argv[2:]
    local_retry = '--local-retry' in sys.argv[2:]
    options = [arg for arg in sys.argv[2:] if arg not in ('--parallel-versions','--local-retry')]
    rollout = options in (['--novel-distinct'],['--distinct'],['--novel'],['--tree'],['--flat'],['--rollout'],['--vector'],['--capped'],['--discounted'],['--insertion'],['--plain'],['--adaptive'],['--uniform'],['--drained'],['--pending'],['--optional'],['--memory'],['--reuse'])
    pair = options[0] if len(options)==1 and options[0] in FLAGS else None
    if options and not rollout and not pair:
        raise ValueError('unknown condition')
    pending = [{'--novel-distinct':'v17','--distinct':'v16','--novel':'v15','--tree':'v14','--flat':'v14f','--reuse':'v13','--memory':'v12','--optional':'v11','--pending':'v10','--drained':'v9b','--adaptive':'v9','--uniform':'v9u','--insertion':'v8','--plain':'v8plain','--discounted':'v7','--capped':'v6','--vector':'v5','--rollout':'v4'}[options[0]]] if rollout else list(FLAGS)
    if pair:
        pending = [pair]
    if rollout:
        FLAGS[pending[0]] = ([] if pending[0]=='v9b' else ['--advice', options[0][2:]] if pending[0] in ('v9','v9u','v10','v11','v12','v13')
                             else ['--rt', options[0]])
    jobs = {}
    failures = []
    def check(label, start=False):
        value = memory()
        with history.open('a') as f:
            f.write(json.dumps(dict(time=time.time(), memory=value, label=label,
                                    start=start, supervisor=os.getpid()))+'\n')
        if value >= 90:
            stop.touch()
        if stop.exists():
            raise RuntimeError('Memory trip')
    try:
        while pending or jobs:
            tick = time.monotonic()
            check(short+('_'+options[0][2:] if rollout else '_replicas'))
            for label, job in list(jobs.items()):
                if job.poll() is not None:
                    if job.returncode:
                        failures.append(label)
                    print(label, 'exit', job.returncode, flush=True)
                    del jobs[label]
            if pending:
                mode = pending[0]
                label = short+'_'+mode
                with (directory/'admission.lock').open('a+b') as lock:
                    lock.seek(0)
                    try:
                        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    except OSError:
                        pass
                    else:
                        events = monitoring_window(history)
                        if admit(events, label, parallel_versions):
                            targets = replica_targets(label, rollout, local_retry)
                            if any(target.exists() for target in targets):
                                raise FileExistsError('Existing replicate directory: '+label)
                            check(label+('_triple' if len(targets)==3 else '_pair'), True)
                            for cwd in targets:
                                name = cwd.name
                                cwd.mkdir(parents=True, exist_ok=False)
                                with (cwd/'train.out').open('xb') as out:
                                    proc = subprocess.Popen([sys.executable,'-Bu',str(script),model,
                                        '--data',str(data),*FLAGS[mode]],cwd=cwd,
                                        stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT)
                                jobs[name] = proc
                                proc.stdin.write(key+b'\n')
                                proc.stdin.close()
                                print(name, proc.pid, flush=True)
                            pending.pop(0)
            if jobs or pending:
                time.sleep(max(0, 20-(time.monotonic()-tick)))
    finally:
        for job in jobs.values():
            if job.poll() is None:
                subprocess.run(['taskkill','/PID',str(job.pid),'/T','/F'], check=False)
    if failures:
        raise RuntimeError(str(failures))


if __name__ == '__main__':
    main()
