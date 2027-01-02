"""Staged recovery from the last committed tree. Never edit the source runs."""
from pathlib import Path
import json, shutil, subprocess, time, sys, os
from study_guard import memory

FLAGS = {14:'tree',15:'novel',16:'distinct',17:'novel-distinct'}
def read(path):
    return json.loads(path.read_bytes())

def prepare(src, dest):
    log, = src.rglob('attempts.jsonl')
    root=log.parent
    checkpoint=max(root.glob('checkpoint_*.json'))
    state=read(checkpoint)
    n=state['total_sample_count']
    if n==1000:
        return
    p=state['rt_progress']
    rows=sorted(map(json.loads,log.read_bytes().splitlines()), key=lambda r:r['sample_order'])
    assert not p['pending'] and p['last_sample_order']==n and n<=len(rows)<1000
    assert [r['sample_order'] for r in rows[:n]]==list(range(1,n+1))
    assert len({r['sample_order'] for r in rows})==len(rows)
    assert sum(r['tokens'] for r in rows[:n])==p['total_tokens']==state['cumulative_token_usage']['total_tokens']
    assert max(r['score'] for r in rows if r['score'] is not None)==state['best_score']
    assert max(x['node_id'] for x in read(root/'tree_state.json')['nodes'])==state['last_population_node_id']
    assert max(int(x.stem.split('~')[-1]) for x in root.glob('population_nodes_*.json'))==state['last_population_node_id']
    # Return order may have holes where evaluations were interrupted. Preserve the
    # original IDs separately, count returned attempts, and never impute missing scores.
    for i,r in enumerate(rows[n:],n+1):
        r['interrupted_order']=r['sample_order']
        r['sample_order']=i
        p['last_cumulative_tokens']=p['total_tokens']
        p['total_tokens']+=r['tokens']
    p['last_sample_order']=state['total_sample_count']=len(rows)
    extra=sum(r['tokens'] for r in rows[n:])
    state['cumulative_token_usage']['total_tokens']+=extra
    target=dest/log.parent.relative_to(src)
    shutil.copytree(root,target)
    (target/'attempts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
    (target/'resume.json').write_text(json.dumps(state), encoding='utf8')
    (target/'interruption.json').write_text(json.dumps(dict(checkpoint=checkpoint.name,committed=n,
        returned=len(rows)-n,unclassified_tokens=extra)), encoding='utf8')
    print(src.name,n,len(rows),extra)

def throttle(pids):
    # Intervene only for runaway evaluation children under high host pressure.
    ids=','.join(map(str,pids))
    script="""$parents=@(%s)
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
      $_.ParentProcessId -in $parents -and $_.WorkingSetSize -gt 32GB -and $_.CommandLine -match 'multiprocessing.spawn'
    } | Sort-Object WorkingSetSize -Descending | Select-Object -First 1 | ForEach-Object {
      $p=Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue
      if($p -and $p.WorkingSet64 -gt 32GB -and [math]::Abs(($p.StartTime-$_.CreationDate).TotalSeconds) -lt 1) {
        Write-Output "Evaluation memory stop $($p.Id) parent $($_.ParentProcessId) bytes $($p.WorkingSet64)"
        $p.Kill()
      }
    }"""%ids
    subprocess.run(['powershell','-NoProfile','-Command',script],timeout=12,check=True)

def supervise(dest):
    key=sys.stdin.buffer.readline().strip()
    if len(key)!=64: raise ValueError('Missing token')
    os.environ['TSP_DEFER_PLOTS']='1'
    jobs={}
    pending=[16,14,15,17]
    stop=dest/'stop'
    prev=since=None
    try:
        while pending or jobs:
            now=time.monotonic()
            level=memory()
            with (dest/'memory.jsonl').open('a') as f:
                f.write(json.dumps(dict(time=time.time(),memory=level,active=list(jobs)))+'\n')
            if level>=90: stop.touch()
            if stop.exists(): raise RuntimeError('Memory trip')
            for name,proc in list(jobs.items()):
                if proc.poll() is not None:
                    print(name,'exit',proc.returncode,flush=True)
                    del jobs[name]
            if level>=65 and jobs:
                throttle([p.pid for p in jobs.values()])
            if prev is not None and (now-prev>25 or level>=65): since=now
            prev=now
            if pending and level<65 and (since is None or now-since>=1200):
                v=pending.pop(0)
                for cwd in sorted(dest.glob('gpt_v'+str(v)+'*')):
                    if not cwd.is_dir():continue
                    script=Path(__file__).with_name('tsp_study.py').resolve()
                    with (cwd/'train.out').open('xb') as out:
                        job=subprocess.Popen([sys.executable,'-Bu',str(script),'gpt','--rt','--'+FLAGS[v],
                            '--resume-tree','--data',str(Path('tsp_instances_train_100.pkl').resolve(strict=True))],
                            stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT,cwd=cwd)
                        jobs[cwd.name]=job
                        job.stdin.write(key+b'\n')
                        job.stdin.close()
                        print(cwd.name,job.pid,flush=True)
                since=time.monotonic()
            time.sleep(max(0,20-(time.monotonic()-now)))
    finally:
        for job in jobs.values():
            if job.poll() is None:
                subprocess.run(['taskkill','/PID',str(job.pid),'/T','/F'],check=False)

if __name__=='__main__':
    dest=Path('recovered_trees')
    if sys.argv[1]=='prepare':
        dest.mkdir(exist_ok=False)
        for src in sorted(Path('replicas').glob('gpt_v1[4567]*')):
            if src.is_dir():prepare(src,dest/src.name)
        (dest/'ready').touch()
    elif sys.argv[1]=='run' and (dest/'ready').exists():
        (dest/'launch.lock').touch(exist_ok=False)
        supervise(dest)
