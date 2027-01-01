"""Evaluate a frozen, manually reviewed winner. Use only trusted local data."""
import argparse
import hashlib
import json
import math
import pickle
import csv
import statistics
import inspect
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path


def winner(root, name):
    rows = [json.loads(line) for line in (root / (name+'.jsonl')).read_text(encoding='utf8').splitlines()]
    rows.sort(key=lambda r: r['sample_order'])
    if [r['sample_order'] for r in rows] != list(range(1, 1001)):
        raise ValueError('Require 1000 distinct completed attempts')
    best = max((r for r in rows if r['score'] is not None and math.isfinite(r['score'])),
               key=lambda r: r['score'])
    if not best.get('program'):
        records = json.loads((root / (name+'.best.json')).read_text(encoding='utf8'))
        best['program'] = next(r['program'] for r in records
                               if r['sample_order'] == best['sample_order'] and r['score'] == best['score'])
    return best


def summarize(root, name, reference=None):
    records = []
    for suffix in ('','_r2','_r3'):
        trial = name+suffix
        record = json.loads((root/(trial+'.test.json')).read_text(encoding='utf8'))
        best = winner(root,trial)
        if record['sha256'] != hashlib.sha256(best['program'].encode()).hexdigest() or record['sample_order'] != best['sample_order']:
            raise ValueError('Winner mismatch: '+trial)
        records.append(record)
    rows = []
    for j,n in enumerate((50,100,200,500,1000)):
        scores = []
        for record in records:
            split = record['results']['test_'+str(n)]
            values = split['distances']
            if len(values)!=50 or not all(v is not None and math.isfinite(v) and v>0 for v in values):
                raise ValueError('Incomplete test set')
            scores.append(statistics.mean(values))
        mean = statistics.mean(scores)
        target = reference[j] if reference else None
        gain = 100*(target-mean)/target if target else None
        rows.append([name,n,*scores,mean,statistics.stdev(scores),statistics.variance(scores),target,gain])
    with (root/(name+'.triplet.csv')).open('w',encoding='utf8',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['group','cities','run_1','run_2','run_3','mean','sd','variance','reference','gain_pct'])
        writer.writerows(rows)
    return rows


def eval_one(source, row):
    from llm4ad.task.optimization.tsp_construct.evaluation import TSPEvaluation
    return TSPEvaluation._evaluate_data(TSPEvaluation._load_heuristic(source), row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('name')
    parser.add_argument('data', type=Path)
    parser.add_argument('--reviewed-sha256')
    parser.add_argument('--reviewed-replicas', nargs=2, metavar=('RUN2_SHA','RUN3_SHA'))
    parser.add_argument('--summary', action='store_true')
    parser.add_argument('--reference', nargs=5, type=float)
    parser.add_argument('--workers', type=int, default=1, choices=range(1,11))
    args = parser.parse_args()
    if args.summary:
        for row in summarize(args.root,args.name,args.reference):
            print(row)
        return
    if args.reviewed_replicas:
        import subprocess
        import sys
        if args.name not in {m+'_'+v for m in ('gpt','ds') for v in ('base','rt','v2','v3','v4','v5','v6','v7','v8','v8plain','v9','v9u','v9b','v10','v11','v12','v13')}:
            raise ValueError('Expected model and condition prefix')
        jobs = [subprocess.Popen([sys.executable,'-Bu',__file__,str(args.root),
                                 f'{args.name}_r{run}',str(args.data),'--reviewed-sha256',digest,
                                 '--workers',str(args.workers)])
                for run,digest in enumerate(args.reviewed_replicas,2)]
        if any([job.wait() for job in jobs]):
            raise RuntimeError('At least one replica failed')
        return
    control = args.name == 'rollout_control'
    if control:
        from rollout_control import select_next_node
        best = dict(program=inspect.getsource(select_next_node),sample_order=None,score=None)
    else:
        best = winner(args.root, args.name)
    source = best['program']
    digest = hashlib.sha256(source.encode()).hexdigest()
    if not control and not args.reviewed_sha256:
        print(source, digest)
        return
    if not control and args.reviewed_sha256 != digest:
        raise ValueError('Winner differs from reviewed source')
    from llm4ad.task.optimization.tsp_construct.evaluation import TSPEvaluation
    report = dict(sample_order=best['sample_order'], sha256=digest, train_score=best['score'], results={})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        evaluate_splits(args, source, report, pool, TSPEvaluation)


def evaluate_splits(args, source, report, pool, evaluation):
    for split in ['train_100', 'test_50', 'test_100', 'test_200', 'test_500', 'test_1000']:
        path = args.data / ('tsp_instances_'+split+'.pkl')
        with path.open('rb') as f:
            data = evaluation._validate_datasets([r[:2] for r in pickle.load(f)])
        if not data or any(len(r[0]) != int(split.split('_')[1]) for r in data):
            raise ValueError(split)
        if args.workers == 1:
            distances = [eval_one(source, row) for row in data]
        else:
            distances = list(pool.map(eval_one,repeat(source),data))
        del data
        mean = math.fsum(distances)/len(distances) if None not in distances else None
        if split == 'train_100':
            if mean is None or (report['train_score'] is not None and
                                not math.isclose(mean, -report['train_score'], rel_tol=1e-10)):
                raise ValueError('Training replay mismatch')
            report['train_score'] = -mean
        report['results'][split] = dict(mean=mean, distances=distances)
        print(args.name, split, len(distances), mean, flush=True)
        (args.root / (args.name+'.test.json')).write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
