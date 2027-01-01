"""Evaluate a frozen, manually reviewed winner. Use only trusted local data."""
import argparse
import hashlib
import json
import math
import pickle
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('name')
    parser.add_argument('data', type=Path)
    parser.add_argument('--reviewed-sha256')
    args = parser.parse_args()
    best = winner(args.root, args.name)
    source = best['program']
    digest = hashlib.sha256(source.encode()).hexdigest()
    if not args.reviewed_sha256:
        print(source, digest)
        return
    if args.reviewed_sha256 != digest:
        raise ValueError('Winner differs from reviewed source')
    from llm4ad.task.optimization.tsp_construct.evaluation import TSPEvaluation
    report = dict(sample_order=best['sample_order'], sha256=digest, train_score=best['score'], results={})
    for split in ['train_100', 'test_50', 'test_100', 'test_200', 'test_500', 'test_1000']:
        path = args.data / ('tsp_instances_'+split+'.pkl')
        with path.open('rb') as f:
            data = TSPEvaluation._validate_datasets([r[:2] for r in pickle.load(f)])
        if not data or any(len(r[0]) != int(split.split('_')[1]) for r in data):
            raise ValueError(split)
        distances = [TSPEvaluation._evaluate_data(TSPEvaluation._load_heuristic(source), row) for row in data]
        del data
        mean = math.fsum(distances)/len(distances) if None not in distances else None
        if split == 'train_100' and (mean is None or not math.isclose(mean, -best['score'], rel_tol=1e-10)):
            raise ValueError('Training replay mismatch')
        report['results'][split] = dict(mean=mean, distances=distances)
        print(args.name, split, len(distances), mean, flush=True)
        (args.root / (args.name+'.test.json')).write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
