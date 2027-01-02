"""Triplet comparison of constructive TSP tree experiments and two EoH baselines."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from study_compare import history, matched_metrics


def topology(info):
    tree = info['tree']
    edges = [(parent, arm) for parent, arm, _ in tree.values() if parent is not None]
    outdegree = Counter(parent for parent, arm in edges)
    if len(edges) != len(tree) - 1 or Counter(a for _, a in edges) != Counter(info['trials']):
        raise ValueError('Tree and feedback counts disagree')
    return dict(nodes=len(tree), depth=max(t[2] for t in tree.values()),
                branching_nodes=sum(d > 1 for d in outdegree.values()),
                extra_children=len(edges)-len(outdegree),
                repeated_at_node=len(edges)-len(set(edges)),
                **{a:info['trials'][a] for a in ('contrast','repair','escape')})


def save(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, models):
    runs, details = {}, []
    variants = ('v14','v15','v16','v17')
    for model in models:
        for v in ('base','v9b',*variants):
            folder = root.parent if v == 'base' else root
            group = runs[model,v] = []
            for i,suffix in enumerate(('', '_r2', '_r3'), 1):
                name = model+'_'+v+suffix
                data, meta = history(folder/(name+'.jsonl'))
                if len(data)!=1000 or meta['zero_usage'] or meta['best'] is None:
                    raise ValueError('Incomplete budget: '+name)
                group.append(data)
                row = dict(model=model,version=v,run=i,length=-meta['best'],
                           tokens=meta['tokens'],valid=meta['valid'])
                if v in variants:
                    info=json.loads((root/(name+'.audit.json')).read_bytes())
                    expected_model = {'gpt':'gpt-4o-mini','ds':'deepseek-v4-flash-ga-260731'}[model]
                    a = info['adaptive']
                    if (info['version']!=int(v[1:]) or info['usage']['total_tokens']!=meta['tokens']
                            or info['model']!=expected_model
                            or info['settings']!=dict(pop_size=10,num_samplers=10,num_evaluators=10,node_batch_size=10)
                            or not a['enabled'] or a['discount']!=.95
                            or a['novelty_credit']!=(v in ('v15','v17'))
                            or a['allow_repeated_recipes']!=(v in ('v14','v15'))
                            or a['population_search']!='tree'):
                        raise ValueError('Audit mismatch: '+name)
                    row.update(topology(info))
                    if not a['allow_repeated_recipes'] and row['repeated_at_node']:
                        raise ValueError('Repeated strategy at node: '+name)
                    row['interrupted_returns']=info['interrupted'].get('returned',0)
                    row['unclassified_tokens']=info['interrupted'].get('unclassified_tokens',0)
                    for field in ('prompt_tokens','completion_tokens'):
                        row[field]=info['usage'][field]
                    if row['tokens']!=row['prompt_tokens']+row['completion_tokens']+row['unclassified_tokens']:
                        raise ValueError('Inconsistent token accounting: '+name)
                details.append(row)
    summary=[]
    for base in ('v9b','base'):
        def limit(selected):
            return min(t[-1][3] for m in selected for v in (base,*variants) for t in runs[m,v])
        cutoff = limit(models)
        for model in models:
            for v in variants:
                group=runs[model,v]
                def compare(k):
                    return matched_metrics(runs[model,base],group,token_limit=k)
                main = compare(cutoff)
                local = compare(limit([model]))['token']
                pair = compare(None)['token']
                summary.append(dict(model=model, version=v, baseline=base,
                    mean_length=-main['sample']['variant'], sd_length=stdev(-t[-1][2] for t in group),
                    mean_tokens=mean(t[-1][3] for t in group),
                    sample_gain_pct=main['sample']['gain_pct'],common_tokens=cutoff,
                    common_gain_pct=main['token']['gain_pct'],model_tokens=local['cutoff'],
                    model_gain_pct=local['gain_pct'],pair_tokens=pair['cutoff'],pair_gain_pct=pair['gain_pct']))
    prefix = '_'.join(models)+'_trees'
    save(root/(prefix+'_comparison.csv'),summary)
    save(root/(prefix+'_runs.csv'),[dict.fromkeys(details[-1])|r for r in details])
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--model',choices=['ds','gpt'])
    args=parser.parse_args()
    for row in summarize(args.root,[args.model] if args.model else ['ds','gpt']):
        print(*(round(v,4) if isinstance(v,float) else v for v in row.values()))
