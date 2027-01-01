"""Plot comparable prefixes. Never count an unfinished sample or a partial JSON line."""
import argparse
import json
import math
from pathlib import Path
import csv
import statistics
from bisect import bisect_right

AXES = {0: ('sample', 'Sample order'),
        1: ('token', 'Reported tokens before sample (legacy)'),
        3: ('token_inclusive', 'Cumulative input + output tokens including this sample and reflection')}


def history(path):
    rows = {}
    with path.open(encoding='utf8') as f:
        for line in f:
            if not line.endswith('\n'):
                break
            row = json.loads(line)
            order = row['sample_order']
            if order in rows or not 1 <= order <= 1000:
                raise ValueError(f'invalid order in {path}: {order}')
            rows[order] = row
    points = []
    total = valid = 0
    best = None
    for order in range(1, len(rows)+1):
        if order not in rows:
            break
        row = rows[order]
        score = row['score']
        if score is not None and math.isfinite(score):
            best = max(best, score) if best is not None else score
            valid += 1
        points.append((order, total, best, total + row['tokens']))
        total += row['tokens']
    return points, dict(prefix=len(points), returned=len(rows), valid=valid,
                        tokens=total, best=best, zero_usage=sum(r['tokens']==0 for r in rows.values()))


def compare(root):
    runs, report = {}, {}
    names = {'ds':'DeepSeek', 'gpt':'GPT-4o-mini'}
    for short, model in names.items():
        for mode in ('base', 'rt', 'v2', 'v3', 'v4','v5','v6','v7','v8','v8plain','v9','v9u','v9b'):
            key = short+'_'+mode
            path = root/(key+'.jsonl')
            if path.exists():
                points, report[key] = history(path)
                if points and points[-1][2] is not None:
                    runs[key] = points
            for suffix in ('_r2','_r3'):
                replica = root/(key+suffix+'.jsonl')
                if replica.exists():
                    report[key+suffix] = history(replica)[1]
    for short, mode in [(s,m) for s in names for m in ('rt','v2','v3','v4','v5','v6','v7','v8','v8plain','v9','v9u','v9b')]:
        keys = [short+'_base', short+'_'+mode]
        if not all(key in runs for key in keys):
            continue
        for idx, (axis, _) in AXES.items():
            limit = min(runs[k][-1][idx] for k in keys)
            scores = [next((p[2] for p in reversed(runs[k]) if p[idx] <= limit),None) for k in keys]
            if None not in scores:
                report[short+'_'+mode+'_'+axis] = dict(budget=limit, base=scores[0], rt=scores[1],
                                              gain_pct=100*(scores[1]-scores[0])/abs(scores[0]))
    if not runs:
        raise ValueError('No completed valid prefixes')
    (root/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report))


def aggregate(trials, idx):
    """Carry forward only observed scores, within common support."""
    if len(trials) != 3 or any(len(t) != 1000 for t in trials):
        raise ValueError('Expected three complete runs')
    xs = [[p[idx] for p in trial] for trial in trials]
    stop = min(x[-1] for x in xs)
    for x in sorted(set().union(*xs)):
        if x > stop:
            break
        scores = [trial[bisect_right(grid,x)-1][2] if x >= grid[0] else None
                  for trial,grid in zip(trials,xs)]
        if None not in scores:
            yield x, statistics.mean(scores), statistics.variance(scores), *scores


def matched_metrics(base, variant):
    """One token cutoff shared by all six runs of a model/variant pair."""
    trials = base + variant
    if len(base) != 3 or len(variant) != 3 or any(len(t) != 1000 for t in trials):
        raise ValueError('Need two complete triplets')
    result = {}
    for idx, axis in [(0,'sample'),(3,'token')]:
        cutoff = min(t[-1][idx] for t in trials)
        scores = [next((p[2] for p in reversed(t) if p[idx] <= cutoff),None) for t in trials]
        if None in scores:
            raise ValueError('No overlapping valid scores at cutoff')
        a,b = statistics.mean(scores[:3]),statistics.mean(scores[3:])
        result[axis] = dict(cutoff=cutoff, baseline=a, variant=b,
                            gain_pct=100*(b-a)/abs(a), scores=scores,
                            base_variance=statistics.variance(scores[:3]),
                            variant_variance=statistics.variance(scores[3:]))
    return result


def final_charts(root, version=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter
    groups = {}
    prefix = version+'_' if version else ''
    for short in ('ds','gpt'):
        for mode in ('base','rt','v2','v3','v4','v5','v6','v7','v8','v8plain','v9','v9u','v9b'):
            if version and mode != version:
                continue
            name = short+'_'+mode
            trials = [history(root/(name+suffix+'.jsonl')) for suffix in ('','_r2','_r3')]
            if any(r['prefix'] != 1000 or r['best'] is None for _,r in trials):
                raise ValueError('Incomplete triplet: '+name)
            groups[name] = [t for t,_ in trials]
    if not version:
        metrics = {short+'_'+mode: matched_metrics(groups[short+'_base'],groups[short+'_'+mode])
                   for short in ('ds','gpt') for mode in ('rt','v2','v3','v4','v5','v6','v7','v8','v8plain','v9','v9u','v9b')}
        for short in ('ds','gpt'):
            metrics[short+'_v9_vs_drained'] = matched_metrics(groups[short+'_v9b'],groups[short+'_v9'])
            metrics[short+'_v9_vs_uniform'] = matched_metrics(groups[short+'_v9u'],groups[short+'_v9'])
            metrics[short+'_v8_vs_plain'] = matched_metrics(groups[short+'_v8plain'],groups[short+'_v8'])
        (root/'matched_metrics.json').write_text(json.dumps(metrics,indent=2), encoding='utf8')
    for idx in (0,3):
        axis, xlabel = AXES[idx]
        fig, panels = plt.subplots(1,2,figsize=(14,6),layout='constrained',sharey=True)
        with (root/f'{prefix}three_run_{axis}.csv').open('w',newline='',encoding='utf8') as f:
            out = csv.writer(f)
            out.writerow(['group','budget','mean','sample_variance','run_1','run_2','run_3'])
            for ax,short,title in zip(panels,('ds','gpt'),('DeepSeek','GPT-4o-mini')):
                for mode,label,color in zip(('base','rt','v2','v3','v4','v5','v6','v7','v8','v8plain','v9','v9u','v9b'),('EoH','RT v1','RT v2','RT v3','RT v4 + rollout','RT v5 + vector','RT v6 + cap','RT v7 + discount','RT v8 insertion','v8 without hint','v9 adaptive','v9 uniform','EoH drained'),
                                            ('#555c6d','#126a9c','#c45519','#00825e','#733ead','#a92c5a','#968103','#009cbc','#ba3528','#606730','#116235','#b544a5','#282828')):
                    name = short+'_'+mode
                    if name not in groups:
                        continue
                    rows = list(aggregate(groups[name], idx))
                    if not rows:
                        raise ValueError('No common score range: '+name)
                    out.writerows((name,*row) for row in rows)
                    x,y,var,*_ = zip(*rows)
                    lo = [m-math.sqrt(v) for m,v in zip(y,var)]
                    hi = [m+math.sqrt(v) for m,v in zip(y,var)]
                    ax.fill_between(x,lo,hi,step='post',alpha=.14,color=color)
                    ax.step(x,y,where='post',label=label,color=color,lw=1.8)
                ax.set_title(title,loc='left',weight='bold')
                ax.set_xlabel(xlabel,fontsize=9)
                ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
                ax.tick_params(axis='x',labelsize=8)
                ax.set_xlim(left=0)
                ax.grid(alpha=.18)
                ax.legend(loc='best',frameon=False)
        panels[0].set_ylabel('Best negative mean tour length (higher is better)')
        fig.suptitle('TSP100   /   Mean of 3 independent runs ± 1 sample SD')
        fig.savefig(root/f'{prefix}three_run_{axis}.png',dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--version', choices=('base','rt','v2','v3','v4','v5','v6','v7','v8','v8plain','v9','v9u','v9b'))
    args = parser.parse_args()
    if args.final or args.version:
        final_charts(args.root,args.version)
    else:
        compare(args.root)
