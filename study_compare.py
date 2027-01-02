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
        for mode in ('base', 'rt', 'v2', 'v3', 'v4','v5','v6','v7','v8','v8plain','v9','v9u','v9b','v10','v11','v12','v13'):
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
    for short, mode in [(s,m) for s in names for m in ('rt','v2','v3','v4','v5','v6','v7','v8','v8plain','v9','v9u','v9b','v10','v11','v12','v13')]:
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


def matched_metrics(base, variant, *, token_limit=None):
    """One token cutoff shared by all six runs of a model/variant pair."""
    trials = base + variant
    if len(base) != 3 or len(variant) != 3 or any(len(t) != 1000 for t in trials):
        raise ValueError('Need two complete triplets')
    result = {}
    for idx, axis in [(0,'sample'),(3,'token')]:
        cutoff = min(t[-1][idx] for t in trials)
        if idx == 3 and token_limit is not None:
            cutoff = min(cutoff, token_limit)
        scores = [next((p[2] for p in reversed(t) if p[idx] <= cutoff),None) for t in trials]
        if None in scores:
            raise ValueError('No overlapping valid scores at cutoff')
        a,b = statistics.mean(scores[:3]),statistics.mean(scores[3:])
        result[axis] = dict(cutoff=cutoff, baseline=a, variant=b,
                            gain_pct=100*(b-a)/abs(a), scores=scores,
                            base_variance=statistics.variance(scores[:3]),
                            variant_variance=statistics.variance(scores[3:]))
    return result


MAIN = ('v9b','v9u','v9')


def reflection_metrics(groups, pending=False):
    modes = MAIN + (("v10",) if pending else ())
    expected = {model+'_'+mode for model in ('ds','gpt') for mode in modes}
    if set(groups) != expected:
        raise ValueError('Require only matched full-function EoH groups')
    limit = min(t[-1][3] for batch in groups.values() for t in batch)
    pairs = [('v9','v9b'),('v9u','v9b'),('v9','v9u')]
    if pending:
        pairs.extend(('v10', ref) for ref in MAIN)
    return {m+'_'+v+'_vs_'+b: matched_metrics(groups[m+'_'+b],groups[m+'_'+v],token_limit=limit)
            for m in ('ds','gpt') for v,b in pairs}


def optional_metrics(groups, models):
    expected = {m+'_'+v for m in models for v in ('v10','v11')}
    if set(groups) != expected or any(len(g)!=3 or any(len(t)!=1000 for t in g)
                                      for g in groups.values()):
        raise ValueError('Expected complete v10 and v11 triplets')
    limit = min(t[-1][3] for batch in groups.values() for t in batch)
    return {m+'_v11_vs_v10': matched_metrics(groups[m+'_v10'],groups[m+'_v11'],
                                             token_limit=limit) for m in models}


def reuse_metrics(groups):
    models = ('ds','gpt')
    expected = {m+'_'+v for m in models for v in ('v9b','v11','v13')}
    if set(groups) != expected or any(len(batch)!=3 or any(len(t)!=1000 for t in batch)
                                      for batch in groups.values()):
        raise ValueError('Require all 18 completed baseline, optional and reuse trials')
    limit = min(t[-1][3] for batch in groups.values() for t in batch)
    return {f'{m}_{b}_vs_{a}': matched_metrics(groups[m+'_'+a],groups[m+'_'+b],token_limit=limit)
            for m in models for a,b in [('v9b','v11'),('v9b','v13'),('v11','v13')]}


def by_sample_cost(trials):
    """Align by sample order and keep each run's entire cumulative cost."""
    if len(trials)!=3 or any(len(t)!=1000 for t in trials):
        raise ValueError('Expected three complete runs')
    for i,points in enumerate(zip(*trials),1):
        if any(p[0]!=i for p in points):
            raise ValueError('Noncontiguous sample order')
        scores = [p[2] for p in points]
        costs = [p[3] for p in points]
        valid = None not in scores
        yield (statistics.mean(costs),statistics.mean(scores) if valid else None,
               statistics.variance(scores) if valid else None,*scores,i,*costs)


def full_score_scale(ax, series, low, high):
    """Expand the convergence region continuously, keeping both tails visible."""
    import numpy as np
    bottom = min(min(s[2]) for s in series)
    top = max(max(s[3]) for s in series)
    pad = max(.025,.09*(high-low))
    left, right = low-pad, high+pad
    bounds = [min(bottom-pad,left-pad), left, right, max(top+pad,right+pad)]
    width = right-left
    pos = [-min(.40,(left-bounds[0])/width),0.,1.,1+min(.32,(bounds[3]-right)/width)]
    # Extrapolate rather than clip outside the data extent.
    def transform(x, a, b):
        j = np.clip(np.searchsorted(a,x)-1,0,2)
        a,b = np.asarray(a),np.asarray(b)
        return b[j]+(x-a[j])*(b[j+1]-b[j])/(a[j+1]-a[j])
    ax.set_yscale('function',functions=(lambda x:transform(x,bounds,pos),
                                        lambda x:transform(x,pos,bounds)))
    ticks = []
    for i in (1,0,2):
        for v in np.linspace(bounds[i],bounds[i+1],7 if i==1 else 4):
            t = round(float(v),3)
            if bounds[0]<=t<=bounds[-1] and all(abs(transform(t,bounds,pos)-transform(u,bounds,pos))>.085 for u in ticks):
                ticks.append(t)
    ax.set_yticks(sorted(ticks))
    ax.set_ylim(*transform(np.array([pos[0]-.04,pos[-1]+.04]),pos,bounds))
    assert ax.get_ylim()[0] < bottom and ax.get_ylim()[1] > top


def final_charts(root, version=None, pending=False, model=None, optional=False, study=False, reuse=False, adaptive=False, original=None, trees=False, tree_pair=None):
    if model and not (version or optional or study or tree_pair):
        raise ValueError('Matched comparisons require both models')
    models = (model,) if model else ('ds','gpt')
    modes = MAIN + (("v10",) if pending else ())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter
    groups = {}
    prefix = version+'_' if version else ('pending_' if pending else 'reflection_')
    if optional:
        modes = ('v10','v11')
        prefix = 'optional_'
    if study:
        modes = ('v9b','v9u','v9','v10','v11','v12')
        prefix = 'study_'
    if reuse:
        modes = ('v9b','v11','v13')
        prefix = 'reuse_'
    if adaptive:
        modes = ('v9b','v9','v10','v11','v12','v13')
        prefix = 'adaptive_'
    if trees:
        modes = ('v9b','v14','v15','v16','v17')
        prefix = 'trees_'
    if tree_pair:
        modes = ('v9b',tree_pair)
        prefix = tree_pair+'_vs_v9b_'
    if original:
        modes = ('base','v9b','v9','v13')
        prefix = 'sensitivity_'
    if model:
        prefix = model+'_'+prefix
    for short in models:
        for mode in ((version,) if version else modes):
            name = short+'_'+mode
            source = original if original and mode == 'base' else root
            trials = [history(source/(name+suffix+'.jsonl')) for suffix in ('','_r2','_r3')]
            if any(r['prefix'] != 1000 or r['best'] is None for _,r in trials):
                raise ValueError('Incomplete triplet: '+name)
            if any(r['zero_usage'] for _,r in trials):
                raise ValueError('Review missing token usage before comparison: '+name)
            groups[name] = [t for t,_ in trials]
    if not version:
        if original:
            limit = min(t[-1][3] for batch in groups.values() for t in batch)
            metrics = {f'{m}_{v}_vs_{b}': matched_metrics(groups[m+'_'+b],groups[m+'_'+v],token_limit=limit)
                       for m in models for b in ('base','v9b') for v in ('v9','v13')}
        elif reuse:
            metrics = reuse_metrics(groups)
        elif study or adaptive or trees or tree_pair:
            limit = min(t[-1][3] for batch in groups.values() for t in batch)
            metrics = {m+'_'+v+'_vs_v9b': matched_metrics(groups[m+'_v9b'], groups[m+'_'+v], token_limit=limit)
                       for m in models for v in modes[1:]}
        else:
            metrics = optional_metrics(groups,models) if optional else reflection_metrics(groups, pending)
        (root/(prefix+'metrics.json')).write_text(json.dumps(metrics,indent=2), encoding='utf8')
    for idx in (0,3,4):
        full_cost = idx==4
        axis, xlabel = AXES[3 if full_cost else idx]
        if idx==3:
            axis = 'token_matched'
        if full_cost:
            xlabel = 'Mean cumulative tokens at the same sample order (1–1,000)'
        fig, (overview, detail) = plt.subplots(2,len(models),figsize=(8 if model else 14,8),
                                      layout='constrained',sharey=False,squeeze=False,
                                      gridspec_kw={'height_ratios':[1,2.3]})
        panels = overview
        with (root/f'{prefix}three_run_{axis}.csv').open('w',newline='',encoding='utf8') as f:
            out = csv.writer(f)
            extra = ['sample_order','tokens_1','tokens_2','tokens_3'] if full_cost else []
            out.writerow(['group','budget','mean','sample_variance','run_1','run_2','run_3']+extra)
            for ax,zoom,short in zip(panels,detail,models):
                title = {'ds':'DeepSeek','gpt':'GPT-4o-mini'}[short]
                zoom_data = []
                for mode,label,color in zip(('base','rt','v2','v3','v4','v5','v6','v7','v8','v8plain','v9','v9u','v9b','v10','v11','v12','v13','v14','v15','v16','v17'),('EoH','RT v1','RT v2','RT v3','RT v4 + rollout','RT v5 + vector','RT v6 + cap','RT v7 + discount','RT v8 insertion','v8 without hint','v9 adaptive','v9 uniform','EoH drained','v10 pending-aware','v11 optional reflection','v12 outcome memory','v13 reuse','v14','v15','v16','v17'),
                                            ('#555c6d','#126a9c','#c45519','#00825e','#733ead','#a92c5a','#968103','#009cbc','#ba3528','#606730','#116235','#b544a5','#282828','#176cba','#a74818','#7043bc','#00847b','#176cba','#a74818','#00847b','#7846b0')):
                    name = short+'_'+mode
                    if name not in groups:
                        continue
                    if not version:
                        label = {'base':'EoH initial', 'v9b':'EoH v9b', 'v9u':'v9u · Uniform reflection',
                                 'v9':'v9 · Adaptive reflection', 'v10':'v10 · Pending-aware reflection',
                                 'v11':'v11 · Optional reflection','v12':'v12 outcome memory','v13':'v13 reuse',
                                 'v14':'v14 · Tree, record','v15':'v15 · Tree, novelty',
                                 'v16':'v16 · Tree, distinct','v17':'v17 · Distinct + novelty'}[mode]
                    rows = list(by_sample_cost(groups[name]) if full_cost else aggregate(groups[name], idx))
                    if not version and idx == 3:
                        limit = next(iter(metrics.values()))['token']['cutoff']
                        rows = [r for r in rows if r[0] <= limit]
                        if rows and rows[-1][0] < limit:
                            rows.append((limit,*rows[-1][1:]))
                    if not rows:
                        raise ValueError('No common score range: '+name)
                    out.writerows((name,*row) for row in rows)
                    if full_cost:
                        rows = [r for r in rows if r[1] is not None]
                    x,y,var,*_ = zip(*rows)
                    lo = [m-math.sqrt(v) for m,v in zip(y,var)]
                    hi = [m+math.sqrt(v) for m,v in zip(y,var)]
                    ax.fill_between(x,lo,hi,step='post',alpha=.14,color=color)
                    ax.step(x,y,where='post',label=label,color=color,lw=1.8)
                    zoom_data.append((x,y,lo,hi,color,label))
                # Keep the entire horizontal budget. Fit each model independently
                # to its late scores and their uncertainty, retaining an overview.
                right = max(x[-1] for x,*_ in zoom_data)
                if full_cost:
                    # Each dot marks the triplet's mean total cost, without extrapolation.
                    for x,y,lo,hi,color,label in zoom_data:
                        for panel in (ax,zoom):
                            panel.scatter(x[-1],y[-1],s=30,color=color,edgecolors='white',linewidths=.6,zorder=5)
                    right *= 1.03
                low, high = math.inf, -math.inf
                for x,y,lo,hi,color,label in zoom_data:
                    i = max(0,bisect_right(x,.65*right)-1)
                    low, high = min(low,min(lo[i:])), max(high,max(hi[i:]))
                    zoom.fill_between(x,lo,hi,step='post',alpha=.10,color=color)
                    zoom.step(x,y,where='post',color=color,lw=2,label=label)
                full_score_scale(zoom,zoom_data,low,high)
                zoom.set_title(f'{title}   /   Full range · nonlinear score scale',loc='left',fontsize=11)
                zoom.set_xlim(0,right)
                zoom.set_xlabel(xlabel,fontsize=9)
                zoom.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
                zoom.tick_params(axis='x',labelsize=8)
                zoom.grid(alpha=.22)
                ax.set_title(title+'   /   Linear score scale',loc='left',weight='bold')
                ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
                ax.tick_params(axis='x',labelsize=8)
                ax.set_xlim(0,right)
                ax.grid(alpha=.18)
                ax.legend(loc='upper center',bbox_to_anchor=(.5,-.14),frameon=False,fontsize=9,ncol=2 if len(zoom_data)>3 else len(zoom_data))
        fig.supylabel('Best negative mean tour length (higher is better)',fontsize=11)
        fig.suptitle('TSP100   /   Mean of 3 independent runs ± 1 sample SD'+
                     ('   /   Dots mark sample 1,000' if full_cost else ''))
        fig.savefig(root/f'{prefix}three_run_{axis}.png',dpi=180)
        plt.close(fig)
    selected = (version,) if version else modes
    fig,axes = plt.subplots(len(selected),len(models),squeeze=False,layout='constrained',
                            figsize=(7*len(models),3.25*len(selected)))
    for col,m in enumerate(models):
        xmax = max(t[-1][3] for v in selected for t in groups[m+'_'+v])
        for row,v in enumerate(selected):
            ax = axes[row,col]
            series = []
            for j,t in enumerate(groups[m+'_'+v],1):
                x,y = zip(*[(p[3],p[2]) for p in t if p[2] is not None])
                series.append((x,y,y,y))
                line, = ax.step(x,y,where='post',label=f'Run {j}   {x[-1]:,}',lw=1.6)
                ax.scatter(x[-1],y[-1],color=line.get_color(),s=26,zorder=4)
            late = [v0 for _,y,*_ in series for v0 in y[int(.65*len(y)):]]
            full_score_scale(ax,series,min(late),max(late))
            ax.set_xlim(0,xmax*1.035)
            ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
            ax.tick_params(labelsize=8)
            ax.grid(alpha=.2)
            ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.11),fontsize=8,frameon=False)
            ax.set_title(('DeepSeek' if m=='ds' else 'GPT-4o-mini')+'   /   '+v,loc='left',weight='bold')
    fig.suptitle('TSP100   /   Individual runs through sample 1,000   /   Full nonlinear score scale')
    fig.supxlabel('Cumulative input + output tokens including reflection')
    fig.supylabel('Best negative mean tour length')
    fig.savefig(root/f'{prefix}individual_tokens.png',dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--model', choices=('ds','gpt'), help='Single model for --version, --optional or --study')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--pending', action='store_true')
    selection.add_argument('--study', action='store_true', help='Compare v9 through v12 to v9b')
    selection.add_argument('--reuse', action='store_true', help='Compare v9b, v11 and v13 on both models')
    selection.add_argument('--adaptive', action='store_true', help='Compare all five adaptive variants to EoH on both models')
    selection.add_argument('--optional', action='store_true', help='Compare v11 against v10')
    selection.add_argument('--trees', action='store_true', help='Compare four adaptive tree variants to v9b')
    selection.add_argument('--tree-pair', choices=('v14','v15','v16','v17'))
    selection.add_argument('--final', action='store_true')
    selection.add_argument('--original',type=Path,help='Directory of original EoH trials for baseline sensitivity')
    selection.add_argument('--version', choices=('base','rt','v2','v3','v4','v5','v6','v7','v8','v8plain','v9','v9u','v9b','v10','v11','v12','v13'))
    args = parser.parse_args()
    if args.model and not (args.version or args.optional or args.study or args.tree_pair):
        parser.error('--model requires --version, --optional, --study or --tree-pair')
    if args.final or args.version or args.pending or args.optional or args.study or args.reuse or args.adaptive or args.original or args.trees or args.tree_pair:
        final_charts(args.root,args.version,args.pending,args.model,args.optional,args.study,args.reuse,args.adaptive,args.original,args.trees,args.tree_pair)
    else:
        compare(args.root)
