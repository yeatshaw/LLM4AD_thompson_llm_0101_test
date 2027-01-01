"""Plot comparable prefixes. Never count an unfinished sample or a partial JSON line."""
import argparse
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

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
        for mode in ('base', 'rt', 'v2', 'v3'):
            key = short+'_'+mode
            path = root/(key+'.jsonl')
            if path.exists():
                points, report[key] = history(path)
                if points and points[-1][2] is not None:
                    runs[key] = points
    for short, mode in [(s,m) for s in names for m in ('rt','v2','v3')]:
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
    for idx, (axis, xlabel) in AXES.items():
        fig, panels = plt.subplots(1,2,figsize=(13,5.6),layout='constrained',sharey=True)
        for ax, model in zip(panels,names.values()):
            ax.set_title(model,loc='left',weight='bold')
        for key, points in runs.items():
            short, mode = key.split('_')
            x, y = zip(*[(p[idx], p[2]) for p in points if p[2] is not None])
            ax = panels[list(names).index(short)]
            color = {'base':'#555c6d','rt':'#126a9c','v2':'#c45519','v3':'#00825e'}[mode]
            label = {'base':'EoH','rt':'RT v1','v2':'RT v2','v3':'RT v3'}[mode]+f'   {y[-1]:.4f}   n={len(points)}'
            ax.step(x,y,where='post',label=label,color=color,lw=2,ls={'base':'--','rt':'-','v2':':','v3':'-'}[mode])
            ax.scatter(x[-1],y[-1],color=color,s=24)
        finished = len(runs)==8 and all(len(v)==1000 for v in runs.values())
        fig.suptitle('TSP100   /   Best training score'+('' if finished else '   ·   In progress'),fontsize=16)
        panels[0].set_ylabel('Negative mean tour length  (higher is better)')
        for ax in panels:
            ax.set_xlabel(xlabel, fontsize=9)
            ax.set_xlim(left=0)
            if not idx:
                ax.set_xlim(right=1020)
            ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
            if ax.lines:
                ax.legend(loc='lower right',frameon=False,fontsize=9)
            ax.grid(alpha=.18)
        fig.savefig(root/f'score_{axis}.png',dpi=170)
        plt.close(fig)
    (root/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    compare(parser.parse_args().root)
