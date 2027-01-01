"""Plot comparable prefixes. Never count an unfinished sample or a partial JSON line."""
import argparse
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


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
        points.append((order, total, best))
        total += row['tokens']
    return points, dict(prefix=len(points), returned=len(rows), valid=valid,
                        tokens=total, best=best, zero_usage=sum(r['tokens']==0 for r in rows.values()))


def compare(root):
    runs, report = {}, {}
    names = {'ds':'DeepSeek', 'gpt':'GPT-4o-mini'}
    for short, model in names.items():
        for mode in ('base', 'rt'):
            key = short+'_'+mode
            path = root/(key+'.jsonl')
            if path.exists():
                points, report[key] = history(path)
                if points and points[-1][2] is not None:
                    runs[key] = points
    for short in names:
        keys = [short+'_base', short+'_rt']
        if not all(key in runs for key in keys):
            continue
        for idx, axis in enumerate(('sample','token')):
            limit = min(runs[k][-1][idx] for k in keys)
            scores = [next((p[2] for p in reversed(runs[k]) if p[idx] <= limit),None) for k in keys]
            if None not in scores:
                report[short+'_'+axis] = dict(budget=limit, base=scores[0], rt=scores[1],
                                              gain_pct=100*(scores[1]-scores[0])/abs(scores[0]))
    if not runs:
        raise ValueError('No completed valid prefixes')
    for idx, axis in enumerate(('sample','token')):
        fig, ax = plt.subplots(figsize=(10,5.6),layout='constrained')
        for key, points in runs.items():
            short, mode = key.split('_')
            x, y = zip(*[(p[idx], p[2]) for p in points if p[2] is not None])
            color = '#126a9c' if short == 'ds' else '#c45519'
            label = names[short] + (' · EoH+RT' if mode=='rt' else ' · EoH')
            ax.step(x,y,where='post',label=label,color=color,lw=2,ls='-' if mode=='rt' else '--')
            ax.scatter(x[-1],y[-1],color=color,s=24)
        finished = len(runs)==4 and all(len(v)==1000 for v in runs.values())
        ax.set_title('TSP100   /   Best training score'+('' if finished else '   ·   In progress'),loc='left')
        ax.set_ylabel('Negative mean tour length  (higher is better)')
        ax.set_xlabel('Sample order' if not idx else 'Reported tokens before sample (including reflection)')
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.legend(loc='lower right',frameon=False)
        ax.grid(alpha=.18)
        fig.savefig(root/f'score_{axis}.png',dpi=170)
        plt.close(fig)
    (root/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    compare(parser.parse_args().root)
