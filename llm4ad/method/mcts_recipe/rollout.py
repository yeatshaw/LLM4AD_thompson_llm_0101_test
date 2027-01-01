"""Shared one-step rollout with an evolved continuation policy for TSP."""
import ast
import inspect
import textwrap
import json
import math
import re


def policy(current_node, destination_node, unvisited_nodes, distance_matrix):
    import numpy as np
    u = unvisited_nodes
    if len(u) == 1:
        return int(u[0])
    d = distance_matrix[current_node, u]
    depot = distance_matrix[destination_node, u]
    block = distance_matrix[np.ix_(u, u)]
    mean = block.mean(axis=1)
    np.fill_diagonal(block, np.inf)
    near = block.min(axis=1)
    progress = 1 - len(u) / len(distance_matrix)
    scale = max(1e-12, float(np.mean(near)))
    bias = 0 * near
    offset = np.zeros(len(distance_matrix))
    offset[u] = np.clip(bias, -2 * scale, 2 * scale)
    if not np.isfinite(offset).all():
        raise ValueError('nonfinite bias')
    edges = distance_matrix + offset
    shortlist = u[np.argsort(d, kind='stable')[:4]]
    costs = []
    for first in shortlist:
        left = np.zeros(len(distance_matrix), dtype=bool)
        left[u] = True
        here = first
        total = distance_matrix[current_node, first]
        for _ in range(len(u)-1):
            left[here] = False
            nxt = np.argmin(np.where(left, edges[here], np.inf))
            total += distance_matrix[here,nxt]
            here = nxt
        costs.append(total + distance_matrix[here, destination_node])
    return int(shortlist[np.argmin(costs)])


def expression(body):
    for line in body.splitlines():
        if line.strip().startswith('weights = '):
            return line.strip()[10:]
    for line in body.splitlines():
        if line.strip().startswith('bias = '):
            return line.strip()[7:][:260]
    return 'no rollout yet'


def vector_prompt(refs, ranked, hint, order, operator):
    history = []
    for f in list(refs)+list(ranked):
        code = expression(f.body)
        if code.startswith('[') and code not in [r[0] for r in history]:
            history.append((code, f.score))
    text = '\n'.join(f'{v} -> {s:.5f}' for v,s in history[:6]) or 'No parameter history yet.'
    lens = ('depot','periphery','isolation','late depot','late periphery')[(order-1)%5]
    edit = 'Explore a fresh combination' if operator == 'e1' else 'Refine one of the best'
    return f"""TSP greedy rollout. Maximize score (negative mean tour length).
For a simulated next edge we subtract a*depot distance + b*mean distance
to remaining cities + c*nearest neighbor distance. Positive weights visit
outlying cities earlier. Coefficients a,b shift by p,q times visited fraction.
History [a,b,c,p,q] -> score:
{text}
Reflection: {hint}
{edit}. Try varying {lens}. Avoid duplicates. Favor modest weights
(a+b near 0.5 initially). Reply ONLY with one JSON array of 5 decimal
numbers in [-1,1], in order [a,b,c,p,q]."""


def vector_body(response):
    match = re.search(r'\[[^\[\]]{1,180}\]', response)
    if not match:
        raise ValueError('missing vector')
    values = json.loads(match.group())
    if len(values) != 5 or not all(type(v) in (int,float) and math.isfinite(v) and abs(v)<=1 for v in values):
        raise ValueError('expected five finite weights in [-1,1]')
    src = inspect.getsource(policy).split('\n',1)[1]
    code = f"""    weights = {values}
    a,b,c,p,q = weights
    raw = -(a+p*progress)*depot - (b+q*progress)*mean - c*near
    bias = raw - np.mean(raw)"""
    return src.replace('    bias = 0 * near',code)


def compile_body(body):
    """Restrict the editable part to a single vector expression."""
    statements = ast.parse(textwrap.dedent(body)).body
    if len(statements) != 1 or not isinstance(statements[0], ast.Return):
        raise ValueError('expected one return')
    expr = statements[0].value
    permitted = {'d','depot','mean','near','progress','scale','np'}
    ops = {'abs','sqrt','log1p','tanh','clip','maximum','minimum','mean','where','exp'}
    nodes = list(ast.walk(expr))
    if len(nodes) > 100:
        raise ValueError('expression too long')
    for n in nodes:
        if isinstance(n, ast.Name) and n.id not in permitted:
            raise ValueError('unknown input')
        if isinstance(n, ast.Attribute) and not (
                isinstance(n.value, ast.Name) and n.value.id == 'np' and n.attr in ops):
            raise ValueError('unsupported operation')
        if isinstance(n, ast.Call) and not isinstance(n.func, ast.Attribute):
            raise ValueError('only NumPy calls')
        if isinstance(n, ast.Constant) and (type(n.value) not in (int,float) or abs(n.value)>10000):
            raise ValueError('expected small numeric constants')
        if not isinstance(n,(ast.BinOp,ast.UnaryOp,ast.Name,ast.Attribute,ast.Load,
                             ast.Call,ast.Compare,ast.cmpop,ast.Constant,ast.Add,ast.Sub,
                             ast.Mult,ast.Div,ast.UAdd,ast.USub)):
            raise ValueError('unsupported expression')
    src = inspect.getsource(policy).split('\n',1)[1]
    return src.replace('bias = 0 * near', 'bias = '+ast.unparse(expr))


def prompt(refs, hint, operator):
    parents = '\n'.join(f'{r.score:.5f}: {expression(r.body)}' for r in refs)
    change = 'Invent a different feature combination.' if operator=='e1' else 'Refine the stronger policy.'
    return f"""Minimize closed Euclidean TSP length. We try the 4 nearest first cities,
then complete each tour greedily minimizing edge length + bias[next]. The bias
is computed ONCE for that rollout. Actual tour costs decide the first city.
Negative bias visits a city earlier. A constant has no effect. Bias clipped to ±2 scale.
Vectors: d=distance to current, depot=distance to start, mean=mean distance to
unvisited, near=nearest other unvisited. Scalars: progress=visited fraction,
scale=average near. Parent scores (higher better) and biases:
{parents}
Reflection: {hint}
{change} Use only + - * /, comparisons, and np.abs/sqrt/log1p/tanh/clip/maximum/minimum/mean/where/exp.
Use a small distance-valued correction. Return exactly this format, keeping braces.
Replace example return with ONE expression. No other statements.
thought: {{short reason}}
```python
def select_next_node(current_node, destination_node, unvisited_nodes, distance_matrix):
    return -0.1 * near
```"""
