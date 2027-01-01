"""Construct a path by insertion, exposing one valid next city per call."""
import inspect
from .rollout import expression, vector_body


def policy(current_node, destination_node, unvisited_nodes, distance_matrix):
    import numpy as np
    weights = [1, 0, 0, 0, 0]
    u = np.sort(unvisited_nodes)
    if not len(u):
        return int(destination_node)
    memo = getattr(select_next_node, '_path', None)
    if memo is not None:
        matrix, path = memo
        pos = len(path) - len(u) - 2
        if (pos > 0 and path[pos] == current_node and path[-1] == destination_node
                and np.array_equal(u, np.sort(path[pos+1:-1]))
                and np.array_equal(matrix, distance_matrix)):
            return int(path[pos+1])
    a,b,c,p,q = weights
    D = distance_matrix
    path = np.array([current_node, destination_node], dtype=int)
    separation = np.minimum(D[u,current_node], D[u,destination_node])
    initial = len(u)
    while len(u):
        left, right = path[:-1], path[1:]
        fee = D[u[:,None],left] + D[u[:,None],right] - D[left,right]
        if len(left) <= 2 and current_node == destination_node:
            i = np.argmax(separation)
        elif len(left) == 1:
            i = np.argmax(separation)
        else:
            pair = np.partition(fee, 1, axis=1)[:,:2]
            regret = pair[:,1] - pair[:,0]
            progress = 1 - len(u)/initial
            priority = ((a+p*progress)*separation + (b+q*progress)*regret
                        - c*pair[:,0])
            i = np.argmax(priority)
        city = u[i]
        path = np.insert(path, np.argmin(fee[i])+1, city)
        keep = u != city
        u = u[keep]
        separation = np.minimum(separation[keep], D[u,city])
    select_next_node._path = (D.copy(), path)
    return int(path[1])


def insertion_body(response):
    # Reuse the same bounded five-parameter grammar as the rollout trials.
    weights = expression(vector_body(response))
    return inspect.getsource(policy).split('\n',1)[1].replace(
        'weights = [1, 0, 0, 0, 0]', 'weights = '+weights)


DESCRIPTION = """Build a closed Euclidean TSP tour by inserting each city at its cheapest gap.
Choose the city MAXIMIZING (a+p*t)*separation + (b+q*t)*regret - c*fee.
Separation is distance to nearest tour city. Regret is second cheapest minus
cheapest insertion cost. Fee is cheapest insertion cost. t is fraction inserted."""


def insertion_prompt(refs, ranked, hint, order, operator):
    history = {}
    for f in list(refs)+list(ranked):
        code = expression(f.body)
        if code.startswith('['):
            history[code] = f.score
    text = '\n'.join(f'{v} -> {s:.6f}' for v,s in list(history.items())[:6])
    focus = ('separation','regret','fee','late separation','late regret')[(order-1)%5]
    edit = 'Explore a new mixture' if operator == 'e1' else 'Refine the best mixture'
    return f"""TSP insertion. Maximize negative mean length.
{DESCRIPTION}
History of [a,b,c,p,q] and scores:
{text}
{hint}
{edit}. Vary {focus}. Avoid proportional duplicates.
Return ONLY a JSON array of five numbers in [-1,1] in order a,b,c,p,q."""
