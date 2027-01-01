"""Non-LLM control for the TSP rollout variant, following Bertsekas et al. (1997)."""


def select_next_node(current_node, destination_node, unvisited_nodes, distance_matrix):
    import numpy as np
    u = unvisited_nodes
    if len(u) == 1:
        return int(u[0])
    d = distance_matrix[current_node, u]
    shortlist = u[np.argsort(d, kind='stable')[:4]]
    costs = []
    for first in shortlist:
        left = np.zeros(len(distance_matrix), dtype=bool)
        left[u] = True
        here = first
        total = distance_matrix[current_node, first]
        for _ in range(len(u)-1):
            left[here] = False
            row = distance_matrix[here]
            nxt = np.argmin(np.where(left, row, np.inf))
            total += row[nxt]
            here = nxt
        costs.append(total + distance_matrix[here, destination_node])
    return int(shortlist[np.argmin(costs)])


if __name__ == '__main__':
    import argparse
    import pickle
    import time
    import numpy as np
    from llm4ad.task.optimization.tsp_construct import TSPEvaluation
    parser = argparse.ArgumentParser()
    parser.add_argument('training_set')
    args = parser.parse_args()
    with open(args.training_set, 'rb') as f:
        rows = pickle.load(f)
    start = time.perf_counter()
    lengths = [TSPEvaluation._evaluate_data(select_next_node,r[:2]) for r in rows]
    print(len(lengths), -np.mean(lengths), time.perf_counter()-start)
