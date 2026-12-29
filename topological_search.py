"""Kahn's topological sorting algorithm."""
from collections import deque

def topological_order(graph):
    adjacency = {node: tuple(dict.fromkeys(edges)) for node, edges in graph.items()}
    for edges in list(adjacency.values()):
        for child in edges:
            adjacency.setdefault(child, ())
    incoming = dict.fromkeys(adjacency, 0)
    for edges in adjacency.values():
        for child in edges:
            incoming[child] += 1
    ready = deque(node for node in incoming if incoming[node] == 0)
    answer = []
    while ready:
        node = ready.popleft()
        answer.append(node)
        for child in adjacency[node]:
            incoming[child] -= 1
            if incoming[child] == 0:
                ready.append(child)
    if len(answer) != len(adjacency):
        raise ValueError("Graph contains a directed cycle")
    return answer
