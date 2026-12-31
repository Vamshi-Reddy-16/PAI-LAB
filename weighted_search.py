"""Shortest path on a finite adjacency mapping with nonnegative weights."""
from heapq import heappop, heappush
from itertools import count
from math import isfinite

def dijkstra(graph, start, goal):
    graph = {node: tuple(edges) for node, edges in graph.items()}
    for edges in graph.values():
        for _, weight in edges:
            try:
                valid = isfinite(weight) and weight >= 0
            except (TypeError, OverflowError):
                valid = False
            if not valid:
                raise ValueError("Edge weights must be finite and nonnegative")
    sequence = count()
    queue = [(0, next(sequence), start)]
    distances, parent = {start: 0}, {}
    while queue:
        cost, _, node = heappop(queue)
        if cost != distances[node]:
            continue
        if node == goal:
            path = [node]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return cost, path[::-1]
        for neighbor, weight in graph.get(node, ()):
            candidate = cost + weight
            if candidate < distances.get(neighbor, float("inf")):
                distances[neighbor] = candidate
                parent[neighbor] = node
                heappush(queue, (candidate, next(sequence), neighbor))
    return None
