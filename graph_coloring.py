"""Backtracking graph coloring with an MRV variable heuristic."""

def color_graph(graph, colors):
    colors = tuple(dict.fromkeys(colors))
    if not colors:
        raise ValueError("Supply at least one color")
    adjacency = {node: set(neighbors) for node, neighbors in graph.items()}
    for node, neighbors in list(adjacency.items()):
        if node in neighbors:
            return None
        for neighbor in neighbors:
            adjacency.setdefault(neighbor, set()).add(node)
    assigned = {}
    def available(node):
        excluded = {assigned[n] for n in adjacency[node] if n in assigned}
        return [c for c in colors if c not in excluded]
    def visit():
        if len(assigned) == len(adjacency):
            return dict(assigned)
        choices = [(node, available(node)) for node in adjacency if node not in assigned]
        node, options = min(choices, key=lambda item: len(item[1]))
        for color in options:
            assigned[node] = color
            result = visit()
            if result is not None:
                return result
            del assigned[node]
        return None
    return visit()
