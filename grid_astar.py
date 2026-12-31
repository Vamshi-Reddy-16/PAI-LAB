"""A* for four-connected rectangular grids; 0 is free and 1 is blocked."""
from heapq import heappop, heappush

def astar(grid, start, goal):
    if not grid or not grid[0] or any(len(row) != len(grid[0]) for row in grid):
        raise ValueError("Grid must be rectangular and nonempty")
    if any(cell not in (0, 1) for row in grid for cell in row):
        raise ValueError("Grid must contain only 0 and 1")
    def coordinate(point):
        if not isinstance(point, (list, tuple)) or len(point) != 2 or any(type(v) is not int for v in point):
            raise ValueError("Coordinates must be integer row/column pairs")
        return tuple(point)
    start, goal = coordinate(start), coordinate(goal)
    def free(point):
        r, c = point
        return 0 <= r < len(grid) and 0 <= c < len(grid[0]) and grid[r][c] == 0
    def h(point):
        return abs(point[0]-goal[0]) + abs(point[1]-goal[1])
    if not free(start) or not free(goal):
        return None
    distances, parent = {start: 0}, {}
    queue = [(h(start), 0, start)]
    while queue:
        _, cost, node = heappop(queue)
        if cost != distances[node]:
            continue
        if node == goal:
            path = [node]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return path[::-1]
        r, c = node
        for nxt in ((r-1,c), (r+1,c), (r,c-1), (r,c+1)):
            if free(nxt) and cost+1 < distances.get(nxt, float("inf")):
                distances[nxt], parent[nxt] = cost+1, node
                heappush(queue, (cost+1+h(nxt), cost+1, nxt))
    return None
