from collections import deque


def shortest_path(jug1, jug2, target):
    """Return a shortest sequence of valid jug states, or None if unreachable."""
    if min(jug1, jug2, target) < 0:
        raise ValueError("Capacities and target must be non-negative")
    start = (0, 0)
    queue = deque([start])
    parent = {start: None}

    while queue:
        x, y = state = queue.popleft()
        if x == target or y == target:
            path = []
            while state is not None:
                path.append(state)
                state = parent[state]
            return path[::-1]

        pour1 = min(x, jug2 - y)
        pour2 = min(y, jug1 - x)
        neighbors = [
            (jug1, y), (x, jug2), (0, y), (x, 0),
            (x - pour1, y + pour1), (x + pour2, y - pour2),
        ]
        for next_state in neighbors:
            if next_state not in parent:
                parent[next_state] = state
                queue.append(next_state)
    return None


def water_jug(jug1, jug2, target):
    path = shortest_path(jug1, jug2, target)
    if path is None:
        print("Solution not possible")
    else:
        print("Solution Path:")
        for state in path:
            print(state)


if __name__ == "__main__":
    jug1 = int(input("Enter capacity of Jug1: "))
    jug2 = int(input("Enter capacity of Jug2: "))
    target = int(input("Enter target amount: "))
    water_jug(jug1, jug2, target)
