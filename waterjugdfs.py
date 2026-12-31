class Node:
    def __init__(self, state, parent):
        self.state = state
        self.parent = parent

    def get_child_nodes(self, capacities):
        a, b = self.state
        max_a, max_b = capacities
        children = []

        # Fill Jug A
        children.append(Node((max_a, b), self))

        # Fill Jug B
        children.append(Node((a, max_b), self))

        # Empty Jug A
        children.append(Node((0, b), self))

        # Empty Jug B
        children.append(Node((a, 0), self))

        # Pour A → B
        if a + b >= max_b:
            children.append(Node((a - (max_b - b), max_b), self))
        else:
            children.append(Node((0, a + b), self))

        # Pour B → A
        if a + b >= max_a:
            children.append(Node((max_a, b - (max_a - a)), self))
        else:
            children.append(Node((a + b, 0), self))

        return children


def dfs(start_state, goal_state, capacities):
    if any(len(state) != 2 or any(type(v) is not int or v < 0 for v in state)
           for state in (start_state, goal_state, capacities)):
        raise ValueError("States and capacities must be nonnegative integer pairs")
    start_state, goal_state, capacities = map(tuple, (start_state, goal_state, capacities))
    if any(v > limit for state in (start_state, goal_state) for v, limit in zip(state, capacities)):
        raise ValueError("Jug state exceeds capacity")
    start_node = Node(start_state, None)
    visited = {start_state}
    stack = [start_node]

    while stack:
        node = stack.pop()

        if node.state == goal_state:
            path = []
            while node:
                path.append(node.state)
                node = node.parent
            path.reverse()
            return path

        for child in node.get_child_nodes(capacities):
            if child.state not in visited:
                visited.add(child.state)
                stack.append(child)

    return None


if __name__ == "__main__":
    start_state = (0, 0)

    a, b = map(int, input("Enter the capacities of jugs: ").split())
    c, d = map(int, input("Enter the goal state: ").split())

    goal_state = (c, d)
    capacities = (a, b)

    path = dfs(start_state, goal_state, capacities)
    print("Solution Path:", path)
