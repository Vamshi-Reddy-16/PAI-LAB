# Principles of Artificial Intelligence — Lab

> A collection of Python implementations of foundational AI algorithms and problem-solving exercises.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![Academic](https://img.shields.io/badge/Academic-Lab-64748b?style=flat-square)

## Experiments

| Source file | Topic |
| --- | --- |
| [8_puz.py](./8_puz.py) | Eight-puzzle problem |
| [constraintsatisfaction.py](./constraintsatisfaction.py) | Constraint satisfaction |
| [tictactoegame.py](./tictactoegame.py) | Tic-tac-toe |
| [waterjugbfs.py](./waterjugbfs.py) | Water jug problem — breadth-first search |
| [waterjugdfs.py](./waterjugdfs.py) | Water jug problem — depth-first search |
| [waterjugmemo.py](./waterjugmemo.py) | Water jug problem — memoization exercise |
| [exp8and9.py](./exp8and9.py) | Lab experiments 8 and 9 |

## Getting started

```bash
git clone https://github.com/Vamshi-Reddy-16/PAI-LAB.git
cd PAI-LAB
python waterjugbfs.py
```

Inspect each script for its inputs and dependencies before running it. The repository also contains screenshots and reference images from lab work.

## Scope

Academic practice implementations; not a production AI library.

## Additional AI search exercises

- `weighted_search.dijkstra(graph, start, goal)` returns cost and path for nonnegative weighted edges.
- `grid_astar.astar(grid, start, goal)` returns a shortest four-connected path on a binary obstacle grid.
- `topological_search.topological_order(graph)` orders dependencies or raises on cycles.
- `graph_coloring.color_graph(graph, colors)` uses backtracking and minimum remaining values.

Run `python -m unittest test_search_extensions -v`. These standalone exercises do not modify the original lab scripts.

## Verification

Run `python -m unittest discover -v` for BFS, DFS, Dijkstra, A*, coloring and topological-order regressions. The BFS implementation applies the GCD reachability test before traversing states; these exercises remain educational rather than a production search engine.
