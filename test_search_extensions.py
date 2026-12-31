import unittest
from weighted_search import dijkstra
from grid_astar import astar
from topological_search import topological_order
from graph_coloring import color_graph

class SearchTests(unittest.TestCase):
    def test_dijkstra(self):
        self.assertEqual(dijkstra({"a":[("b",5),("c",1)],"c":[("b",1)]},"a","b"),(2,["a","c","b"]))
        self.assertIsNone(dijkstra({}, "a", "b"))
        with self.assertRaises(ValueError):
            dijkstra({"a":[("b",-1)]}, "a","b")
    def test_dijkstra_iterators_and_invalid_weights(self):
        graph = {"a": iter([("b", 4), ("c", 1)]), "c": iter([("b", 1)])}
        self.assertEqual(dijkstra(graph, "a", "b"), (2, ["a", "c", "b"]))
        for weight in (float("nan"), float("inf"), "1"):
            with self.assertRaises(ValueError):
                dijkstra({"a": [("b", weight)]}, "a", "b")
    def test_astar(self):
        grid = [[0,1,0],[0,0,0]]
        self.assertEqual(len(astar(grid,(0,0),(0,2))),5)
        self.assertIsNone(astar([[0,1,0]],(0,0),(0,2)))
    def test_astar_coordinate_contract(self):
        self.assertEqual(astar([[0, 0]], [0, 0], [0, 1]), [(0, 0), (0, 1)])
        self.assertIsNone(astar([[0]], (0, 0), (1, 0)))
        for malformed in ((0.0, 0), (0,), "00"):
            with self.assertRaises(ValueError):
                astar([[0]], malformed, (0, 0))
    def test_topological(self):
        self.assertEqual(topological_order({"a":["b"],"b":["c"]}),["a","b","c"])
        with self.assertRaises(ValueError):
            topological_order({"a":["b"],"b":["a"]})
    def test_coloring(self):
        triangle = {"a":["b","c"],"b":["c"]}
        self.assertIsNone(color_graph(triangle, [1,2]))
        self.assertEqual(len(set(color_graph(triangle,[1,2,3]).values())),3)

if __name__ == "__main__":
    unittest.main()
