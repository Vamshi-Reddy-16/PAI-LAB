"""Regression tests for BFS water-jug search.

Run from the repository root: python -m unittest -v test_waterjugbfs
"""
import unittest
from math import gcd
from waterjugbfs import shortest_path


class WaterJugTests(unittest.TestCase):
    def test_known_shortest_solution(self):
        path = shortest_path(4, 3, 2)
        self.assertEqual(path[0], (0, 0))
        self.assertIn(2, path[-1])
        self.assertEqual(len(path) - 1, 4)

    def test_unreachable(self):
        self.assertIsNone(shortest_path(2, 4, 3))
        self.assertIsNone(shortest_path(3, 5, 6))

    def test_zero_target(self):
        self.assertEqual(shortest_path(0, 0, 0), [(0, 0)])

    def test_large_impossible_inputs(self):
        self.assertIsNone(shortest_path(10**8, 10**8 - 2, 1))
        self.assertIsNone(shortest_path(0, 0, 1))
        self.assertEqual(shortest_path(0, 7, 7), [(0, 0), (0, 7)])

    def test_noninteger_input(self):
        for args in [(4.0, 3, 2), (True, 3, 2), (4, 3, "2")]:
            with self.assertRaises(ValueError):
                shortest_path(*args)

    def test_negative_input(self):
        for args in [(-1, 3, 2), (4, -1, 2), (4, 3, -1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                shortest_path(*args)

    def test_small_capacity_reachability_and_valid_moves(self):
        for a in range(1, 7):
            for b in range(1, 7):
                for target in range(max(a, b) + 2):
                    with self.subTest(a=a, b=b, target=target):
                        path = shortest_path(a, b, target)
                        reachable = target <= max(a, b) and target % gcd(a, b) == 0
                        if not reachable:
                            self.assertIsNone(path)
                            continue
                        self.assertIsNotNone(path)
                        self.assertEqual(path[0], (0, 0))
                        self.assertIn(target, path[-1])
                        self.assertEqual(len(path), len(set(path)))
                        for x, y in path:
                            self.assertTrue(0 <= x <= a and 0 <= y <= b)
                        for (x, y), state in zip(path, path[1:]):
                            p, q = min(x, b - y), min(y, a - x)
                            self.assertIn(state, {
                                (a, y), (x, b), (0, y), (x, 0),
                                (x - p, y + p), (x + q, y - q),
                            })


if __name__ == "__main__":
    unittest.main()
