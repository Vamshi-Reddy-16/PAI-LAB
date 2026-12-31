import unittest
from waterjugdfs import dfs, Node

class DFSJugTests(unittest.TestCase):
    def test_solution_has_legal_unique_states(self):
        path = dfs((0,0),(2,0),(4,3))
        self.assertEqual(path[0],(0,0))
        self.assertEqual(path[-1],(2,0))
        self.assertEqual(len(set(path)),len(path))
        for a,b in zip(path,path[1:]):
            self.assertIn(b, [n.state for n in Node(a,None).get_child_nodes((4,3))])
    def test_unreachable_and_invalid(self):
        self.assertIsNone(dfs((0,0),(1,0),(2,4)))
        with self.assertRaises(ValueError):
            dfs((0,0),(4,0),(2,4))
