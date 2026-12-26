import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np


class AgentBase:
    def __init__(self, player_id):
        self.player_id = player_id


with patch.dict(sys.modules, {"src.agent": SimpleNamespace(SnakeAgent=AgentBase)}):
    from smart_agent2 import MLAgent1, RIGHT, LEFT


class MoveTests(unittest.TestCase):
    def test_wrap(self):
        agent = MLAgent1(1)
        self.assertEqual(agent.neighbors[(0, 10)][LEFT], (49, 10))

    def test_single_exit(self):
        grid = np.zeros((50, 50), dtype=np.int32)
        grid[5, 5] = 1
        grid[4, 5] = grid[6, 5] = grid[5, 4] = 2
        grid[35, 35] = 3
        grid[5, 9] = 5
        obs = dict(my_head=(5, 5), enemy_head=(35, 35), grid=grid, apples=[(9, 5)],
                   my_length=4, enemy_length=1, step=3)
        self.assertEqual(MLAgent1(1).get_action(obs), RIGHT)
