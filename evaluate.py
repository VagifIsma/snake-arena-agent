from src.game import SnakeGame
from teams.smart_agent2 import MLAgent1
from teams.team_greedy import GreedyAgent
from time import perf_counter
from collections import Counter
results = Counter()
peak = 0
for seed in range(5):
    for side in (1, 2):
        game = SnakeGame(seed)
        agent, opponent = MLAgent1(side), GreedyAgent(3-side)
        while not game.game_over:
            obs = game.get_observation(side)
            start = perf_counter()
            a = agent.get_action(obs)
            peak = max(peak, perf_counter() - start)
            b = opponent.get_action(game.get_observation(3-side))
            result = game.step(a,b) if side == 1 else game.step(b,a)
        results['draw' if result['winner'] is None else 'win' if result['winner']==side else 'loss'] += 1
        print(seed,side,result['winner'],result['step'],flush=True)
print(results, 'max ms', round(peak*1000,2))
