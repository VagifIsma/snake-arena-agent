# Competitive Snake AI

A Python agent for simultaneous 1v1 play on a wraparound grid. The shortest path to an apple can leave the snake trapped, so the agent also scores the space available after each move.

![Match replay](demo.gif)

Local replay against Greedy, seed 0. The game ended on turn 136.

## How it chooses a move

1. Map legal moves for both snakes and identify cells the opponent can reach next.
2. Estimate escape space with bounded flood fill and count immediate exits.
3. Weigh contested cells against relative snake length and distance to target apples.

The competition class is named `MLAgent1`. Its decisions come from hand-written heuristics.

## Reproduce the local matchup

Use the Snake Arena starter environment with NumPy installed. Put `smart_agent2.py` in `teams/` beside the supplied `team_greedy.py`, then put `evaluate.py` in the arena root and run it there.

```sh
python evaluate.py
```

The agent won 10 of 10 games against the supplied greedy baseline on seeds 0 through 4, playing each seed from both sides. The harness runs the game engine directly without tournament timeout enforcement. These results describe one opponent and five starting layouts.
