# Competitive Snake AI

A Python agent for simultaneous 1v1 play on a wraparound grid. The shortest path to an apple can leave the snake trapped, so the agent also scores the space available after each move.

## Interactive demo

Install the requirements and put the Snake Arena starter root on PYTHONPATH so Python can import src.agent and src.game. Run `python demo.py` here and open [Snake Arena](http://127.0.0.1:8783/). Steer with the arrow keys or advance one turn at a time. The original game engine runs locally. One browser session at a time shares a single match.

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

## Architecture

~~~mermaid
flowchart TD
    Engine[SnakeGame] --> Obs[Player observation]
    Obs --> Legal[Wraparound moves]
    Obs --> Threat[Opponent reach and length]
    Legal --> Space[Bounded flood fill]
    Space --> Score[Score space, risk and apples]
    Threat --> Score
    Score --> Action[Chosen direction]
    Action --> Engine
    Rival[Second player] --> Engine
~~~

## License

[MIT](LICENSE) for the author’s original contributions only. This permission applies only to original material owned by Vagif Ismayilov. It does not cover other contributors' work, third-party code, competition frameworks, datasets, models, artwork or external services. Their respective terms continue to apply.
