"""
Play modes for Snake AI.

Usage
-----
  python play.py --human               # play with arrow keys
  python play.py --ai                  # watch the trained AI play
  python play.py --ai --speed 10       # watch slower
  python play.py --ai --model checkpoint.pth
"""

import argparse
import sys

from config import SPEED_PLAY, EPSILON_END
from snake_game import SnakeGameAI


def parse_args():
    p = argparse.ArgumentParser(description="Play Snake — human or AI mode.")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--human", action="store_true", help="Play with arrow keys.")
    mode.add_argument("--ai", action="store_true", help="Watch the trained AI play.")
    p.add_argument("--speed", type=int, default=SPEED_PLAY, help="Game FPS.")
    p.add_argument("--model", type=str, default="best_model.pth",
                    help="Model filename inside ./model/ (default: best_model.pth).")
    return p.parse_args()


def play_human(speed):
    """Classic snake — control with arrow keys."""
    game = SnakeGameAI(render=True, speed=speed)
    record = 0
    n_games = 0

    print("=== Human Mode ===  Use arrow keys.  Close window to quit.")

    while True:
        hud_info = {"record": record, "game": n_games + 1}
        game_over, score = game.play_step_human(hud_info=hud_info)
        if game_over:
            n_games += 1
            if score > record:
                record = score
            print(f"Game {n_games} | Score {score} | Record {record}")
            game.reset()


def play_ai(speed, model_file):
    """Load a trained model and watch it play indefinitely."""
    from agent import Agent

    agent = Agent()
    loaded = agent.online_model.load(model_file)
    if not loaded:
        print(f"[ERROR] Could not load model '{model_file}' from ./model/")
        print("        Train first:  python train.py")
        sys.exit(1)

    agent.epsilon = 0.0  # pure exploitation — no random moves
    game = SnakeGameAI(render=True, speed=speed)
    record = 0
    n_games = 0

    print(f"=== AI Mode ===  Loaded {model_file}.  Close window to quit.")

    while True:
        state = agent.get_state(game)
        action = agent.get_action(state)

        hud_info = {"record": record, "game": n_games + 1}
        _, done, score = game.play_step(action, hud_info=hud_info)

        if done:
            n_games += 1
            if score > record:
                record = score
            print(f"Game {n_games} | Score {score} | Record {record}")
            game.reset()


if __name__ == "__main__":
    args = parse_args()
    if args.human:
        play_human(args.speed)
    else:
        play_ai(args.speed, args.model)
