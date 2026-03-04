"""
Training entry-point for Snake AI.

Usage
-----
  python train.py                       # headless, 500 episodes
  python train.py --episodes 1000       # longer run
  python train.py --render              # watch training live
  python train.py --render --speed 60   # slower live view
  python train.py --lr 0.0005 --batch 128
  python train.py --load                # continue from saved model
  python train.py --no-plot             # disable matplotlib chart
  python train.py --seed 42             # reproducible run
"""

import argparse
import random
import sys

import numpy as np
import torch

from config import (
    BATCH_SIZE,
    EPSILON_DECAY,
    EPSILON_END,
    LR,
    SPEED_TRAIN,
)
from snake_game import SnakeGameAI
from agent import Agent
from helper import plot


def parse_args():
    p = argparse.ArgumentParser(description="Train the Snake AI agent.")
    p.add_argument("--episodes", type=int, default=500,
                    help="Number of training episodes (0 = infinite).")
    p.add_argument("--render", action="store_true",
                    help="Show the game window during training (slower).")
    p.add_argument("--speed", type=int, default=SPEED_TRAIN,
                    help="FPS when --render is active.")
    p.add_argument("--lr", type=float, default=LR,
                    help="Learning rate for Adam optimizer.")
    p.add_argument("--batch", type=int, default=BATCH_SIZE,
                    help="Mini-batch size for experience replay.")
    p.add_argument("--load", action="store_true",
                    help="Load saved model and continue training.")
    p.add_argument("--no-plot", action="store_true",
                    help="Disable live matplotlib chart.")
    p.add_argument("--seed", type=int, default=None,
                    help="Random seed for reproducibility.")
    return p.parse_args()


def train(args):
    # ── Reproducibility ─────────────────────────────────────────
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)

    # ── Create agent & game ─────────────────────────────────────
    agent = Agent(lr=args.lr, batch_size=args.batch)
    game = SnakeGameAI(render=args.render, speed=args.speed)

    if args.load:
        if agent.online_model.load():
            agent.target_model.load_state_dict(agent.online_model.state_dict())
            agent.epsilon = EPSILON_END
            print("[INFO] Loaded saved model — continuing with ε =", EPSILON_END)
        else:
            print("[WARN] No saved model found — training from scratch.")

    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0

    print("=" * 60)
    print("  Snake AI — Dueling Double DQN Training")
    print("=" * 60)
    print(f"  Episodes : {args.episodes if args.episodes else '∞ (Ctrl+C to stop)'}")
    print(f"  Render   : {args.render}")
    print(f"  LR       : {args.lr}")
    print(f"  Batch    : {args.batch}")
    print(f"  Seed     : {args.seed}")
    print("=" * 60)

    try:
        while args.episodes == 0 or agent.n_games < args.episodes:
            # 1. Current state
            state_old = agent.get_state(game)

            # 2. ε-greedy action
            action = agent.get_action(state_old)

            # 3. Execute step
            hud_info = {
                "record": record,
                "game": agent.n_games + 1,
                "epsilon": agent.epsilon,
            }
            reward, done, score = game.play_step(action, hud_info=hud_info)
            state_new = agent.get_state(game)

            # 4. Short-memory train (single transition) → get TD-error
            td_errors, _ = agent.trainer.train_step(
                state_old, action, reward, state_new, done,
            )

            # 5. Store in PER with TD-error priority
            agent.memory.add(
                (state_old, action, reward, state_new, done),
                td_error=td_errors[0],
            )

            if done:
                # ── Episode boundary ────────────────────────────
                game.reset()
                agent.n_games += 1

                # Experience replay
                agent.train_long_memory()

                # Soft-update target network
                agent.trainer.soft_update_target()

                # Decay exploration
                agent.epsilon = max(EPSILON_END, agent.epsilon * EPSILON_DECAY)

                # Track record
                if score > record:
                    record = score
                    agent.online_model.save("best_model.pth")

                # Periodic checkpoint
                if agent.n_games % 50 == 0:
                    agent.online_model.save("checkpoint.pth")

                # Logging
                total_score += score
                mean_score = total_score / agent.n_games
                print(
                    f"Game {agent.n_games:>4d} | "
                    f"Score {score:>3d} | "
                    f"Record {record:>3d} | "
                    f"ε {agent.epsilon:.3f} | "
                    f"Mean {mean_score:.1f}"
                )

                # Plotting
                plot_scores.append(score)
                plot_mean_scores.append(mean_score)
                if not args.no_plot:
                    plot(plot_scores, plot_mean_scores)

    except KeyboardInterrupt:
        print("\n[INFO] Training interrupted by user.")

    # ── Save final artefacts ────────────────────────────────────
    agent.online_model.save("final_model.pth")
    print(f"\n{'=' * 60}")
    print(f"  Training complete — {agent.n_games} games played")
    print(f"  Best record: {record}")
    print(f"  Models saved to ./model/")
    print(f"{'=' * 60}")

    if plot_scores:
        plot(plot_scores, plot_mean_scores, save_path="./model/training_plot.png")


if __name__ == "__main__":
    train(parse_args())
