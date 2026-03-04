# 🐍 SAANP — Dueling Double DQN Snake Game

NOTE - There are a lot of snakes in IIT Kharagpur (iykyk), but this game has nothing to do with that. I just made this because I wanted to touch reinforcement learning.

Basically a snake game powered by a **Dueling Double Deep Q-Network** with **Prioritized Experience Replay**, fully trainable on CPU.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![Pygame](https://img.shields.io/badge/Pygame-2.5%2B-green)

<p align="center">
  <img src="model/training_plot.png" alt="Training Progress" width="600">
</p>

---

## Features

| Feature | Details |
|---------|---------|
| **Dueling DQN** | Separate value and advantage streams — learns state values faster |
| **Double DQN** | Online net selects actions, target net evaluates — eliminates Q-value overestimation |
| **Prioritized Experience Replay** | SumTree-based proportional prioritization with importance-sampling correction |
| **20-Feature State** | Danger detection, food direction/distance, wall proximity, snake length ratio |
| **Reward Shaping** | +10 food, −10 death, ±1 proximity bonus — encourages food-seeking behaviour |
| **Headless Training** | Skip rendering for 10–50× faster training on CPU |
| **Modern UI** | Gradient snake, round food, semi-transparent HUD, subtle grid |
| **Human Play Mode** | Play with arrow keys |
| **CLI Interface** | Full argument support for all hyperparameters |

---

## Quick Start

### Install

```bash
git clone https://github.com/arnav-chauhan-kgpian/SAANP.git
cd SAANP
pip install -r requirements.txt
```

### Train

```bash
# Headless (fast) — 500 episodes
python train.py

# Train longer
python train.py --episodes 1000

# Watch training live
python train.py --render

# Custom hyperparameters
python train.py --lr 0.0005 --batch 128 --seed 42

# Resume from saved model
python train.py --load
```

### Play

```bash
# Watch the trained AI play
python play.py --ai

# Adjust speed (default 15 FPS)
python play.py --ai --speed 60

# Play yourself with arrow keys
python play.py --human
```

---

## Project Structure

```
snake-pygame/
├── config.py          # All hyperparameters & settings
├── model.py           # Dueling DQN + QTrainer (Double DQN, Huber loss)
├── agent.py           # Agent, PER buffer, 20-feature state extraction
├── snake_game.py      # Game engine (headless + rendered modes)
├── helper.py          # Live matplotlib plotting
├── train.py           # Training CLI entry point
├── play.py            # Human play / AI demo
├── requirements.txt   # Dependencies
└── model/             # Saved models & training plot
    ├── best_model.pth
    ├── checkpoint.pth
    ├── final_model.pth
    └── training_plot.png
```

---

## Architecture

### Dueling Double DQN

```
Input (20 features)
    │
    ├─ Linear(20 → 256) + ReLU
    ├─ Linear(256 → 128) + ReLU
    │
    ├── Value Stream ──── Linear(128 → 64) + ReLU → Linear(64 → 1)   → V(s)
    │
    └── Advantage Stream ─ Linear(128 → 64) + ReLU → Linear(64 → 3)  → A(s,a)
    
    Q(s,a) = V(s) + A(s,a) − mean(A)
```

**Training update (Double DQN):**
- Action selection: `a* = argmax Q_online(s', a)`
- Target evaluation: `y = r + γ · Q_target(s', a*)`
- Target network updated via Polyak averaging: `θ_t ← τ·θ_o + (1−τ)·θ_t`

### State Features (20 dimensions)

| Index | Feature | Type |
|-------|---------|------|
| 0–2 | Immediate danger (straight/right/left) | bool |
| 3–6 | Current direction (one-hot L/R/U/D) | bool |
| 7–10 | Food direction (L/R/U/D) | bool |
| 11–12 | Normalised food distance (Δx, Δy) | float |
| 13–15 | Look-ahead danger distance (3 dirs) | float |
| 16 | Snake length ratio | float |
| 17–19 | Wall distance (3 dirs) | float |

---

## Configuration

All hyperparameters live in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `LR` | 0.001 | Adam learning rate |
| `GAMMA` | 0.99 | Discount factor |
| `TAU` | 0.005 | Soft-update coefficient |
| `BATCH_SIZE` | 64 | PER mini-batch size |
| `MAX_MEMORY` | 100,000 | Replay buffer capacity |
| `EPSILON_START` | 1.0 | Initial exploration rate |
| `EPSILON_END` | 0.01 | Minimum exploration rate |
| `EPSILON_DECAY` | 0.995 | Per-episode multiplicative decay |
| `PER_ALPHA` | 0.6 | Prioritization exponent |
| `PER_BETA_START` | 0.4 | Initial IS weight exponent |

---

## CLI Reference

### train.py

```
python train.py [OPTIONS]

  --episodes N      Number of training episodes (default: 500, 0 = infinite)
  --render          Show game window during training
  --speed FPS       Render FPS (default: 200)
  --lr RATE         Learning rate (default: 0.001)
  --batch N         Batch size (default: 64)
  --load            Resume from saved model
  --no-plot         Disable live matplotlib chart
  --seed N          Random seed for reproducibility
```

### play.py

```
python play.py --human|--ai [OPTIONS]

  --human           Play with arrow keys
  --ai              Watch trained AI play
  --speed FPS       Game FPS (default: 15)
  --model FILE      Model filename in ./model/ (default: best_model.pth)
```

---

