"""
Deep-Q Learning Agent with:
  • 20-feature enhanced state representation
  • Prioritized Experience Replay (PER) via SumTree
  • ε-greedy exploration with exponential decay

State features (20):
  [0-2]   Immediate danger          (straight / right / left)
  [3-6]   Current direction         (one-hot L/R/U/D)
  [7-10]  Food direction            (booleans L/R/U/D)
  [11-12] Normalised food distance  (Δx / w,  Δy / h)
  [13-15] Look-ahead danger dist    (straight / right / left)
  [16]    Snake length ratio         (len / total_cells)
  [17-19] Wall distance             (straight / right / left)
"""

import random
import numpy as np
import torch

from config import (
    BLOCK_SIZE,
    MAX_MEMORY,
    BATCH_SIZE,
    LR,
    GAMMA,
    TAU,
    EPSILON_START,
    EPSILON_END,
    EPSILON_DECAY,
    INPUT_SIZE,
    HIDDEN_SIZES,
    OUTPUT_SIZE,
    PER_EPSILON,
    PER_ALPHA,
    PER_BETA_START,
    PER_BETA_INCREMENT,
)
from snake_game import Direction, Point
from model import DuelingDQN, QTrainer


# ═══════════════════════════════════════════════════════════════════
#  Sum-Tree  (O(log n) sampling for PER)
# ═══════════════════════════════════════════════════════════════════
class SumTree:
    """Binary tree where each parent = sum of children.

    Leaf nodes store priorities; an associated data array stores transitions.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data = [None] * capacity
        self.size = 0
        self.write_idx = 0

    # ── update ──────────────────────────────────────────────────
    def add(self, priority, data):
        idx = self.write_idx + self.capacity - 1
        self.data[self.write_idx] = data
        self._update(idx, priority)
        self.write_idx = (self.write_idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _update(self, idx, priority):
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        # Propagate up iteratively
        while idx != 0:
            idx = (idx - 1) // 2
            self.tree[idx] += change

    def update(self, tree_idx, priority):
        """Public wrapper for updating a leaf priority."""
        self._update(tree_idx, priority)

    # ── query ───────────────────────────────────────────────────
    def total(self):
        return self.tree[0]

    def get(self, s):
        """Sample one leaf by cumulative-sum value *s*."""
        idx = 0
        while True:
            left = 2 * idx + 1
            right = left + 1
            if left >= len(self.tree):
                break
            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = right
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]


# ═══════════════════════════════════════════════════════════════════
#  Prioritized Experience Replay
# ═══════════════════════════════════════════════════════════════════
class PrioritizedReplayBuffer:
    """
    Proportional prioritization using a SumTree.

    New transitions get max-priority so they are sampled at least once.
    Importance-sampling weights correct for the non-uniform sampling bias.
    """

    def __init__(self, capacity=MAX_MEMORY):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = PER_ALPHA
        self.beta = PER_BETA_START
        self.beta_increment = PER_BETA_INCREMENT
        self.epsilon = PER_EPSILON
        self._max_priority = 1.0

    def __len__(self):
        return self.tree.size

    # ── storage ─────────────────────────────────────────────────
    def add(self, sample, td_error=None):
        """Store a transition.  td_error=None → use max priority."""
        if td_error is not None:
            priority = self._get_priority(td_error)
        else:
            priority = self._max_priority
        self.tree.add(priority, sample)

    # ── sampling ────────────────────────────────────────────────
    def sample(self, batch_size):
        """Returns (batch, tree_indices, IS_weights)."""
        batch = []
        indices = []
        priorities = []
        segment = self.tree.total() / batch_size

        self.beta = min(1.0, self.beta + self.beta_increment)

        for i in range(batch_size):
            lo = segment * i
            hi = segment * (i + 1)
            s = random.uniform(lo, hi)
            idx, prio, data = self.tree.get(s)
            # Guard against zero / corrupt priority
            prio = max(prio, self.epsilon)
            batch.append(data)
            indices.append(idx)
            priorities.append(prio)

        probs = np.array(priorities) / self.tree.total()
        weights = (self.tree.size * probs) ** (-self.beta)
        weights /= weights.max()  # normalise

        return batch, indices, weights

    # ── priority update after training ──────────────────────────
    def update_priorities(self, indices, td_errors):
        for idx, td in zip(indices, td_errors):
            prio = self._get_priority(td)
            self.tree.update(idx, prio)
            self._max_priority = max(self._max_priority, prio)

    def _get_priority(self, td_error):
        return (abs(td_error) + self.epsilon) ** self.alpha


# ═══════════════════════════════════════════════════════════════════
#  Agent
# ═══════════════════════════════════════════════════════════════════
class Agent:
    """DQN Agent with enhanced state, PER, and ε-greedy policy."""

    def __init__(self, lr=LR, batch_size=BATCH_SIZE):
        self.n_games = 0
        self.epsilon = EPSILON_START
        self.gamma = GAMMA
        self.batch_size = batch_size

        self.memory = PrioritizedReplayBuffer(MAX_MEMORY)

        self.online_model = DuelingDQN(INPUT_SIZE, HIDDEN_SIZES, OUTPUT_SIZE)
        self.target_model = DuelingDQN(INPUT_SIZE, HIDDEN_SIZES, OUTPUT_SIZE)

        self.trainer = QTrainer(
            self.online_model, self.target_model,
            lr=lr, gamma=self.gamma, tau=TAU,
        )

    # ── state representation (20 features) ─────────────────────
    def get_state(self, game):
        """Build a 20-dimensional feature vector from the game."""
        head = game.snake[0]

        # Absolute directions for straight / right / left
        dir_s = self._abs_direction(game.direction, "straight")
        dir_r = self._abs_direction(game.direction, "right")
        dir_l = self._abs_direction(game.direction, "left")

        # One-step neighbour points
        pt_s = self._offset(head, dir_s)
        pt_r = self._offset(head, dir_r)
        pt_l = self._offset(head, dir_l)

        state = [
            # --- Immediate danger (3) ---
            game.is_collision(pt_s),
            game.is_collision(pt_r),
            game.is_collision(pt_l),

            # --- Direction one-hot (4) ---
            game.direction == Direction.LEFT,
            game.direction == Direction.RIGHT,
            game.direction == Direction.UP,
            game.direction == Direction.DOWN,

            # --- Food direction booleans (4) ---
            game.food.x < head.x,   # food is left
            game.food.x > head.x,   # food is right
            game.food.y < head.y,   # food is up
            game.food.y > head.y,   # food is down

            # --- Normalised food distance (2) ---
            (game.food.x - head.x) / game.w,
            (game.food.y - head.y) / game.h,

            # --- Look-ahead danger distance (3) ---
            self._look_ahead(game, dir_s),
            self._look_ahead(game, dir_r),
            self._look_ahead(game, dir_l),

            # --- Snake length ratio (1) ---
            len(game.snake) / ((game.w // BLOCK_SIZE) * (game.h // BLOCK_SIZE)),

            # --- Wall distance in relative directions (3) ---
            self._wall_distance(game, dir_s),
            self._wall_distance(game, dir_r),
            self._wall_distance(game, dir_l),
        ]

        return np.array(state, dtype=np.float32)

    # ── action selection ─────────────────────────────────────────
    def get_action(self, state):
        """ε-greedy action selection.  Returns one-hot [straight, right, left]."""
        final_move = [0, 0, 0]
        if random.random() < self.epsilon:
            move = random.randint(0, 2)
        else:
            with torch.no_grad():
                t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                prediction = self.online_model(t)
            move = prediction.argmax(dim=1).item()
        final_move[move] = 1
        return final_move

    # ── experience replay (long memory) ─────────────────────────
    def train_long_memory(self):
        """Sample a prioritised mini-batch and train."""
        if len(self.memory) < self.batch_size:
            return

        batch, indices, weights = self.memory.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        td_errors, _ = self.trainer.train_step(
            states, actions, rewards, next_states, dones, weights,
        )
        self.memory.update_priorities(indices, td_errors)

    # ── helpers: direction / distance ───────────────────────────
    @staticmethod
    def _abs_direction(current_dir, relative):
        """Convert a relative direction to an absolute Direction."""
        cw = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = cw.index(current_dir)
        if relative == "straight":
            return cw[idx]
        elif relative == "right":
            return cw[(idx + 1) % 4]
        else:  # "left"
            return cw[(idx - 1) % 4]

    @staticmethod
    def _direction_delta(direction):
        """Return (dx, dy) for a Direction."""
        if direction == Direction.RIGHT:
            return BLOCK_SIZE, 0
        elif direction == Direction.LEFT:
            return -BLOCK_SIZE, 0
        elif direction == Direction.DOWN:
            return 0, BLOCK_SIZE
        else:  # UP
            return 0, -BLOCK_SIZE

    def _offset(self, point, direction):
        dx, dy = self._direction_delta(direction)
        return Point(point.x + dx, point.y + dy)

    def _look_ahead(self, game, abs_dir):
        """Scan forward until collision; return normalised distance [0, 1]."""
        x, y = game.snake[0].x, game.snake[0].y
        dx, dy = self._direction_delta(abs_dir)
        max_dist = max(game.w, game.h) // BLOCK_SIZE
        for step in range(1, max_dist + 1):
            x += dx
            y += dy
            if game.is_collision(Point(x, y)):
                return step / max_dist
        return 1.0

    @staticmethod
    def _wall_distance(game, abs_dir):
        """Normalised distance to the wall in the given absolute direction."""
        head = game.snake[0]
        if abs_dir == Direction.RIGHT:
            return (game.w - BLOCK_SIZE - head.x) / max(game.w - BLOCK_SIZE, 1)
        elif abs_dir == Direction.LEFT:
            return head.x / max(game.w - BLOCK_SIZE, 1)
        elif abs_dir == Direction.DOWN:
            return (game.h - BLOCK_SIZE - head.y) / max(game.h - BLOCK_SIZE, 1)
        else:  # UP
            return head.y / max(game.h - BLOCK_SIZE, 1)
