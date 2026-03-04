"""
Dueling Double DQN with Target Network.

Architecture:
  Shared Feature Layers → splits into:
    • Value stream   V(s)      → scalar
    • Advantage stream A(s,a)   → per-action

  Q(s,a) = V(s) + A(s,a) − mean(A)

Training uses Double DQN update:
  a* = argmax_a  Q_online(s', a)
  target = r + γ · Q_target(s', a*)

Target network updated via Polyak averaging (τ).
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from config import HIDDEN_SIZES, INPUT_SIZE, OUTPUT_SIZE


class DuelingDQN(nn.Module):
    """Dueling Deep Q-Network."""

    def __init__(self, input_size=INPUT_SIZE, hidden_sizes=None, output_size=OUTPUT_SIZE):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = HIDDEN_SIZES

        # Shared feature extraction
        self.feature = nn.Sequential(
            nn.Linear(input_size, hidden_sizes[0]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU(),
        )

        # Value stream  V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_sizes[1], hidden_sizes[2]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[2], 1),
        )

        # Advantage stream  A(s, a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_sizes[1], hidden_sizes[2]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[2], output_size),
        )

    def forward(self, x):
        features = self.feature(x)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        # Q = V + (A − mean(A))  — makes value stream identifiable
        q_values = value + advantage - advantage.mean(dim=-1, keepdim=True)
        return q_values

    # ── persistence ────────────────────────────────────────────────
    def save(self, file_name="best_model.pth"):
        model_dir = os.path.join(os.path.dirname(__file__), "model")
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, file_name)
        torch.save(self.state_dict(), path)

    def load(self, file_name="best_model.pth"):
        model_dir = os.path.join(os.path.dirname(__file__), "model")
        path = os.path.join(model_dir, file_name)
        if os.path.isfile(path):
            self.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            return True
        return False


class QTrainer:
    """Double DQN trainer with Huber loss and gradient clipping."""

    def __init__(self, online_model, target_model, lr, gamma, tau=0.005):
        self.lr = lr
        self.gamma = gamma
        self.tau = tau
        self.online_model = online_model
        self.target_model = target_model
        self.optimizer = optim.Adam(online_model.parameters(), lr=self.lr)

        # Initialise target with identical weights
        self.target_model.load_state_dict(self.online_model.state_dict())
        self.target_model.eval()

    def train_step(self, states, actions, rewards, next_states, dones, weights=None):
        """
        Perform one gradient step.

        Returns
        -------
        td_errors : np.ndarray   – absolute TD-errors (for PER priority update)
        loss_val  : float        – scalar loss value
        """
        states = torch.tensor(np.array(states), dtype=torch.float32)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32)
        actions = torch.tensor(np.array(actions), dtype=torch.long)
        rewards = torch.tensor(np.array(rewards), dtype=torch.float32)
        dones = torch.tensor(np.array(dones, dtype=np.bool_), dtype=torch.bool)

        # Handle single-sample (short memory) case
        if states.dim() == 1:
            states = states.unsqueeze(0)
            next_states = next_states.unsqueeze(0)
            actions = actions.unsqueeze(0)
            rewards = rewards.unsqueeze(0)
            dones = dones.unsqueeze(0)

        if weights is not None:
            weights = torch.tensor(np.array(weights), dtype=torch.float32)
        else:
            weights = torch.ones(states.shape[0])

        # ── Current Q(s, a) ──────────────────────────────────────
        q_all = self.online_model(states)                         # (B, 3)
        action_idx = actions.argmax(dim=1)                        # (B,)
        q_current = q_all.gather(1, action_idx.unsqueeze(1)).squeeze(1)

        # ── Double DQN target ────────────────────────────────────
        with torch.no_grad():
            # Online net SELECTS the best action …
            best_actions = self.online_model(next_states).argmax(dim=1)
            # … Target net EVALUATES that action
            q_next = self.target_model(next_states).gather(
                1, best_actions.unsqueeze(1)
            ).squeeze(1)
            q_target = rewards + self.gamma * q_next * (~dones).float()

        # ── TD errors (for PER) ─────────────────────────────────
        td_errors = (q_current - q_target).detach().abs().cpu().numpy()

        # ── Weighted Huber (smooth-L1) loss ──────────────────────
        element_loss = F.smooth_l1_loss(q_current, q_target, reduction="none")
        loss = (weights * element_loss).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_model.parameters(), max_norm=1.0)
        self.optimizer.step()

        return td_errors, loss.item()

    def soft_update_target(self):
        """Polyak averaging: θ_t ← τ·θ_o + (1−τ)·θ_t"""
        for tp, op in zip(self.target_model.parameters(), self.online_model.parameters()):
            tp.data.copy_(self.tau * op.data + (1.0 - self.tau) * tp.data)


