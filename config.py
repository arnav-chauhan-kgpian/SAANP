"""
Configuration and hyperparameters for Snake AI.
Single source of truth — tune values here without touching code.
"""

# ======================== Game Settings ========================
BLOCK_SIZE = 20
WINDOW_WIDTH = 640
WINDOW_HEIGHT = 480
SPEED_TRAIN = 200       # FPS when rendering during training (fast)
SPEED_PLAY = 15         # FPS for human / AI demo (watchable)

# ======================== Training ========================
MAX_MEMORY = 100_000    # Replay buffer capacity
BATCH_SIZE = 64         # Mini-batch size for experience replay
LR = 0.001              # Adam learning rate
GAMMA = 0.99            # Discount factor
TAU = 0.005             # Soft-update coefficient for target network

# ======================== Exploration ========================
EPSILON_START = 1.0     # Initial exploration rate
EPSILON_END = 0.01      # Minimum exploration rate
EPSILON_DECAY = 0.995   # Multiplicative decay per episode

# ======================== Reward Shaping ========================
REWARD_FOOD = 10        # Eating food
REWARD_DEATH = -10      # Dying (wall / self-collision)
REWARD_CLOSER = 1       # Moving closer to food
REWARD_FARTHER = -1     # Moving farther from food
MAX_STEPS_PER_SNAKE_LEN = 100  # Max frames per snake-length unit

# ======================== Model Architecture ========================
INPUT_SIZE = 20         # Enhanced state features
HIDDEN_SIZES = [256, 128, 64]
OUTPUT_SIZE = 3         # Actions: [straight, right, left]

# ======================== Prioritized Experience Replay ========================
PER_EPSILON = 0.01      # Small constant to avoid zero priorities
PER_ALPHA = 0.6         # Prioritization exponent (0 = uniform, 1 = full priority)
PER_BETA_START = 0.4    # Initial importance-sampling weight
PER_BETA_INCREMENT = 0.001  # Anneal β toward 1.0

# ======================== UI Colors ========================
BG_COLOR = (15, 15, 25)
GRID_COLOR = (25, 25, 40)
SNAKE_HEAD_COLOR = (80, 220, 100)
SNAKE_TAIL_COLOR = (30, 100, 50)
FOOD_COLOR = (230, 60, 60)
FOOD_INNER_COLOR = (255, 120, 120)
TEXT_COLOR = (220, 220, 220)
HUD_BG_COLOR = (20, 20, 40)
