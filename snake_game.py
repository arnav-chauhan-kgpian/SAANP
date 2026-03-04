"""
Snake Game Engine — supports both headless (fast training) and rendered modes.

Key features:
  • Headless mode skips all Pygame rendering → 10-50× faster training
  • System font fallback (no external arial.ttf needed)
  • Modern UI with gradient snake, round food, semi-transparent HUD
  • Reward-shaping support (tracks distance to food)
  • Human play mode (play_step_human)
"""

import random
from enum import Enum
from collections import namedtuple

import numpy as np
import pygame

from config import (
    BLOCK_SIZE,
    WINDOW_WIDTH,
    WINDOW_HEIGHT,
    SPEED_TRAIN,
    SPEED_PLAY,
    REWARD_FOOD,
    REWARD_DEATH,
    REWARD_CLOSER,
    REWARD_FARTHER,
    MAX_STEPS_PER_SNAKE_LEN,
    BG_COLOR,
    GRID_COLOR,
    SNAKE_HEAD_COLOR,
    SNAKE_TAIL_COLOR,
    FOOD_COLOR,
    FOOD_INNER_COLOR,
    TEXT_COLOR,
    HUD_BG_COLOR,
)


class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


Point = namedtuple("Point", "x, y")


class SnakeGameAI:
    """Snake environment for AI training and human play."""

    def __init__(self, w=WINDOW_WIDTH, h=WINDOW_HEIGHT, render=True, speed=SPEED_TRAIN):
        self.w = w
        self.h = h
        self.render_game = render
        self.speed = speed

        if self.render_game:
            pygame.init()
            self.display = pygame.display.set_mode((self.w, self.h))
            pygame.display.set_caption("Snake AI")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("arial", 22)

        self.reset()

    # ── game state management ──────────────────────────────────────
    def reset(self):
        """Reset game to initial state."""
        self.direction = Direction.RIGHT
        self.head = Point(self.w // 2, self.h // 2)
        self.snake = [
            self.head,
            Point(self.head.x - BLOCK_SIZE, self.head.y),
            Point(self.head.x - 2 * BLOCK_SIZE, self.head.y),
        ]
        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0
        self._prev_distance = self._manhattan_distance()

    def _manhattan_distance(self):
        """Manhattan distance from head to food."""
        return abs(self.head.x - self.food.x) + abs(self.head.y - self.food.y)

    def _place_food(self):
        """Place food on a random empty cell."""
        snake_set = set(self.snake)
        total_cells = (self.w // BLOCK_SIZE) * (self.h // BLOCK_SIZE)
        if len(snake_set) >= total_cells:
            # Board is full — extremely rare edge case
            self.food = self.snake[-1]
            return
        while True:
            x = random.randint(0, (self.w - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
            y = random.randint(0, (self.h - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
            if Point(x, y) not in snake_set:
                self.food = Point(x, y)
                return

    # ── collision detection ────────────────────────────────────────
    def is_collision(self, pt=None):
        """Return True if pt collides with walls or snake body."""
        if pt is None:
            pt = self.head
        # Wall collision
        if pt.x > self.w - BLOCK_SIZE or pt.x < 0 or pt.y > self.h - BLOCK_SIZE or pt.y < 0:
            return True
        # Self collision (skip head)
        if pt in self.snake[1:]:
            return True
        return False

    # ── AI play step ───────────────────────────────────────────────
    def play_step(self, action, hud_info=None):
        """
        Execute one step from an AI action.

        Parameters
        ----------
        action : list[int]  – one-hot [straight, right, left]
        hud_info : dict|None – extra info for HUD display

        Returns
        -------
        reward : float
        game_over : bool
        score : int
        """
        self.frame_iteration += 1

        # Process quit events even during AI play
        if self.render_game:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    quit()

        # Move
        self._move(action)
        self.snake.insert(0, self.head)

        # Check game over
        reward = 0.0
        game_over = False
        if self.is_collision() or self.frame_iteration > MAX_STEPS_PER_SNAKE_LEN * len(self.snake):
            game_over = True
            reward = REWARD_DEATH
            return reward, game_over, self.score

        # Eat food or advance
        if self.head == self.food:
            self.score += 1
            reward = REWARD_FOOD
            self._place_food()
            self._prev_distance = self._manhattan_distance()
        else:
            self.snake.pop()
            curr_dist = self._manhattan_distance()
            if curr_dist < self._prev_distance:
                reward = REWARD_CLOSER
            elif curr_dist > self._prev_distance:
                reward = REWARD_FARTHER
            # else: reward stays 0 (same distance — rare with Manhattan)
            self._prev_distance = curr_dist

        # Render
        if self.render_game:
            self._update_ui(hud_info)
            self.clock.tick(self.speed)

        return reward, game_over, self.score

    # ── Human play step ────────────────────────────────────────────
    def play_step_human(self, hud_info=None):
        """
        One step for human play — reads arrow keys directly.

        Returns
        -------
        game_over : bool
        score : int
        """
        self.frame_iteration += 1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT and self.direction != Direction.RIGHT:
                    self.direction = Direction.LEFT
                elif event.key == pygame.K_RIGHT and self.direction != Direction.LEFT:
                    self.direction = Direction.RIGHT
                elif event.key == pygame.K_UP and self.direction != Direction.DOWN:
                    self.direction = Direction.UP
                elif event.key == pygame.K_DOWN and self.direction != Direction.UP:
                    self.direction = Direction.DOWN

        # Move in current direction
        x, y = self.head.x, self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE
        self.head = Point(x, y)
        self.snake.insert(0, self.head)

        game_over = False
        if self.is_collision():
            game_over = True
            return game_over, self.score

        if self.head == self.food:
            self.score += 1
            self._place_food()
        else:
            self.snake.pop()

        self._update_ui(hud_info)
        self.clock.tick(self.speed)
        return game_over, self.score

    # ── movement ───────────────────────────────────────────────────
    def _move(self, action):
        """Convert relative action [straight, right, left] to movement."""
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)

        if np.array_equal(action, [1, 0, 0]):
            new_dir = clock_wise[idx]               # straight
        elif np.array_equal(action, [0, 1, 0]):
            new_dir = clock_wise[(idx + 1) % 4]     # right turn
        else:                                        # [0, 0, 1]
            new_dir = clock_wise[(idx - 1) % 4]     # left turn

        self.direction = new_dir

        x, y = self.head.x, self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE

        self.head = Point(x, y)

    # ── rendering ──────────────────────────────────────────────────
    def _update_ui(self, hud_info=None):
        """Draw game frame with modern visuals."""
        self.display.fill(BG_COLOR)

        # Subtle grid
        for x in range(0, self.w, BLOCK_SIZE):
            pygame.draw.line(self.display, GRID_COLOR, (x, 0), (x, self.h))
        for y in range(0, self.h, BLOCK_SIZE):
            pygame.draw.line(self.display, GRID_COLOR, (0, y), (self.w, y))

        # Snake with head→tail colour gradient
        n = max(len(self.snake) - 1, 1)
        for i, pt in enumerate(self.snake):
            t = i / n  # 0 = head, 1 = tail
            color = tuple(
                int(SNAKE_HEAD_COLOR[c] * (1 - t) + SNAKE_TAIL_COLOR[c] * t)
                for c in range(3)
            )
            rect = pygame.Rect(pt.x + 1, pt.y + 1, BLOCK_SIZE - 2, BLOCK_SIZE - 2)
            pygame.draw.rect(self.display, color, rect, border_radius=4)

        # Food — circle with inner highlight
        cx = self.food.x + BLOCK_SIZE // 2
        cy = self.food.y + BLOCK_SIZE // 2
        pygame.draw.circle(self.display, FOOD_COLOR, (cx, cy), BLOCK_SIZE // 2)
        pygame.draw.circle(self.display, FOOD_INNER_COLOR, (cx, cy), BLOCK_SIZE // 3)

        # Semi-transparent HUD bar
        hud_surface = pygame.Surface((self.w, 30))
        hud_surface.set_alpha(200)
        hud_surface.fill(HUD_BG_COLOR)
        self.display.blit(hud_surface, (0, 0))

        label = f"Score: {self.score}"
        if hud_info:
            if "record" in hud_info:
                label += f"  |  Record: {hud_info['record']}"
            if "game" in hud_info:
                label += f"  |  Game: {hud_info['game']}"
            if "epsilon" in hud_info:
                label += f"  |  \u03b5: {hud_info['epsilon']:.3f}"
        text = self.font.render(label, True, TEXT_COLOR)
        self.display.blit(text, (10, 4))

        pygame.display.flip()
