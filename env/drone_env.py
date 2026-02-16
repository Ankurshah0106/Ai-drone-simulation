from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass
class EnvParams:
    map_size: float = 10.0
    dt: float = 0.1
    max_steps: int = 300
    max_speed: float = 2.0
    goal_radius: float = 0.35
    obstacle_count: int = 8
    obstacle_radius_min: float = 0.25
    obstacle_radius_max: float = 0.6


class DroneNavigationEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, params: dict | None = None):
        super().__init__()
        p = params or {}
        self.params = EnvParams(**p)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(9,),
            dtype=np.float32,
        )

        self.rng = np.random.default_rng(42)
        self.pos = np.zeros(2, dtype=np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        self.goal = np.zeros(2, dtype=np.float32)
        self.obstacles: list[tuple[np.ndarray, float]] = []
        self.steps = 0
        self.prev_goal_dist = 0.0

    def _sample_point(self) -> np.ndarray:
        margin = 0.8
        return self.rng.uniform(margin, self.params.map_size - margin, size=(2,)).astype(np.float32)

    def _is_point_valid(self, point: np.ndarray, min_clearance: float = 0.5) -> bool:
        for center, radius in self.obstacles:
            if np.linalg.norm(point - center) <= radius + min_clearance:
                return False
        return True

    def _make_obstacles(self) -> list[tuple[np.ndarray, float]]:
        obstacles: list[tuple[np.ndarray, float]] = []
        tries = 0
        while len(obstacles) < self.params.obstacle_count and tries < 1000:
            tries += 1
            center = self._sample_point()
            radius = float(
                self.rng.uniform(
                    self.params.obstacle_radius_min,
                    self.params.obstacle_radius_max,
                )
            )
            if all(np.linalg.norm(center - c) > (radius + r + 0.5) for c, r in obstacles):
                obstacles.append((center, radius))
        return obstacles

    def _nearest_obstacle_features(self) -> np.ndarray:
        if not self.obstacles:
            return np.array([0.0, 0.0, self.params.map_size], dtype=np.float32)

        deltas = [center - self.pos for center, _ in self.obstacles]
        distances = [float(np.linalg.norm(delta)) for delta in deltas]
        idx = int(np.argmin(distances))
        nearest_delta = deltas[idx]
        nearest_surface_dist = distances[idx] - self.obstacles[idx][1]
        return np.array(
            [nearest_delta[0], nearest_delta[1], nearest_surface_dist],
            dtype=np.float32,
        )

    def _get_obs(self) -> np.ndarray:
        goal_delta = self.goal - self.pos
        near = self._nearest_obstacle_features()
        obs = np.array(
            [
                self.pos[0],
                self.pos[1],
                self.vel[0],
                self.vel[1],
                goal_delta[0],
                goal_delta[1],
                near[0],
                near[1],
                near[2],
            ],
            dtype=np.float32,
        )
        return obs

    def _in_collision(self) -> bool:
        for center, radius in self.obstacles:
            if np.linalg.norm(self.pos - center) <= radius:
                return True
        return False

    def _out_of_bounds(self) -> bool:
        return bool(
            np.any(self.pos < 0.0) or np.any(self.pos > self.params.map_size)
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.obstacles = self._make_obstacles()

        self.pos = self._sample_point()
        while not self._is_point_valid(self.pos):
            self.pos = self._sample_point()

        self.goal = self._sample_point()
        while np.linalg.norm(self.goal - self.pos) < 4.0 or not self._is_point_valid(self.goal):
            self.goal = self._sample_point()

        self.vel = np.zeros(2, dtype=np.float32)
        self.steps = 0
        self.prev_goal_dist = float(np.linalg.norm(self.goal - self.pos))

        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        self.steps += 1
        action = np.clip(action.astype(np.float32), -1.0, 1.0)

        accel = action * 2.5
        self.vel += accel * self.params.dt
        speed = np.linalg.norm(self.vel)
        if speed > self.params.max_speed:
            self.vel = (self.vel / speed) * self.params.max_speed

        self.pos += self.vel * self.params.dt

        goal_dist = float(np.linalg.norm(self.goal - self.pos))
        progress_reward = self.prev_goal_dist - goal_dist
        self.prev_goal_dist = goal_dist

        near_dist = float(self._nearest_obstacle_features()[2])
        obstacle_penalty = 0.0 if near_dist > 1.0 else (1.0 - max(0.0, near_dist)) * 0.2

        reward = progress_reward - 0.01 - obstacle_penalty

        terminated = False
        truncated = False
        success = False

        if self._in_collision():
            reward -= 20.0
            terminated = True

        if self._out_of_bounds():
            reward -= 20.0
            terminated = True

        if goal_dist <= self.params.goal_radius:
            reward += 30.0
            terminated = True
            success = True

        if self.steps >= self.params.max_steps:
            truncated = True

        info = {
            "goal_distance": goal_dist,
            "success": success,
        }

        return self._get_obs(), float(reward), terminated, truncated, info
