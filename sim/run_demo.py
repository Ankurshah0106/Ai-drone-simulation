from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from env.drone_env import DroneNavigationEnv
from utils.config import load_config
from utils.plotting import plot_episode


def heuristic_action(env: DroneNavigationEnv) -> np.ndarray:
    goal_vec = env.goal - env.pos
    goal_dir = goal_vec / (np.linalg.norm(goal_vec) + 1e-6)

    repulse = np.zeros(2, dtype=np.float32)
    for center, radius in env.obstacles:
        delta = env.pos - center
        dist = np.linalg.norm(delta)
        safe = radius + 1.0
        if dist < safe:
            repulse += (delta / (dist + 1e-6)) * ((safe - dist) / safe)

    steer = goal_dir + 0.8 * repulse - 0.15 * env.vel
    steer = np.clip(steer, -1.0, 1.0)
    return steer.astype(np.float32)


def run_episode(env: DroneNavigationEnv, mode: str, model: PPO | None):
    obs, _ = env.reset()
    done = False
    truncated = False
    traj = [env.pos.copy()]
    total_reward = 0.0

    while not (done or truncated):
        if mode == "rl":
            assert model is not None
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = heuristic_action(env)

        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        traj.append(env.pos.copy())

    return np.array(traj), total_reward, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Run drone navigation simulation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--mode", choices=["rl", "heuristic"], default="heuristic")
    parser.add_argument("--episodes", type=int, default=3)
    args = parser.parse_args()

    cfg = load_config(args.config)
    env = DroneNavigationEnv(cfg["env"])

    model = None
    if args.mode == "rl":
        model_path = Path(cfg["paths"]["model_dir"]) / cfg["paths"]["model_name"]
        if not model_path.with_suffix(".zip").exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}.zip. Train with ai/train_ppo.py first."
            )
        model = PPO.load(model_path)

    successes = 0
    for i in range(args.episodes):
        traj, total_reward, info = run_episode(env, args.mode, model)
        successes += int(info.get("success", False))
        print(
            f"Episode {i + 1}: reward={total_reward:.2f}, "
            f"success={info.get('success', False)}, "
            f"goal_distance={info.get('goal_distance', 0.0):.3f}"
        )
        plot_episode(
            trajectory=traj,
            goal=env.goal,
            obstacles=env.obstacles,
            map_size=env.params.map_size,
            title=f"{args.mode.upper()} Episode {i + 1}",
        )

    print(f"\nSuccess rate: {(successes / max(1, args.episodes)) * 100:.1f}%")


if __name__ == "__main__":
    main()
