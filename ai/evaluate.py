from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from env.drone_env import DroneNavigationEnv
from utils.config import load_config
from utils.plotting import plot_episode


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained drone PPO model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    env_cfg = cfg["env"]
    paths_cfg = cfg["paths"]

    model_path = Path(paths_cfg["model_dir"]) / paths_cfg["model_name"]
    if not model_path.with_suffix(".zip").exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}.zip. Train first using ai/train_ppo.py"
        )

    model = PPO.load(model_path)
    env = DroneNavigationEnv(env_cfg)

    success_count = 0
    rewards: list[float] = []

    for episode in range(args.episodes):
        obs, _ = env.reset(seed=episode + 100)
        terminated = False
        truncated = False
        total_reward = 0.0
        traj = [env.pos.copy()]

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            traj.append(env.pos.copy())

        rewards.append(total_reward)
        success_count += int(info.get("success", False))

        print(
            f"Episode {episode + 1}: reward={total_reward:.2f}, "
            f"success={info.get('success', False)}, "
            f"final_goal_distance={info.get('goal_distance', 0.0):.3f}"
        )

        if args.plot:
            plot_episode(
                trajectory=np.array(traj),
                goal=env.goal,
                obstacles=env.obstacles,
                map_size=env.params.map_size,
                title=f"Episode {episode + 1}",
            )

    success_rate = success_count / max(1, args.episodes)
    avg_reward = float(np.mean(rewards)) if rewards else 0.0

    print("\n=== Evaluation Summary ===")
    print(f"Episodes: {args.episodes}")
    print(f"Success rate: {success_rate * 100:.1f}%")
    print(f"Average reward: {avg_reward:.2f}")


if __name__ == "__main__":
    main()
