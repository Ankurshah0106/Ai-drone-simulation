from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from env.drone_env import DroneNavigationEnv
from utils.config import load_config


def make_env(env_cfg: dict):
    def _factory():
        return Monitor(DroneNavigationEnv(env_cfg))

    return _factory


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO for drone navigation")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    env_cfg = cfg["env"]
    train_cfg = cfg["train"]
    paths_cfg = cfg["paths"]

    vec_env = make_vec_env(make_env(env_cfg), n_envs=8, seed=train_cfg.get("seed", 42))

    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        learning_rate=float(train_cfg["learning_rate"]),
        gamma=float(train_cfg["gamma"]),
        n_steps=int(train_cfg["n_steps"]),
        batch_size=int(train_cfg["batch_size"]),
    )

    model.learn(total_timesteps=int(train_cfg["total_timesteps"]))

    out_dir = Path(paths_cfg["model_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / paths_cfg["model_name"]
    model.save(model_path)
    print(f"Model saved to: {model_path}.zip")


if __name__ == "__main__":
    main()
