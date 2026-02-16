#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS_DIR="$ROOT_DIR/ros2_ws"
PARAMS_FILE="$WS_DIR/src/drone_ai_stack/config/params.yaml"
MODEL_PATH="$ROOT_DIR/models/ppo_drone_nav.zip"

source "$WS_DIR/install/setup.bash"

ros2 launch drone_ai_stack gazebo_ai.launch.py \
  params_file:="$PARAMS_FILE" \
  model_path:="$MODEL_PATH"
