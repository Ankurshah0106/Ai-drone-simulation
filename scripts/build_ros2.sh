#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS_DIR="$ROOT_DIR/ros2_ws"

if ! command -v colcon >/dev/null 2>&1; then
  echo "colcon not found. Install ROS2 + colcon first."
  exit 1
fi

cd "$WS_DIR"
colcon build --symlink-install

echo "Build complete. Source with: source $WS_DIR/install/setup.bash"
