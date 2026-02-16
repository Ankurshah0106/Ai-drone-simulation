#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python -m ai.train_ppo --config configs/default.yaml
python -m ai.evaluate --config configs/default.yaml --episodes 10
