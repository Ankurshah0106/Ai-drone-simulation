# AI Drone Simulation (RL + ROS2 + Gazebo/AirSim)

This project now has two layers:

1. `Python RL layer` for fast training/evaluation.
2. `ROS2 simulation layer` for 3D-style robotics workflows with Gazebo or AirSim bridge.

## Project layout

```text
ai-drone-simulation/
  ai/
    train_ppo.py
    evaluate.py
  env/
    drone_env.py
  sim/
    run_demo.py
  configs/
    default.yaml
  ros2_ws/
    src/drone_ai_stack/
      drone_ai_stack/
        policy_controller.py
        mission_manager.py
        airsim_bridge.py
      launch/
        gazebo_ai.launch.py
        airsim_ai.launch.py
      config/params.yaml
      worlds/drone_world.sdf
  scripts/
    build_ros2.sh
    run_ros2_gazebo.sh
    run_ros2_airsim.sh
    train_and_eval.sh
```

## 1) RL training (baseline)

```bash
cd "/Users/ankurshah/Documents/New project/ai-drone-simulation"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./scripts/train_and_eval.sh
```

This produces model file:

- `models/ppo_drone_nav.zip`

## 2) ROS2 workspace build

Prerequisites:

- ROS2 Humble (or Iron)
- `colcon`
- `rosdep`

Build:

```bash
cd "/Users/ankurshah/Documents/New project/ai-drone-simulation"
./scripts/build_ros2.sh
```

## 3) Run with Gazebo stack

Use when you have a ROS2/Gazebo drone setup publishing `/drone/odom` and consuming `/drone/cmd_vel`.

```bash
cd "/Users/ankurshah/Documents/New project/ai-drone-simulation"
./scripts/run_ros2_gazebo.sh
```

Launched ROS2 nodes:

- `policy_controller` (loads PPO model, publishes velocity commands)
- `mission_manager` (publishes dynamic waypoints to `/drone/goal`)

## 4) Run with AirSim bridge

Install bridge deps in your Python environment:

```bash
pip install -r requirements_ros2_airsim.txt
```

Start AirSim UE scene first, then:

```bash
cd "/Users/ankurshah/Documents/New project/ai-drone-simulation"
./scripts/run_ros2_airsim.sh
```

Launched ROS2 nodes:

- `airsim_bridge` (maps AirSim state to `/drone/odom`, applies `/drone/cmd_vel`)
- `policy_controller`
- `mission_manager`

## ROS topics used

- Input odometry: `/drone/odom` (`nav_msgs/Odometry`)
- Command output: `/drone/cmd_vel` (`geometry_msgs/Twist`)
- Mission goal: `/drone/goal` (`geometry_msgs/PoseStamped`)

## Key AI behavior

- If model exists at `models/ppo_drone_nav.zip`, controller uses PPO policy.
- If model is missing, controller falls back to heuristic navigation.
- Mission manager can stream waypoint missions through ROS2 params.

## Resume-ready impact lines

- Built an end-to-end autonomous drone stack with PPO policy and ROS2 runtime nodes.
- Integrated AI control with simulation backends (Gazebo and AirSim bridge).
- Designed reusable interfaces (`/drone/odom`, `/drone/cmd_vel`, `/drone/goal`) for simulator-independent control.
