from __future__ import annotations

from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

try:
    from stable_baselines3 import PPO
except Exception:  # pragma: no cover
    PPO = None


class PolicyControllerNode(Node):
    def __init__(self) -> None:
        super().__init__("policy_controller")

        self.declare_parameter("model_path", "")
        self.declare_parameter("max_linear_speed", 2.0)
        self.declare_parameter("max_yaw_rate", 1.0)
        self.declare_parameter("goal_tolerance", 0.6)
        self.declare_parameter("goal_x", 8.0)
        self.declare_parameter("goal_y", 8.0)

        self.model_path = self.get_parameter("model_path").value
        self.max_linear_speed = float(self.get_parameter("max_linear_speed").value)
        self.max_yaw_rate = float(self.get_parameter("max_yaw_rate").value)
        self.goal_tolerance = float(self.get_parameter("goal_tolerance").value)
        self.goal = np.array(
            [
                float(self.get_parameter("goal_x").value),
                float(self.get_parameter("goal_y").value),
            ],
            dtype=np.float32,
        )

        self.model = None
        if self.model_path:
            self.model = self._load_model(self.model_path)

        self.position = np.zeros(2, dtype=np.float32)
        self.velocity = np.zeros(2, dtype=np.float32)
        self.last_obs = None

        self.odom_sub = self.create_subscription(Odometry, "/drone/odom", self._on_odom, 10)
        self.goal_sub = self.create_subscription(PoseStamped, "/drone/goal", self._on_goal, 10)
        self.cmd_pub = self.create_publisher(Twist, "/drone/cmd_vel", 10)
        self.timer = self.create_timer(0.05, self._control_loop)

        self.get_logger().info("Policy controller started.")

    def _load_model(self, path_value: str):
        if PPO is None:
            self.get_logger().warn("stable-baselines3 not installed. Falling back to heuristic control.")
            return None

        path = Path(path_value)
        if path.suffix != ".zip":
            path = path.with_suffix(".zip")

        if not path.exists():
            self.get_logger().warn(f"Model not found at {path}. Falling back to heuristic control.")
            return None

        self.get_logger().info(f"Loading PPO model: {path}")
        return PPO.load(path)

    def _on_odom(self, msg: Odometry) -> None:
        self.position = np.array(
            [msg.pose.pose.position.x, msg.pose.pose.position.y],
            dtype=np.float32,
        )
        self.velocity = np.array(
            [msg.twist.twist.linear.x, msg.twist.twist.linear.y],
            dtype=np.float32,
        )
        goal_delta = self.goal - self.position
        self.last_obs = np.array(
            [
                self.position[0],
                self.position[1],
                self.velocity[0],
                self.velocity[1],
                goal_delta[0],
                goal_delta[1],
                0.0,
                0.0,
                10.0,
            ],
            dtype=np.float32,
        )

    def _on_goal(self, msg: PoseStamped) -> None:
        self.goal = np.array([msg.pose.position.x, msg.pose.position.y], dtype=np.float32)

    def _heuristic_action(self) -> np.ndarray:
        goal_delta = self.goal - self.position
        norm = np.linalg.norm(goal_delta) + 1e-6
        return np.clip(goal_delta / norm, -1.0, 1.0)

    def _control_loop(self) -> None:
        if self.last_obs is None:
            return

        dist = float(np.linalg.norm(self.goal - self.position))
        cmd = Twist()
        if dist <= self.goal_tolerance:
            self.cmd_pub.publish(cmd)
            return

        if self.model is not None:
            action, _ = self.model.predict(self.last_obs, deterministic=True)
            action = np.array(action, dtype=np.float32).reshape(2)
        else:
            action = self._heuristic_action()

        cmd.linear.x = float(action[0] * self.max_linear_speed)
        cmd.linear.y = float(action[1] * self.max_linear_speed)
        cmd.angular.z = float(np.clip(action[1], -1.0, 1.0) * self.max_yaw_rate)
        self.cmd_pub.publish(cmd)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PolicyControllerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
