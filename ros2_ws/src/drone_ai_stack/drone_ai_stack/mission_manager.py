from __future__ import annotations

from typing import List

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node


class MissionManagerNode(Node):
    def __init__(self) -> None:
        super().__init__("mission_manager")
        self.declare_parameter("loop_waypoints", False)
        self.declare_parameter(
            "waypoints",
            [
                [2.0, 2.0, 2.0],
                [8.0, 2.0, 2.0],
                [8.0, 8.0, 2.0],
                [2.0, 8.0, 2.0],
            ],
        )

        self.loop_waypoints = bool(self.get_parameter("loop_waypoints").value)
        raw_wps = self.get_parameter("waypoints").value
        self.waypoints: List[List[float]] = [list(map(float, wp)) for wp in raw_wps]
        self.index = 0

        self.current_xyz = [0.0, 0.0, 0.0]
        self.goal_pub = self.create_publisher(PoseStamped, "/drone/goal", 10)
        self.odom_sub = self.create_subscription(Odometry, "/drone/odom", self._on_odom, 10)
        self.timer = self.create_timer(0.5, self._tick)

        self.get_logger().info(f"Mission manager loaded {len(self.waypoints)} waypoints.")

    def _on_odom(self, msg: Odometry) -> None:
        self.current_xyz = [
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.position.z,
        ]

    def _tick(self) -> None:
        if not self.waypoints:
            return

        goal = self.waypoints[self.index]
        dx = goal[0] - self.current_xyz[0]
        dy = goal[1] - self.current_xyz[1]
        dz = goal[2] - self.current_xyz[2]
        dist = (dx * dx + dy * dy + dz * dz) ** 0.5

        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.pose.position.x = goal[0]
        msg.pose.position.y = goal[1]
        msg.pose.position.z = goal[2]
        msg.pose.orientation.w = 1.0
        self.goal_pub.publish(msg)

        if dist < 0.6:
            self.index += 1
            if self.index >= len(self.waypoints):
                if self.loop_waypoints:
                    self.index = 0
                else:
                    self.index = len(self.waypoints) - 1


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionManagerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
