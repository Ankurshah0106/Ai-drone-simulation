from __future__ import annotations

import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

try:
    import airsim
except Exception:  # pragma: no cover
    airsim = None


class AirSimBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("airsim_bridge")
        self.declare_parameter("host_ip", "127.0.0.1")
        self.declare_parameter("vehicle_name", "")
        self.declare_parameter("frame_id", "map")
        self.declare_parameter("publish_rate_hz", 20.0)
        self.declare_parameter("command_scale_xy", 2.0)
        self.declare_parameter("command_scale_z", 1.0)

        self.host_ip = str(self.get_parameter("host_ip").value)
        self.vehicle_name = str(self.get_parameter("vehicle_name").value)
        self.frame_id = str(self.get_parameter("frame_id").value)
        self.publish_rate_hz = float(self.get_parameter("publish_rate_hz").value)
        self.command_scale_xy = float(self.get_parameter("command_scale_xy").value)
        self.command_scale_z = float(self.get_parameter("command_scale_z").value)

        self.odom_pub = self.create_publisher(Odometry, "/drone/odom", 10)
        self.cmd_sub = self.create_subscription(Twist, "/drone/cmd_vel", self._on_cmd, 10)

        self.client = None
        self.last_cmd = Twist()

        self._connect_airsim()
        self.timer = self.create_timer(1.0 / self.publish_rate_hz, self._publish_odom)

    def _connect_airsim(self) -> None:
        if airsim is None:
            self.get_logger().error("airsim Python package not installed.")
            return

        self.client = airsim.MultirotorClient(ip=self.host_ip)
        self.client.confirmConnection()
        self.client.enableApiControl(True, vehicle_name=self.vehicle_name)
        self.client.armDisarm(True, vehicle_name=self.vehicle_name)
        self.client.takeoffAsync(vehicle_name=self.vehicle_name).join()
        self.get_logger().info("Connected to AirSim and performed takeoff.")

    def _on_cmd(self, msg: Twist) -> None:
        self.last_cmd = msg
        if self.client is None:
            return

        vx = msg.linear.x * self.command_scale_xy
        vy = msg.linear.y * self.command_scale_xy
        vz = -msg.linear.z * self.command_scale_z
        yaw_rate = msg.angular.z

        self.client.moveByVelocityAsync(
            vx=vx,
            vy=vy,
            vz=vz,
            duration=0.1,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=yaw_rate),
            vehicle_name=self.vehicle_name,
        )

    def _publish_odom(self) -> None:
        if self.client is None:
            return

        state = self.client.getMultirotorState(vehicle_name=self.vehicle_name)
        kin = state.kinematics_estimated

        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.child_frame_id = "base_link"

        msg.pose.pose.position.x = float(kin.position.x_val)
        msg.pose.pose.position.y = float(kin.position.y_val)
        msg.pose.pose.position.z = float(-kin.position.z_val)

        msg.twist.twist.linear.x = float(kin.linear_velocity.x_val)
        msg.twist.twist.linear.y = float(kin.linear_velocity.y_val)
        msg.twist.twist.linear.z = float(-kin.linear_velocity.z_val)

        self.odom_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AirSimBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.client is not None:
            node.client.landAsync(vehicle_name=node.vehicle_name).join()
            time.sleep(0.5)
            node.client.armDisarm(False, vehicle_name=node.vehicle_name)
            node.client.enableApiControl(False, vehicle_name=node.vehicle_name)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
