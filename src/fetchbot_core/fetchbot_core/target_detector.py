#!/usr/bin/env python3
"""ROS 2 node for red target perception using camera RGB + LiDAR + TF."""

from __future__ import annotations

import math

from fetchbot_core.vision_math import (
    detect_red_target_rgb,
    estimate_target_point_in_base,
)
from fetchbot_interfaces.msg import TargetDetection
from geometry_msgs.msg import PoseStamped
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, LaserScan
import tf2_ros
from visualization_msgs.msg import Marker


def _decode_rgb_image(msg: Image) -> np.ndarray | None:
    """Decode sensor_msgs/Image (rgb8 or bgr8) to an (H, W, 3) uint8 RGB array."""
    encoding = msg.encoding.lower()
    if encoding not in ('rgb8', 'bgr8'):
        return None

    height = int(msg.height)
    width = int(msg.width)
    step = int(msg.step)
    if height <= 0 or width <= 0 or step < width * 3:
        return None

    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if raw.size < height * step:
        return None

    rows = raw[: height * step].reshape((height, step))
    img = rows[:, : width * 3].reshape((height, width, 3))
    if encoding == 'bgr8':
        return img[:, :, ::-1]
    return img


def _quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    """Extract yaw angle (radians) around Z from a quaternion."""
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


class TargetDetectorNode(Node):
    """Detects red targets from /camera/image_raw + /scan and publishes pose in map frame."""

    def __init__(self) -> None:
        super().__init__('target_detector')

        self.declare_parameter('min_area_px', 120)
        self.declare_parameter('hfov_rad', 1.0856)
        self.declare_parameter('standoff_m', 0.45)
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('target_label', 'red_target')

        self._latest_scan: LaserScan | None = None
        self._encoding_warned: bool = False
        self._tf_warned: bool = False
        self._marker_active: bool = False

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        self._scan_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self._on_scan,
            qos_profile_sensor_data,
        )
        self._image_sub = self.create_subscription(
            Image,
            '/camera/image_raw',
            self._on_image,
            qos_profile_sensor_data,
        )

        self._detection_pub = self.create_publisher(
            TargetDetection,
            '/fetchbot/target_detection',
            10,
        )
        self._marker_pub = self.create_publisher(
            Marker,
            '/fetchbot/target_marker',
            10,
        )

        self.get_logger().info('TargetDetectorNode ready.')

    def _on_scan(self, msg: LaserScan) -> None:
        self._latest_scan = msg

    def _publish_not_detected(self, map_frame: str) -> None:
        now_msg = self.get_clock().now().to_msg()
        det = TargetDetection()
        det.detected = False
        det.label = ''
        det.pose = PoseStamped()
        det.pose.header.frame_id = map_frame
        det.pose.header.stamp = now_msg
        self._detection_pub.publish(det)

        if self._marker_active:
            marker = Marker()
            marker.header.frame_id = map_frame
            marker.header.stamp = now_msg
            marker.ns = 'red_target'
            marker.id = 0
            marker.action = Marker.DELETE
            self._marker_pub.publish(marker)
            self._marker_active = False

    def _publish_target_marker(self, map_frame: str, map_x: float, map_y: float) -> None:
        marker = Marker()
        marker.header.frame_id = map_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'red_target'
        marker.id = 0
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position.x = map_x
        marker.pose.position.y = map_y
        marker.pose.position.z = 0.125
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.25
        marker.scale.y = 0.25
        marker.scale.z = 0.25
        marker.color.r = 1.0
        marker.color.g = 0.1
        marker.color.b = 0.1
        marker.color.a = 0.9
        self._marker_pub.publish(marker)
        self._marker_active = True

    def _on_image(self, msg: Image) -> None:
        map_frame = str(self.get_parameter('map_frame').value)
        base_frame = str(self.get_parameter('base_frame').value)
        min_area_px = int(self.get_parameter('min_area_px').value)
        hfov_rad = float(self.get_parameter('hfov_rad').value)
        standoff_m = float(self.get_parameter('standoff_m').value)
        target_label = str(self.get_parameter('target_label').value)

        rgb = _decode_rgb_image(msg)
        if rgb is None:
            if not self._encoding_warned:
                self.get_logger().warn(
                    f'Unsupported or invalid image encoding "{msg.encoding}"; '
                    'expected rgb8 or bgr8.'
                )
                self._encoding_warned = True
            self._publish_not_detected(map_frame)
            return

        visual = detect_red_target_rgb(
            rgb_image=rgb,
            min_area_px=min_area_px,
            hfov_rad=hfov_rad,
        )
        if not visual.detected or self._latest_scan is None:
            self._publish_not_detected(map_frame)
            return

        scan = self._latest_scan
        scan_ranges = np.asarray(scan.ranges, dtype=np.float64)
        base_pt = estimate_target_point_in_base(
            bearing_rad=visual.bearing_rad,
            scan_ranges=scan_ranges,
            angle_min=float(scan.angle_min),
            angle_increment=float(scan.angle_increment),
            standoff_m=standoff_m,
        )
        if base_pt is None:
            self._publish_not_detected(map_frame)
            return

        try:
            transform = self._tf_buffer.lookup_transform(
                map_frame,
                base_frame,
                Time(),
                timeout=Duration(seconds=0.0),
            )
            self._tf_warned = False
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ) as exc:
            if not self._tf_warned:
                self.get_logger().warn(
                    f'TF lookup {map_frame} -> {base_frame} unavailable ({exc}); '
                    'skipping target publication.'
                )
                self._tf_warned = True
            self._publish_not_detected(map_frame)
            return

        base_x, base_y = base_pt
        t = transform.transform.translation
        q = transform.transform.rotation
        yaw = _quaternion_to_yaw(float(q.x), float(q.y), float(q.z), float(q.w))
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)

        map_x = float(t.x) + cos_y * base_x - sin_y * base_y
        map_y = float(t.y) + sin_y * base_x + cos_y * base_y
        goal_yaw = yaw + visual.bearing_rad

        now_msg = self.get_clock().now().to_msg()
        pose_stamped = PoseStamped()
        pose_stamped.header.frame_id = map_frame
        pose_stamped.header.stamp = now_msg
        pose_stamped.pose.position.x = map_x
        pose_stamped.pose.position.y = map_y
        pose_stamped.pose.position.z = 0.0
        pose_stamped.pose.orientation.z = math.sin(0.5 * goal_yaw)
        pose_stamped.pose.orientation.w = math.cos(0.5 * goal_yaw)

        detection = TargetDetection()
        detection.detected = True
        detection.label = target_label
        detection.pose = pose_stamped
        self._detection_pub.publish(detection)

        self._publish_target_marker(map_frame, map_x, map_y)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = TargetDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
