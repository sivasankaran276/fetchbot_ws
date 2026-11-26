#!/usr/bin/env python3
"""ROS 2 node for occupancy-grid frontier detection and next-goal selection."""

from __future__ import annotations

import math

from fetchbot_core.frontier_math import Frontier, detect_frontiers, select_next_frontier
from fetchbot_interfaces.srv import GetNextFrontier
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
import tf2_ros
from visualization_msgs.msg import Marker, MarkerArray


class FrontierDetectorNode(Node):
    """Detects frontiers on /map, publishes RViz markers, and serves next goals."""

    def __init__(self) -> None:
        super().__init__('frontier_detector')

        self.declare_parameter('min_frontier_size', 5)
        self.declare_parameter('obstacle_clearance_cells', 2)
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('robot_frame', 'base_footprint')
        self.declare_parameter('blacklist_radius', 0.5)

        self._latest_map: OccupancyGrid | None = None
        self._blacklist: list[tuple[float, float]] = []
        self._tf_warned: bool = False

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._map_sub = self.create_subscription(
            OccupancyGrid,
            '/map',
            self._on_map,
            map_qos,
        )

        self._marker_pub = self.create_publisher(
            MarkerArray,
            '/fetchbot/frontiers',
            10,
        )

        self._frontier_srv = self.create_service(
            GetNextFrontier,
            '/fetchbot/get_next_frontier',
            self._handle_get_next_frontier,
        )

        self.get_logger().info('FrontierDetectorNode ready.')

    def _lookup_robot_xy(self, map_frame: str, robot_frame: str) -> tuple[float, float]:
        """Look up map -> robot_frame translation, falling back gracefully to (0.0, 0.0)."""
        try:
            transform = self._tf_buffer.lookup_transform(
                map_frame,
                robot_frame,
                Time(),
                timeout=Duration(seconds=0.0),
            )
            self._tf_warned = False
            tx = float(transform.transform.translation.x)
            ty = float(transform.transform.translation.y)
            return tx, ty
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ) as exc:
            if not self._tf_warned:
                self.get_logger().warn(
                    f'TF lookup {map_frame} -> {robot_frame} unavailable ({exc}); '
                    'falling back to (0.0, 0.0).'
                )
                self._tf_warned = True
            return 0.0, 0.0

    def _compute_frontiers(self) -> tuple[list[Frontier], Frontier | None, float, float]:
        """Run frontier detection on the latest occupancy grid and publish RViz markers."""
        map_frame = str(self.get_parameter('map_frame').value)
        robot_frame = str(self.get_parameter('robot_frame').value)
        min_frontier_size = int(self.get_parameter('min_frontier_size').value)
        obstacle_clearance_cells = int(self.get_parameter('obstacle_clearance_cells').value)
        blacklist_radius = float(self.get_parameter('blacklist_radius').value)

        robot_x, robot_y = self._lookup_robot_xy(map_frame, robot_frame)

        if self._latest_map is None:
            return [], None, robot_x, robot_y

        info = self._latest_map.info
        width = int(info.width)
        height = int(info.height)
        if width <= 0 or height <= 0 or len(self._latest_map.data) != width * height:
            self._publish_markers([], None, map_frame)
            return [], None, robot_x, robot_y

        grid = np.asarray(self._latest_map.data, dtype=np.int8).reshape((height, width))
        frontiers = detect_frontiers(
            grid=grid,
            resolution=float(info.resolution),
            origin_x=float(info.origin.position.x),
            origin_y=float(info.origin.position.y),
            robot_x=robot_x,
            robot_y=robot_y,
            min_frontier_size=min_frontier_size,
            obstacle_clearance_cells=obstacle_clearance_cells,
        )
        selected = select_next_frontier(
            frontiers=frontiers,
            blacklist=self._blacklist,
            blacklist_radius=blacklist_radius,
        )
        self._publish_markers(frontiers, selected, map_frame)
        return frontiers, selected, robot_x, robot_y

    def _publish_markers(
        self,
        frontiers: list[Frontier],
        selected: Frontier | None,
        map_frame: str,
    ) -> None:
        """Publish MarkerArray on /fetchbot/frontiers starting with DELETEALL."""
        now_msg = self.get_clock().now().to_msg()
        marker_array = MarkerArray()

        clear_marker = Marker()
        clear_marker.header.frame_id = map_frame
        clear_marker.header.stamp = now_msg
        clear_marker.ns = 'frontiers'
        clear_marker.id = 0
        clear_marker.action = Marker.DELETEALL
        marker_array.markers.append(clear_marker)

        for idx, frontier in enumerate(frontiers, start=1):
            marker = Marker()
            marker.header.frame_id = map_frame
            marker.header.stamp = now_msg
            marker.ns = 'frontiers'
            marker.id = idx
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = frontier.centroid_x
            marker.pose.position.y = frontier.centroid_y
            marker.pose.position.z = 0.1
            marker.pose.orientation.w = 1.0

            is_selected = selected is not None and frontier == selected
            diameter = 0.28 if is_selected else 0.18
            marker.scale.x = diameter
            marker.scale.y = diameter
            marker.scale.z = diameter

            if is_selected:
                marker.color.r = 0.0
                marker.color.g = 1.0
                marker.color.b = 0.2
                marker.color.a = 0.95
            else:
                marker.color.r = 0.0
                marker.color.g = 0.7
                marker.color.b = 1.0
                marker.color.a = 0.85

            marker_array.markers.append(marker)

        self._marker_pub.publish(marker_array)

    def _on_map(self, msg: OccupancyGrid) -> None:
        """Store latest SLAM map and update RViz frontier markers."""
        self._latest_map = msg
        self._compute_frontiers()

    def _handle_get_next_frontier(
        self,
        request: GetNextFrontier.Request,
        response: GetNextFrontier.Response,
    ) -> GetNextFrontier.Response:
        """Return the highest-priority frontier goal PoseStamped in map_frame."""
        del request
        map_frame = str(self.get_parameter('map_frame').value)
        _, selected, robot_x, robot_y = self._compute_frontiers()

        goal = PoseStamped()
        goal.header.frame_id = map_frame
        goal.header.stamp = self.get_clock().now().to_msg()

        if selected is None:
            response.found = False
            response.goal = goal
            self.get_logger().info('No remaining frontiers found.')
            return response

        yaw = math.atan2(selected.centroid_y - robot_y, selected.centroid_x - robot_x)
        goal.pose.position.x = selected.centroid_x
        goal.pose.position.y = selected.centroid_y
        goal.pose.position.z = 0.0
        goal.pose.orientation.z = math.sin(yaw * 0.5)
        goal.pose.orientation.w = math.cos(yaw * 0.5)

        response.found = True
        response.goal = goal
        self.get_logger().info(
            f'Selected frontier at ({selected.centroid_x:.2f}, {selected.centroid_y:.2f}), '
            f'size={selected.size}, dist={selected.distance:.2f} m'
        )
        return response


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = FrontierDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
