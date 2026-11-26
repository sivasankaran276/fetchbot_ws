#!/usr/bin/env python3
"""Phase 1 & 2 Behavior Tree mission executive using py_trees and py_trees_ros."""

from __future__ import annotations

from typing import Any

from action_msgs.msg import GoalStatus
from fetchbot_interfaces.msg import TargetDetection
from fetchbot_interfaces.srv import GetNextFrontier
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
import py_trees
import py_trees_ros
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.time import Time


def _elapsed_sec(node: Node, start_time: Time) -> float:
    """Compute elapsed ROS clock seconds since start_time."""
    return (node.get_clock().now() - start_time).nanoseconds * 1e-9


class ApproachTargetBranch(py_trees.behaviour.Behaviour):
    """Latches a detected target pose, navigates to it via Nav2, and holds once fetched."""

    def __init__(
        self,
        name: str = 'ApproachTargetBranch',
        nav_timeout_sec: float = 60.0,
    ) -> None:
        super().__init__(name=name)
        self.node: Node | None = None
        self._sub = None
        self._action_client: ActionClient | None = None
        self._latest_detection: TargetDetection | None = None
        self._latched_pose: PoseStamped | None = None
        self._latched_label: str = ''
        self._target_fetched: bool = False
        self._fetched_logged: bool = False
        self._waiting_logged: bool = False

        self._send_goal_future = None
        self._goal_handle = None
        self._result_future = None
        self._start_time: Time | None = None
        self._nav_timeout_sec = nav_timeout_sec

        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key='target_detected', access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(key='target_label', access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(key='target_pose', access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(key='target_fetched', access=py_trees.common.Access.READ)
        self.blackboard.register_key(key='target_fetched', access=py_trees.common.Access.WRITE)

    def setup(self, **kwargs: Any) -> None:
        self.node = kwargs['node']
        self._sub = self.node.create_subscription(
            TargetDetection,
            '/fetchbot/target_detection',
            self._on_target_detection,
            10,
        )
        self._action_client = ActionClient(
            self.node,
            NavigateToPose,
            '/navigate_to_pose',
        )

    def _on_target_detection(self, msg: TargetDetection) -> None:
        self._latest_detection = msg

    def _reset_nav_state(self, clear_latch: bool = False) -> None:
        self._send_goal_future = None
        self._goal_handle = None
        self._result_future = None
        self._start_time = None
        self._waiting_logged = False
        if clear_latch:
            self._latched_pose = None
            self._latched_label = ''

    def update(self) -> py_trees.common.Status:
        assert self.node is not None and self._action_client is not None

        if self._target_fetched:
            self.blackboard.target_fetched = True
            return py_trees.common.Status.SUCCESS

        if self._latched_pose is None:
            if self._latest_detection is None or not self._latest_detection.detected:
                self.blackboard.target_detected = False
                return py_trees.common.Status.FAILURE

            self._latched_pose = self._latest_detection.pose
            self._latched_label = self._latest_detection.label
            self.blackboard.target_detected = True
            self.blackboard.target_label = self._latched_label
            self.blackboard.target_pose = self._latched_pose

            pos = self._latched_pose.pose.position
            self.node.get_logger().info(
                f'Target "{self._latched_label}" detected at '
                f'({pos.x:.2f}, {pos.y:.2f}); latching pose and preempting exploration.'
            )

        # Phase 1: send latched target pose to Nav2
        if self._send_goal_future is None and self._goal_handle is None:
            if not self._action_client.server_is_ready():
                if not self._waiting_logged:
                    self.node.get_logger().info(
                        'Waiting for /navigate_to_pose action server to approach target...'
                    )
                    self._waiting_logged = True
                return py_trees.common.Status.RUNNING

            self._waiting_logged = False
            goal_msg = NavigateToPose.Goal()
            goal_msg.pose = self._latched_pose
            self._send_goal_future = self._action_client.send_goal_async(goal_msg)
            self._start_time = self.node.get_clock().now()
            pos = self._latched_pose.pose.position
            self.node.get_logger().info(
                f'Approaching target "{self._latched_label}" at ({pos.x:.2f}, {pos.y:.2f}).'
            )
            return py_trees.common.Status.RUNNING

        # Phase 2: await goal acceptance
        if self._goal_handle is None and self._send_goal_future is not None:
            if not self._send_goal_future.done():
                if (
                    self._start_time is not None
                    and _elapsed_sec(self.node, self._start_time) > self._nav_timeout_sec
                ):
                    self.node.get_logger().warn('Target approach goal response timed out.')
                    self._reset_nav_state(clear_latch=True)
                    return py_trees.common.Status.FAILURE
                return py_trees.common.Status.RUNNING

            try:
                goal_handle = self._send_goal_future.result()
            except Exception as exc:  # noqa: BLE001
                self.node.get_logger().warn(f'Target approach send_goal failed: {exc}')
                self._reset_nav_state(clear_latch=True)
                return py_trees.common.Status.FAILURE

            self._send_goal_future = None
            if goal_handle is None or not goal_handle.accepted:
                self.node.get_logger().warn('Target approach goal rejected by Nav2.')
                self._reset_nav_state(clear_latch=True)
                return py_trees.common.Status.FAILURE

            self._goal_handle = goal_handle
            self._result_future = goal_handle.get_result_async()
            return py_trees.common.Status.RUNNING

        # Phase 3: monitor Nav2 target approach result
        if self._result_future is not None and self._result_future.done():
            try:
                wrapped_result = self._result_future.result()
            except Exception as exc:  # noqa: BLE001
                self.node.get_logger().warn(f'Target approach result error: {exc}')
                self._reset_nav_state(clear_latch=True)
                return py_trees.common.Status.FAILURE

            self._reset_nav_state(clear_latch=False)
            if wrapped_result is not None and wrapped_result.status == GoalStatus.STATUS_SUCCEEDED:
                self._target_fetched = True
                self.blackboard.target_fetched = True
                if not self._fetched_logged:
                    self.node.get_logger().info('TARGET FETCHED! Mission complete.')
                    self._fetched_logged = True
                return py_trees.common.Status.SUCCESS

            status_code = wrapped_result.status if wrapped_result is not None else -1
            self.node.get_logger().warn(
                f'Target approach failed with Nav2 status={status_code}; releasing latch.'
            )
            self._reset_nav_state(clear_latch=True)
            return py_trees.common.Status.FAILURE

        if (
            self._start_time is not None
            and _elapsed_sec(self.node, self._start_time) > self._nav_timeout_sec
        ):
            self.node.get_logger().warn(
                f'Target approach timed out after {self._nav_timeout_sec:.1f} s.'
            )
            if self._goal_handle is not None:
                self._goal_handle.cancel_goal_async()
            self._reset_nav_state(clear_latch=True)
            return py_trees.common.Status.FAILURE

        return py_trees.common.Status.RUNNING

    def terminate(self, new_status: py_trees.common.Status) -> None:
        if new_status == py_trees.common.Status.INVALID and self._goal_handle is not None:
            if self.node is not None:
                self.node.get_logger().info('Canceling active target approach goal.')
            self._goal_handle.cancel_goal_async()
            self._reset_nav_state(clear_latch=False)


class RequestFrontier(py_trees.behaviour.Behaviour):
    """Non-blocking service client requesting the next frontier goal."""

    def __init__(
        self,
        name: str = 'RequestFrontier',
        service_timeout_sec: float = 5.0,
    ) -> None:
        super().__init__(name=name)
        self.node: Node | None = None
        self._client = None
        self._future = None
        self._request_start: Time | None = None
        self._service_timeout_sec = service_timeout_sec
        self._waiting_logged = False

        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key='frontier_goal', access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(
            key='exploration_complete', access=py_trees.common.Access.WRITE
        )
        self.blackboard.register_key(key='needs_recovery', access=py_trees.common.Access.READ)
        self.blackboard.register_key(key='needs_recovery', access=py_trees.common.Access.WRITE)

    def setup(self, **kwargs: Any) -> None:
        self.node = kwargs['node']
        self._client = self.node.create_client(
            GetNextFrontier,
            '/fetchbot/get_next_frontier',
        )

    def initialise(self) -> None:
        self._future = None
        self._request_start = None
        self._waiting_logged = False

    def update(self) -> py_trees.common.Status:
        assert self.node is not None and self._client is not None

        if self.blackboard.needs_recovery:
            return py_trees.common.Status.FAILURE

        if self._future is None:
            if not self._client.service_is_ready():
                if not self._waiting_logged:
                    self.node.get_logger().info(
                        'Waiting for /fetchbot/get_next_frontier service...'
                    )
                    self._waiting_logged = True
                return py_trees.common.Status.RUNNING

            self._waiting_logged = False
            self._future = self._client.call_async(GetNextFrontier.Request())
            self._request_start = self.node.get_clock().now()
            return py_trees.common.Status.RUNNING

        if not self._future.done():
            if (
                self._request_start is not None
                and _elapsed_sec(self.node, self._request_start) > self._service_timeout_sec
            ):
                self.node.get_logger().warn('Timed out waiting for /fetchbot/get_next_frontier.')
                self._future.cancel()
                self._future = None
                self.blackboard.frontier_goal = None
                self.blackboard.exploration_complete = False
                self.blackboard.needs_recovery = True
                return py_trees.common.Status.FAILURE
            return py_trees.common.Status.RUNNING

        try:
            response = self._future.result()
        except Exception as exc:  # noqa: BLE001
            self.node.get_logger().error(f'Frontier service call failed: {exc}')
            self._future = None
            self.blackboard.frontier_goal = None
            self.blackboard.exploration_complete = False
            self.blackboard.needs_recovery = True
            return py_trees.common.Status.FAILURE

        self._future = None
        if response is not None and response.found:
            self.blackboard.frontier_goal = response.goal
            self.blackboard.exploration_complete = False
            self.blackboard.needs_recovery = False
            return py_trees.common.Status.SUCCESS

        self.blackboard.frontier_goal = None
        self.blackboard.exploration_complete = True
        self.blackboard.needs_recovery = False
        return py_trees.common.Status.FAILURE

    def terminate(self, new_status: py_trees.common.Status) -> None:
        if new_status == py_trees.common.Status.INVALID and self._future is not None:
            if not self._future.done():
                self._future.cancel()
            self._future = None


class NavigateToFrontier(py_trees.behaviour.Behaviour):
    """Non-blocking Nav2 NavigateToPose action client with timeout and preemption."""

    def __init__(
        self,
        name: str = 'NavigateToFrontier',
        nav_timeout_sec: float = 60.0,
    ) -> None:
        super().__init__(name=name)
        self.node: Node | None = None
        self._action_client: ActionClient | None = None
        self._send_goal_future = None
        self._goal_handle = None
        self._result_future = None
        self._start_time: Time | None = None
        self._nav_timeout_sec = nav_timeout_sec
        self._waiting_logged = False

        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key='frontier_goal', access=py_trees.common.Access.READ)
        self.blackboard.register_key(key='needs_recovery', access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(
            key='exploration_complete', access=py_trees.common.Access.WRITE
        )

    def setup(self, **kwargs: Any) -> None:
        self.node = kwargs['node']
        self._action_client = ActionClient(
            self.node,
            NavigateToPose,
            '/navigate_to_pose',
        )

    def initialise(self) -> None:
        self._send_goal_future = None
        self._goal_handle = None
        self._result_future = None
        self._start_time = None
        self._waiting_logged = False

    def _fail_with_recovery(self, reason: str) -> py_trees.common.Status:
        if self.node is not None:
            self.node.get_logger().warn(f'Navigation failed ({reason}); requesting recovery spin.')
        self.blackboard.exploration_complete = False
        self.blackboard.needs_recovery = True
        self._send_goal_future = None
        self._goal_handle = None
        self._result_future = None
        return py_trees.common.Status.FAILURE

    def update(self) -> py_trees.common.Status:
        assert self.node is not None and self._action_client is not None

        goal_pose = self.blackboard.frontier_goal
        if goal_pose is None:
            return self._fail_with_recovery('no frontier_goal on blackboard')

        # Phase 1: send goal when Nav2 action server is ready
        if self._send_goal_future is None and self._goal_handle is None:
            if not self._action_client.server_is_ready():
                if not self._waiting_logged:
                    self.node.get_logger().info('Waiting for /navigate_to_pose action server...')
                    self._waiting_logged = True
                return py_trees.common.Status.RUNNING

            self._waiting_logged = False
            goal_msg = NavigateToPose.Goal()
            goal_msg.pose = goal_pose
            self._send_goal_future = self._action_client.send_goal_async(goal_msg)
            self._start_time = self.node.get_clock().now()
            pos = goal_pose.pose.position
            self.node.get_logger().info(
                f'Sending Nav2 goal to ({pos.x:.2f}, {pos.y:.2f}).'
            )
            return py_trees.common.Status.RUNNING

        # Phase 2: check goal acceptance
        if self._goal_handle is None and self._send_goal_future is not None:
            if not self._send_goal_future.done():
                if (
                    self._start_time is not None
                    and _elapsed_sec(self.node, self._start_time) > self._nav_timeout_sec
                ):
                    return self._fail_with_recovery('goal response timeout')
                return py_trees.common.Status.RUNNING

            try:
                goal_handle = self._send_goal_future.result()
            except Exception as exc:  # noqa: BLE001
                return self._fail_with_recovery(f'send_goal error: {exc}')

            self._send_goal_future = None
            if goal_handle is None or not goal_handle.accepted:
                return self._fail_with_recovery('goal rejected by Nav2')

            self._goal_handle = goal_handle
            self._result_future = goal_handle.get_result_async()
            return py_trees.common.Status.RUNNING

        # Phase 3: monitor active navigation execution
        if self._result_future is not None and self._result_future.done():
            try:
                wrapped_result = self._result_future.result()
            except Exception as exc:  # noqa: BLE001
                return self._fail_with_recovery(f'result error: {exc}')

            self._goal_handle = None
            self._result_future = None
            if wrapped_result is not None and wrapped_result.status == GoalStatus.STATUS_SUCCEEDED:
                self.blackboard.needs_recovery = False
                self.node.get_logger().info('Reached frontier goal.')
                return py_trees.common.Status.SUCCESS

            status_code = wrapped_result.status if wrapped_result is not None else -1
            return self._fail_with_recovery(f'Nav2 finished with status={status_code}')

        if (
            self._start_time is not None
            and _elapsed_sec(self.node, self._start_time) > self._nav_timeout_sec
        ):
            if self._goal_handle is not None:
                self._goal_handle.cancel_goal_async()
            return self._fail_with_recovery(
                f'navigation timeout ({self._nav_timeout_sec:.1f} s)'
            )

        return py_trees.common.Status.RUNNING

    def terminate(self, new_status: py_trees.common.Status) -> None:
        if new_status == py_trees.common.Status.INVALID and self._goal_handle is not None:
            if self.node is not None:
                self.node.get_logger().info('Canceling active Nav2 goal.')
            self._goal_handle.cancel_goal_async()
        self._send_goal_future = None
        self._goal_handle = None
        self._result_future = None


class RecoverySpin(py_trees.behaviour.Behaviour):
    """Publishes a 0.4 rad/s yaw twist on /cmd_vel for 2 seconds, then stops cleanly."""

    def __init__(
        self,
        name: str = 'RecoverySpin',
        angular_speed_rad_s: float = 0.4,
        duration_sec: float = 2.0,
    ) -> None:
        super().__init__(name=name)
        self.node: Node | None = None
        self._cmd_pub = None
        self._angular_speed = angular_speed_rad_s
        self._duration_sec = duration_sec
        self._start_time: Time | None = None
        self._spinning = False

        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key='needs_recovery', access=py_trees.common.Access.READ)
        self.blackboard.register_key(key='needs_recovery', access=py_trees.common.Access.WRITE)

    def setup(self, **kwargs: Any) -> None:
        self.node = kwargs['node']
        self._cmd_pub = self.node.create_publisher(Twist, '/cmd_vel', 10)

    def initialise(self) -> None:
        self._start_time = None
        self._spinning = False

    def _publish_stop(self) -> None:
        if self._cmd_pub is not None:
            self._cmd_pub.publish(Twist())

    def update(self) -> py_trees.common.Status:
        assert self.node is not None and self._cmd_pub is not None

        if not self.blackboard.needs_recovery:
            return py_trees.common.Status.FAILURE

        if self._start_time is None:
            self._start_time = self.node.get_clock().now()
            self._spinning = True
            self.node.get_logger().info(
                f'Starting recovery spin ({self._angular_speed:.2f} rad/s for '
                f'{self._duration_sec:.1f} s).'
            )

        elapsed = _elapsed_sec(self.node, self._start_time)
        if elapsed < self._duration_sec:
            twist = Twist()
            twist.angular.z = self._angular_speed
            self._cmd_pub.publish(twist)
            return py_trees.common.Status.RUNNING

        self._publish_stop()
        self._spinning = False
        self._start_time = None
        self.blackboard.needs_recovery = False
        self.node.get_logger().info('Recovery spin complete; robot stopped.')
        return py_trees.common.Status.SUCCESS

    def terminate(self, new_status: py_trees.common.Status) -> None:
        del new_status
        if self._spinning:
            self._publish_stop()
            self._spinning = False
        self._start_time = None


class MissionComplete(py_trees.behaviour.Behaviour):
    """Logs mission completion once exploration finishes (found=False)."""

    def __init__(self, name: str = 'MissionComplete') -> None:
        super().__init__(name=name)
        self.node: Node | None = None
        self._logged = False

        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(
            key='exploration_complete', access=py_trees.common.Access.READ
        )

    def setup(self, **kwargs: Any) -> None:
        self.node = kwargs['node']

    def update(self) -> py_trees.common.Status:
        if not self.blackboard.exploration_complete:
            self._logged = False
            return py_trees.common.Status.FAILURE

        if not self._logged and self.node is not None:
            self.node.get_logger().info('Mission complete: map exploration finished.')
            self._logged = True

        return py_trees.common.Status.SUCCESS


def create_mission_tree(
    service_timeout_sec: float = 5.0,
    nav_timeout_sec: float = 60.0,
    recovery_spin_speed: float = 0.4,
    recovery_spin_duration_sec: float = 2.0,
) -> py_trees.behaviour.Behaviour:
    """Construct the FetchBotMission behavior tree and initialize blackboard defaults."""
    init_client = py_trees.blackboard.Client(name='MissionInit')
    for key, value in (
        ('frontier_goal', None),
        ('exploration_complete', False),
        ('needs_recovery', False),
        ('target_detected', False),
        ('target_label', ''),
        ('target_pose', None),
        ('target_fetched', False),
    ):
        init_client.register_key(key=key, access=py_trees.common.Access.WRITE)
        setattr(init_client, key, value)

    approach_target = ApproachTargetBranch(
        name='ApproachTargetBranch',
        nav_timeout_sec=nav_timeout_sec,
    )
    explore_sequence = py_trees.composites.Sequence(
        name='ExploreFrontiers',
        memory=True,
        children=[
            RequestFrontier(
                name='RequestFrontier',
                service_timeout_sec=service_timeout_sec,
            ),
            NavigateToFrontier(
                name='NavigateToFrontier',
                nav_timeout_sec=nav_timeout_sec,
            ),
        ],
    )
    recovery_spin = RecoverySpin(
        name='RecoverySpin',
        angular_speed_rad_s=recovery_spin_speed,
        duration_sec=recovery_spin_duration_sec,
    )
    mission_complete = MissionComplete(name='MissionComplete')

    root = py_trees.composites.Selector(
        name='FetchBotMission',
        memory=False,
        children=[
            approach_target,
            explore_sequence,
            recovery_spin,
            mission_complete,
        ],
    )
    return root


class MissionBTNode(Node):
    """ROS 2 node hosting and ticking the py_trees_ros Behavior Tree at 2 Hz."""

    def __init__(self) -> None:
        super().__init__('mission_bt')

        self.declare_parameter('tick_rate_hz', 2.0)
        self.declare_parameter('service_timeout_sec', 5.0)
        self.declare_parameter('nav_timeout_sec', 60.0)
        self.declare_parameter('recovery_spin_speed', 0.4)
        self.declare_parameter('recovery_spin_duration_sec', 2.0)

        tick_rate_hz = max(0.1, float(self.get_parameter('tick_rate_hz').value))
        service_timeout_sec = float(self.get_parameter('service_timeout_sec').value)
        nav_timeout_sec = float(self.get_parameter('nav_timeout_sec').value)
        recovery_spin_speed = float(self.get_parameter('recovery_spin_speed').value)
        recovery_spin_duration_sec = float(
            self.get_parameter('recovery_spin_duration_sec').value
        )

        root = create_mission_tree(
            service_timeout_sec=service_timeout_sec,
            nav_timeout_sec=nav_timeout_sec,
            recovery_spin_speed=recovery_spin_speed,
            recovery_spin_duration_sec=recovery_spin_duration_sec,
        )
        self._tree = py_trees_ros.trees.BehaviourTree(
            root=root,
            unicode_tree_debug=False,
        )
        self._tree.setup(node=self)

        self._tick_timer = self.create_timer(1.0 / tick_rate_hz, self._on_tick)
        self.get_logger().info(f'MissionBTNode ready; ticking at {tick_rate_hz:.1f} Hz.')

    def _on_tick(self) -> None:
        try:
            self._tree.tick()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'Unhandled exception during BT tick: {exc}')

    def shutdown_tree(self) -> None:
        self._tick_timer.cancel()
        self._tree.shutdown()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = MissionBTNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown_tree()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
