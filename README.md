# Autonomous Frontier Fetch-Bot (ROS 2 Humble)

Autonomous frontier-based exploration and target-fetching stack for a TurtleBot3 Waffle Pi in Gazebo Classic using ROS 2 Humble, SLAM Toolbox, Nav2, and `py_trees_ros`.

## Workspace Layout

- `src/fetchbot_interfaces` (`ament_cmake`): Custom messages and services (`FrontierCluster.msg`, `TargetDetection.msg`, `GetNextFrontier.srv`).
- `src/fetchbot_core` (`ament_python`): Pure-NumPy frontier detection/clustering (`frontier_math.py`), ROS 2 frontier detector node (`frontier_detector.py`), and `py_trees_ros` mission executive (`mission_bt.py`).
- `src/fetchbot_bringup` (`ament_python`): Gazebo + SLAM Toolbox + Nav2 + RViz2 + Fetch-Bot launch (`fetchbot_sim.launch.py`) and RViz2 preset (`fetchbot.rviz`).

## Ubuntu 22.04 + ROS 2 Humble Setup

1. Install ROS 2 Humble dependencies:

```bash
sudo apt update
sudo apt install -y \
  ros-humble-turtlebot3-gazebo \
  ros-humble-turtlebot3-description \
  ros-humble-slam-toolbox \
  ros-humble-navigation2 \
  ros-humble-nav2-bringup \
  ros-humble-py-trees \
  ros-humble-py-trees-ros \
  ros-humble-py-trees-ros-interfaces \
  ros-humble-rviz2 \
  python3-numpy \
  python3-pytest
```

2. Build the workspace:

```bash
source /opt/ros/humble/setup.bash
cd ~/fetchbot_ws
colcon build --symlink-install
source install/setup.bash
```

3. Run pure-Python frontier math unit tests (works on both Windows and Ubuntu):

```bash
PYTHONPATH=src/fetchbot_core python3 -m unittest discover -s src/fetchbot_core/test -v
```

## Running the Simulation

Launch Gazebo Classic (TurtleBot3 Waffle Pi), SLAM Toolbox (`online_async`), Nav2, RViz2, and (after a 10 s boot delay) `frontier_detector` + `mission_bt`:

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
export TURTLEBOT3_MODEL=waffle_pi
ros2 launch fetchbot_bringup fetchbot_sim.launch.py
```

## Key Interfaces

| Interface | Type | Description |
| --- | --- | --- |
| `/map` | `nav_msgs/msg/OccupancyGrid` | Latched SLAM Toolbox occupancy grid (`RELIABLE` + `TRANSIENT_LOCAL`) |
| `/fetchbot/frontiers` | `visualization_msgs/msg/MarkerArray` | Detected frontier cluster markers for RViz2 |
| `/fetchbot/get_next_frontier` | `fetchbot_interfaces/srv/GetNextFrontier` | Returns the next prioritized frontier goal in `map` frame |
| `/navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | Nav2 navigation action used by `mission_bt` |
| `/fetchbot/target_detection` | `fetchbot_interfaces/msg/TargetDetection` | Phase 2 target detection hook monitored by `ApproachTargetBranch` |
