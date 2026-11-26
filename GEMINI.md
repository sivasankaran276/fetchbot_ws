# Project: Autonomous Frontier Fetch-Bot (ROS 2 Humble)

## Workflow & Environment Rules
- Authoring OS: Windows 11 (Antigravity) | Target Runtime: Ubuntu 22.04 LTS + ROS 2 Humble Hawksbill
- Do NOT run `colcon`, `ros2`, or Linux shell commands on Windows.
- Enforce LF (`\n`) line endings on all files and `#!/usr/bin/env python3` on executable Python nodes.
- Keep core math (frontier detection/clustering) decoupled in pure-Python helper modules so we can run `pytest` on Windows before testing in Gazebo.

## Simulation & Contracts
- Sim: Gazebo Classic + TurtleBot3 Waffle Pi (`TURTLEBOT3_MODEL=waffle_pi`, `use_sim_time:=true`)
- TF tree: `map -> odom -> base_footprint -> base_link -> camera_rgb_optical_frame`
- Nav2 action: `/navigate_to_pose` (`nav2_msgs/action/NavigateToPose`)

## Packages under `src/`
1. `fetchbot_interfaces` (`ament_cmake`): `FrontierCluster.msg`, `TargetDetection.msg`, `GetNextFrontier.srv`
2. `fetchbot_core` (`ament_python`): `frontier_math.py` (pure NumPy), `frontier_detector.py`, `mission_bt.py` (Phase 1); `target_detector.py` (Phase 2)
3. `fetchbot_bringup` (`ament_python`): `launch/fetchbot_sim.launch.py`, `config/nav2_params.yaml`, `rviz/fetchbot.rviz`
