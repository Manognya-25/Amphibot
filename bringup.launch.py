"""
AMPHIBOT bringup launch — ROS2 Jazzy + Gazebo Harmonic + Node.js
=================================================================
Replaces the Python FastAPI server with the Node.js backend.

Usage (single command starts everything):
  source /opt/ros/jazzy/setup.bash
  ros2 launch gazebo/bringup.launch.py

Or step by step:
  Terminal 1:  gz sim -v4 gazebo/amphibot_world.sdf
  Terminal 2:  ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:=$(pwd)/gazebo/ros_gz_bridge.yaml
  Terminal 3:  python3 ros2_nodes/robot_node.py
  Terminal 4:  python3 ros2_nodes/yolo_node.py
  Terminal 5:  npm start     (or: node backend/server.js)

  Browser:     http://localhost:8000

Prerequisites:
  sudo apt install ros-jazzy-ros-gz-sim ros-jazzy-ros-gz-bridge
  pip install ultralytics
  npm install   (in project root)
"""

import os
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, TimerAction)
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration

_HERE    = os.path.dirname(os.path.abspath(__file__))   # project root (where this file lives)
_GAZEBO  = os.path.join(_HERE, "gazebo")                # gazebo/ subdir
_ROS2    = os.path.join(_HERE, "ros2_nodes")            # ros2_nodes/ subdir


def generate_launch_description():

    # ── Args ─────────────────────────────────────────────────────────
    use_sim       = DeclareLaunchArgument("use_sim",       default_value="true")
    launch_yolo   = DeclareLaunchArgument("launch_yolo",   default_value="true")
    launch_server = DeclareLaunchArgument("launch_server", default_value="true")
    world_file    = DeclareLaunchArgument(
        "world",
        default_value=os.path.join(_GAZEBO, "amphibot_world.sdf"),
    )

    # ── 1. Gazebo Harmonic ────────────────────────────────────────────
    gz_sim = ExecuteProcess(
        cmd    = ["gz", "sim", "-v4", LaunchConfiguration("world")],
        output = "screen",
        condition = IfCondition(LaunchConfiguration("use_sim")),
    )

    # ── 2. ros_gz_bridge (3s delay — wait for Gazebo) ─────────────────
    bridge = TimerAction(
        period  = 3.0,
        actions = [
            ExecuteProcess(
                cmd    = [
                    "ros2", "run", "ros_gz_bridge", "parameter_bridge",
                    "--ros-args", "-p",
                    f"config_file:={os.path.join(_GAZEBO, 'ros_gz_bridge.yaml')}",
                ],
                output = "screen",
            )
        ],
    )

    # ── 3. robot_node.py (5s delay — wait for bridge) ─────────────────
    robot_node = TimerAction(
        period  = 5.0,
        actions = [
            ExecuteProcess(
                cmd    = ["python3",
                          os.path.join(_ROS2, "robot_node.py")],
                output = "screen",
            )
        ],
    )

    # ── 4. yolo_node.py (5s delay) ────────────────────────────────────
    yolo_node = TimerAction(
        period  = 5.0,
        actions = [
            ExecuteProcess(
                cmd    = ["python3",
                          os.path.join(_ROS2, "yolo_node.py")],
                output = "screen",
                condition = IfCondition(LaunchConfiguration("launch_yolo")),
            )
        ],
    )

    # ── 5. Node.js server (6s delay — wait for ROS2 topics) ───────────
    # Uses `npm start` which runs `node backend/server.js`
    node_server = TimerAction(
        period  = 6.0,
        actions = [
            ExecuteProcess(
                cmd    = ["npm", "start", "--prefix", _HERE],
                output = "screen",
                condition = IfCondition(LaunchConfiguration("launch_server")),
            )
        ],
    )

    return LaunchDescription([
        use_sim, launch_yolo, launch_server, world_file,
        gz_sim, bridge, robot_node, yolo_node, node_server,
    ])
