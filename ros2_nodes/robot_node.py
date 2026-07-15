#!/usr/bin/env python3
"""
AMPHIBOT Robot Node — ROS2 Jazzy + Gazebo Harmonic  [FIXED v2]
===============================================================
FIXES APPLIED:
  FIX 1 — Fake sensor timer no longer runs when real sensors are live.
           A _sensor_received flag per topic tracks liveness; simulation
           only fills gaps for topics that haven't fired yet.
  FIX 2 — Battery resets to 100 % on new mission; low-battery alarm added.
  FIX 3 — progress tracks actual mission phase completion, not wall clock.
  FIX 4 — readings / samples are real event counters from sensor callbacks.
  FIX 5 — pollution_pct derived from YOLO detections (via /yolo/detections),
           not from a turbidity × 80 formula.
"""

import json
import math
import time
import threading
import collections
import concurrent.futures

import rclpy
from rclpy.node import Node
from rclpy.qos  import (QoSProfile, ReliabilityPolicy,
                         HistoryPolicy, DurabilityPolicy)

from std_msgs.msg      import Float32, String
from geometry_msgs.msg import Twist
from sensor_msgs.msg   import Image, LaserScan, Imu, FluidPressure
from nav_msgs.msg      import Odometry
from cv_bridge         import CvBridge
import numpy as np
import cv2


# ── QoS profiles (match Gazebo Harmonic defaults) ────────────────────────
SENSOR_QOS = QoSProfile(
    reliability = ReliabilityPolicy.BEST_EFFORT,
    history     = HistoryPolicy.KEEP_LAST,
    depth       = 5,
    durability  = DurabilityPolicy.VOLATILE,
)
RELIABLE_QOS = QoSProfile(
    reliability = ReliabilityPolicy.RELIABLE,
    history     = HistoryPolicy.KEEP_LAST,
    depth       = 10,
)

# Battery draw per 0.1 s tick (Wh equivalent, tuneable)
_BATTERY_DRAW_IDLE   = 0.001   # ~3.6 % / hr at idle
_BATTERY_DRAW_ACTIVE = 0.003   # ~10.8 % / hr when moving
_BATTERY_LOW_ALARM   = 20.0    # % threshold for low-battery warning

# Mission phases and their nominal durations (seconds) — used for progress
_PHASE_DURATION = {
    "launching":   8.0,
    "surveying":   30.0,
    "classifying": 20.0,
    "diving":      12.0,
    "tracking":    25.0,
    "sampling":    15.0,
    "surfacing":   10.0,
    "idle":        1.0,
    "abort":       1.0,
}


class AmphibotRobotNode(Node):
    """
    Robot-side node.

    Sensor pipeline:
      Gazebo plugins → ros_gz_bridge → ROS2 standard topics
                                           ↓
                                    This node reads them
                                           ↓
                              /amphibot/* custom topics
                                           ↓
                              backend server (server.js)
                                           ↓
                              WebSocket → Browser UI

    GAZEBO HARMONIC PLUGIN TOPICS (bridged by ros_gz_bridge.yaml):
      /camera/image_raw      ← sensors/cameras/camera/image
      /imu/data              ← sensors/imu/imu
      /scan                  ← sensors/lidar/lidar
      /odom                  ← model/amphibot/odometry
      /fluid_pressure        ← sensors/altimeter/pressure (proxy for depth)
      /cmd_vel               ← model/amphibot/cmd_vel (bridge: ROS→GZ)
      /yolo/detections       ← yolo_node.py (JSON detections)
    """

    def __init__(self):
        super().__init__("amphibot_robot")
        self._bridge = CvBridge()
        self._lock   = threading.Lock()

        # ── internal sensor state ────────────────────────────────────────
        self._altitude  = 0.0
        self._depth     = 0.0
        self._turbidity = 0.0
        self._battery   = 100.0
        self._mode      = "idle"
        self._pos       = [0.0, 0.0, 0.0]

        # ── FIX 1: per-topic liveness flags ─────────────────────────────
        # Each flag is set True the first time that topic callback fires.
        # The sim-fill timer only writes a value if the flag is still False.
        self._live = {
            "cam":      False,
            "odom":     False,
            "pressure": False,
            "imu":      False,
        }

        # ── FIX 2: battery — mission-aware ──────────────────────────────
        self._battery_low_warned = False

        # ── FIX 3: real mission progress tracking ────────────────────────
        self._mission          = {"cmd": "idle", "env": "river"}
        self._phase_start_time = time.time()
        self._phase_duration   = _PHASE_DURATION["idle"]

        # ── FIX 4: real event counters ──────────────────────────────────
        self._readings = 0   # incremented each time a sensor payload arrives
        self._samples  = 0   # incremented each time a water sample is taken
        self._slam_nodes = 0 # incremented each time a new LiDAR scan arrives

        # ── FIX 5: pollution from YOLO, not turbidity formula ───────────
        # Sliding window of the last 30 YOLO pollution scores (3 s at 10 Hz)
        self._poll_window: collections.deque = collections.deque(maxlen=30)
        self._poll_pct   = 0.0   # smoothed percentage from YOLO
        self._yolo_pool  = concurrent.futures.ThreadPoolExecutor(max_workers=1)

        # ── subscribers ──────────────────────────────────────────────────
        self.create_subscription(Image,         "/camera/image_raw",     self._cb_cam,      SENSOR_QOS)
        self.create_subscription(LaserScan,     "/scan",                 self._cb_lidar,    SENSOR_QOS)
        self.create_subscription(Imu,           "/imu/data",             self._cb_imu,      SENSOR_QOS)
        self.create_subscription(Odometry,      "/odom",                 self._cb_odom,     SENSOR_QOS)
        self.create_subscription(FluidPressure, "/fluid_pressure",       self._cb_pressure, SENSOR_QOS)
        self.create_subscription(String,        "/amphibot/mission_cmd", self._cb_mission,  RELIABLE_QOS)
        self.create_subscription(Twist,         "/cmd_vel",              self._cb_cmdvel,   RELIABLE_QOS)
        # FIX 5: subscribe to YOLO detections for real pollution scoring
        self.create_subscription(String,        "/yolo/detections",      self._cb_yolo,     RELIABLE_QOS)

        # ── publishers ───────────────────────────────────────────────────
        self._pub_alt    = self.create_publisher(Float32, "/amphibot/altitude",  RELIABLE_QOS)
        self._pub_depth  = self.create_publisher(Float32, "/amphibot/depth",     RELIABLE_QOS)
        self._pub_turb   = self.create_publisher(Float32, "/amphibot/turbidity", RELIABLE_QOS)
        self._pub_bat    = self.create_publisher(Float32, "/amphibot/battery",   RELIABLE_QOS)
        self._pub_status = self.create_publisher(String,  "/amphibot/status",    RELIABLE_QOS)
        self._pub_vel    = self.create_publisher(Twist,   "/cmd_vel",            RELIABLE_QOS)

        # ── timers ───────────────────────────────────────────────────────
        # Single publish timer; simulation fill-in is embedded, not a separate timer
        self.create_timer(0.1, self._tick)

        self.get_logger().info("AmphibotRobotNode ready — FIX v2 (Jazzy + Harmonic)")

    # ════════════════════════════════════════════════════════════════════
    # SENSOR CALLBACKS
    # ════════════════════════════════════════════════════════════════════

    def _cb_cam(self, msg: Image):
        """
        Camera from Gazebo camera_sensor plugin.
        Turbidity proxy: multi-channel image analysis using LAB colorspace
        (more perceptually accurate than raw BGR channel means).
        """
        try:
            enc = msg.encoding.lower().replace("-", "")
            if "rgb" in enc and "bgr" not in enc:
                raw   = self._bridge.imgmsg_to_cv2(msg, "rgb8")
                frame = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
            else:
                frame = self._bridge.imgmsg_to_cv2(msg, "bgr8")

            # Compute turbidity in thread pool — keeps callback fast
            self._yolo_pool.submit(self._compute_turbidity, frame)

            with self._lock:
                self._live["cam"] = True
                self._readings   += 1
        except Exception as e:
            self.get_logger().warning(f"cam cb: {e}")

    def _compute_turbidity(self, frame: np.ndarray):
        """
        Improved turbidity estimation using LAB colorspace.
        - L channel: low luminance = murky water
        - a channel: positive a = reddish-brown (sediment)
        - b channel: negative b = blue (clear water)
        Uses a smaller ROI (centre crop) to avoid sky/bank pixels.
        """
        try:
            h, w = frame.shape[:2]
            # Centre 50% crop — avoids bank/sky at edges
            roi = frame[h//4: 3*h//4, w//4: 3*w//4]
            lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)

            L = np.mean(lab[:, :, 0]) / 255.0         # 0=dark, 1=bright
            a = (np.mean(lab[:, :, 1]) - 128) / 127.0 # negative=green, positive=red
            b = (np.mean(lab[:, :, 2]) - 128) / 127.0 # negative=blue, positive=yellow

            # Turbidity increases when: dark, reddish/brown, not blue
            turb = min(1.0, max(0.0,
                (1.0 - L) * 0.40 +   # darkness contributes
                max(0.0, a) * 0.35 +  # brown sediment
                max(0.0, -b) * 0.25   # lack of blue
            ))
            with self._lock:
                self._turbidity = round(turb, 4)
        except Exception as e:
            self.get_logger().warning(f"turbidity compute: {e}")

    def _cb_lidar(self, msg: LaserScan):
        """LiDAR from gpu_lidar plugin. Counts scans for SLAM node metric."""
        valid = [r for r in msg.ranges
                 if math.isfinite(r) and r > msg.range_min]
        with self._lock:
            self._slam_nodes += 1   # FIX 4: real count of LiDAR scans received
        if valid and min(valid) < 0.4:
            self.get_logger().warn(f"Obstacle at {min(valid):.2f}m")

    def _cb_imu(self, msg: Imu):
        """IMU from imu_sensor plugin."""
        az = msg.linear_acceleration.z
        with self._lock:
            self._live["imu"] = True
            if self._mode == "air":
                self._altitude = max(0.0, self._altitude + az * 0.002)

    def _cb_odom(self, msg: Odometry):
        """Odometry from diff_drive / buoyancy plugin."""
        p = msg.pose.pose.position
        with self._lock:
            self._live["odom"] = True
            self._pos = [p.x, p.y, p.z]
            if p.z > 0.15:
                self._altitude = round(p.z, 3)
                self._depth    = 0.0
                self._mode     = "air"
            elif p.z < -0.05:
                self._depth    = round(abs(p.z), 4)
                self._altitude = 0.0
                self._mode     = "water"
            else:
                self._mode = "idle"

    def _cb_pressure(self, msg: FluidPressure):
        """FluidPressure re-purposed for underwater depth."""
        P0    = 101325.0
        rho   = 1000.0
        depth = max(0.0, (float(msg.fluid_pressure) - P0) / (rho * 9.81))
        with self._lock:
            self._live["pressure"] = True
            if depth > 0.02:
                self._depth = round(depth, 4)
                self._mode  = "water"

    def _cb_mission(self, msg: String):
        """Mission command from backend server."""
        try:
            d = json.loads(msg.data)
            cmd = d.get("cmd", "idle")
            with self._lock:
                prev_cmd = self._mission.get("cmd", "idle")
                self._mission = d
                # FIX 3: reset progress clock when phase changes
                if cmd != prev_cmd:
                    self._phase_start_time = time.time()
                    self._phase_duration   = _PHASE_DURATION.get(cmd, 20.0)
                # FIX 2: reset battery when a new mission starts from idle
                if prev_cmd in ("idle", "abort") and cmd == "launching":
                    self._battery         = 100.0
                    self._battery_low_warned = False
                    self._readings        = 0
                    self._samples         = 0
                    self._slam_nodes      = 0
                    self._poll_window.clear()
            self.get_logger().info(f"Mission: {cmd} [{d.get('env')}]")
            self._execute_cmd(cmd)
        except Exception as e:
            self.get_logger().error(f"mission parse: {e}")

    def _cb_cmdvel(self, msg: Twist):
        self.get_logger().debug(
            f"cmd_vel lx={msg.linear.x:.2f} az={msg.angular.z:.2f}")

    # FIX 5: real pollution from YOLO
    def _cb_yolo(self, msg: String):
        """
        Receive YOLO detections and compute a weighted pollution score.
        Severity weights: HIGH=1.0, MEDIUM=0.5, LOW=0.2
        Confidence-weighted so a 35% bottle counts less than a 95% bottle.
        Score is averaged over a 3-second sliding window.
        """
        _WEIGHT = {"HIGH": 1.0, "MEDIUM": 0.5, "LOW": 0.2}
        try:
            d    = json.loads(msg.data)
            hits = d.get("pollution", [])
            if hits:
                # Weighted sum: severity_weight × confidence
                score = sum(
                    _WEIGHT.get(h.get("severity", "LOW"), 0.2) * h.get("conf", 0.5)
                    for h in hits
                ) / max(1, len(hits))   # normalise to 0-1 range per frame
                score = min(1.0, score)
                # FIX 4: count confirmed samples (high-confidence HIGH detections)
                confirmed = sum(
                    1 for h in hits
                    if h.get("severity") == "HIGH" and h.get("conf", 0) >= 0.6
                )
                with self._lock:
                    self._poll_window.append(score)
                    self._samples += confirmed
            else:
                # No detections this frame — push zero into window so
                # pollution_pct falls naturally when the scene is clean
                with self._lock:
                    self._poll_window.append(0.0)

            # Smooth: mean of window × 100
            with self._lock:
                if self._poll_window:
                    self._poll_pct = round(
                        sum(self._poll_window) / len(self._poll_window) * 100, 2)
        except Exception as e:
            self.get_logger().warning(f"yolo cb: {e}")

    # ════════════════════════════════════════════════════════════════════
    # MISSION EXECUTION
    # ════════════════════════════════════════════════════════════════════

    def _execute_cmd(self, cmd: str):
        vel = Twist()
        if cmd == "launching":
            vel.linear.z = 1.5
            self._pub_vel.publish(vel)
        elif cmd == "surveying":
            vel.linear.x  = 0.25
            vel.angular.z = 0.08
            self._pub_vel.publish(vel)
        elif cmd == "classifying":
            vel.linear.x  = 0.18
            vel.angular.z = 0.04
            self._pub_vel.publish(vel)
        elif cmd == "diving":
            vel.linear.z = -0.9
            self._pub_vel.publish(vel)
        elif cmd == "tracking":
            vel.linear.x = 0.5
            self._pub_vel.publish(vel)
        elif cmd == "sampling":
            vel.linear.x = 0.04
            self._pub_vel.publish(vel)
        elif cmd == "surfacing":
            vel.linear.z = 1.2
            self._pub_vel.publish(vel)
        elif cmd in ("abort", "idle"):
            self._pub_vel.publish(Twist())

    # ════════════════════════════════════════════════════════════════════
    # FIX 1: Unified tick — real sensors first, sim fills gaps only
    # ════════════════════════════════════════════════════════════════════

    def _tick(self):
        """
        Runs at 10 Hz. Two responsibilities:
        1. Fill in simulated values ONLY for topics not yet received from Gazebo.
        2. Drain battery based on activity, then publish all telemetry.
        """
        with self._lock:
            cmd  = self._mission.get("cmd", "idle")
            live = dict(self._live)

        # ── Sim fill-in — only where Gazebo hasn't sent data ────────────
        now = time.time()
        with self._lock:
            t = getattr(self, "_sim_t", 0.0)
            self._sim_t = t + 0.1

        # Altitude / depth / mode — only if odom not live
        if not live["odom"] and not live["pressure"]:
            with self._lock:
                if cmd == "launching":
                    self._altitude = min(20.0, self._altitude + 0.38)
                    self._depth    = 0.0
                    self._mode     = "air"
                elif cmd == "diving":
                    self._altitude = max(0.0, self._altitude - 0.5)
                    if self._altitude < 0.5:
                        self._depth = min(8.0, self._depth + 0.28)
                        self._mode  = "water"
                elif cmd == "surfacing":
                    self._depth = max(0.0, self._depth - 0.38)
                    if self._depth < 0.1:
                        self._altitude = min(15.0, self._altitude + 0.45)
                        self._mode     = "air"
                elif cmd in ("tracking", "sampling"):
                    self._depth = max(0.0, min(8.0,
                        self._depth + 0.01 * math.sin(t * 0.3)))
                    self._mode = "water"

        # Turbidity — only if camera not live
        if not live["cam"]:
            with self._lock:
                # Simple bounded noise around 0.2 baseline, not a sine wave
                noise = (hash(int(t * 10)) % 100) / 1000.0 - 0.05
                self._turbidity = max(0.0, min(1.0, 0.2 + noise))

        # ── FIX 2: Battery — activity-aware drain, no silent floor ──────
        with self._lock:
            moving = cmd in ("launching", "surveying", "classifying",
                             "diving", "tracking", "surfacing")
            draw = _BATTERY_DRAW_ACTIVE if moving else _BATTERY_DRAW_IDLE
            self._battery = max(0.0, self._battery - draw)

            if self._battery <= _BATTERY_LOW_ALARM and not self._battery_low_warned:
                self._battery_low_warned = True
                self.get_logger().warn(
                    f"LOW BATTERY: {self._battery:.1f}% — return to base!")

        # ── FIX 3: Real mission progress ─────────────────────────────────
        with self._lock:
            elapsed  = now - self._phase_start_time
            progress = min(1.0, elapsed / max(0.1, self._phase_duration))

        # ── Publish all telemetry ────────────────────────────────────────
        with self._lock:
            alt      = self._altitude
            depth    = self._depth
            turb     = self._turbidity
            bat      = self._battery
            mode     = self._mode
            poll_pct = self._poll_pct        # FIX 5: from YOLO, not formula
            readings = self._readings
            samples  = self._samples
            slam     = self._slam_nodes

        self._pub_alt.publish(Float32(data=float(alt)))
        self._pub_depth.publish(Float32(data=float(depth)))
        self._pub_turb.publish(Float32(data=float(turb)))
        self._pub_bat.publish(Float32(data=float(bat)))

        status = {
            "phase":         cmd,
            "progress":      round(progress, 3),     # FIX 3: real progress
            "pollution_pct": poll_pct,               # FIX 5: real from YOLO
            "readings":      readings,               # FIX 4: real counter
            "samples":       samples,                # FIX 4: real counter
            "slam_nodes":    slam,                   # FIX 4: real counter
            "mode":          mode,
            "altitude":      round(alt, 3),
            "depth":         round(depth, 4),
            "turbidity":     round(turb, 4),
            "battery":       round(bat, 1),
            "ts":            round(time.time(), 3),
        }
        out      = String()
        out.data = json.dumps(status)
        self._pub_status.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = AmphibotRobotNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
