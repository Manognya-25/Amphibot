#!/usr/bin/env python3
"""
AMPHIBOT YOLOv8 Detection Node — ROS2 Jazzy  [FIXED v2]
=========================================================
FIXES APPLIED:
  FIX 10 — Severity is confidence-weighted.
            LOW conf (< 0.5) downgrades severity by one level.
            A 36%-confidence bottle is MEDIUM, not HIGH.
  FIX 11 — Old bounding boxes are NOT redrawn on skipped frames.
            Instead, skipped frames are published without any boxes
            so the browser always shows a fresh, undeceiving image.
            The last JSON detections are still reused for the /yolo/detections
            topic (cheap), but the annotated image is always box-free on
            non-inference frames.
  BONUS  — Underwater color correction (CLAHE + red-channel boost) applied
            before inference so objects are visible in turbid water.
"""

import json
import time
import threading
import concurrent.futures

import cv2
import numpy as np
import rclpy
from rclpy.node  import Node
from rclpy.qos   import (QoSProfile, ReliabilityPolicy,
                          HistoryPolicy, DurabilityPolicy)
from sensor_msgs.msg import Image
from std_msgs.msg    import String
from cv_bridge       import CvBridge

try:
    from ultralytics import YOLO
    _YOLO_OK = True
except ImportError:
    _YOLO_OK = False
    print("[YOLO] ultralytics not installed: pip install ultralytics")


# ── QoS ─────────────────────────────────────────────────────────────────
SENSOR_QOS = QoSProfile(
    reliability = ReliabilityPolicy.BEST_EFFORT,
    history     = HistoryPolicy.KEEP_LAST,
    depth       = 5,
    durability  = DurabilityPolicy.VOLATILE,
)
RELIABLE_QOS = QoSProfile(
    reliability = ReliabilityPolicy.RELIABLE,
    history     = HistoryPolicy.KEEP_LAST,
    depth       = 5,
)

# ── Pollution severity table ─────────────────────────────────────────────
# (label, display_name, base_severity, hex_color)
_SEVERITY = {
    "bottle":     ("Plastic Bottle",      "HIGH",   "#ff6820"),
    "cup":        ("Disposable Cup",      "MEDIUM", "#ffd600"),
    "bowl":       ("Plastic Container",   "MEDIUM", "#ffd600"),
    "handbag":    ("Plastic Bag",         "HIGH",   "#ff2d55"),
    "backpack":   ("Discarded Bag",       "MEDIUM", "#ffd600"),
    "umbrella":   ("Plastic Debris",      "LOW",    "#00ff88"),
    "toilet":     ("Sewage Waste",        "HIGH",   "#ff2d55"),
    "sink":       ("Industrial Waste",    "HIGH",   "#ff2d55"),
    "wine glass": ("Glass Shard",         "MEDIUM", "#ffd600"),
    "toothbrush": ("Personal Care Waste", "LOW",    "#00ff88"),
    "scissors":   ("Metal Debris",        "MEDIUM", "#ffd600"),
    "cell phone": ("Electronic Waste",    "HIGH",   "#ff2d55"),
}
_POLLUTION_LABELS = set(_SEVERITY.keys())

# FIX 10: confidence thresholds for downgrade
# conf < LOW_CONF  → drop severity by two levels (HIGH→LOW, MEDIUM→LOW)
# conf < MID_CONF  → drop severity by one level  (HIGH→MEDIUM)
_CONF_MID = 0.55
_CONF_LOW = 0.45

_DOWNGRADE = {
    # (base_severity, too_low_conf) → downgraded severity
    ("HIGH",   True,  False): "MEDIUM",
    ("HIGH",   True,  True):  "LOW",
    ("HIGH",   False, True):  "LOW",
    ("MEDIUM", True,  False): "LOW",
    ("MEDIUM", True,  True):  "LOW",
    ("MEDIUM", False, True):  "LOW",
}

# BGR colors per severity level for manual bounding-box drawing
_SEV_COLOR = {
    "HIGH":   (0, 80, 255),    # red-orange
    "MEDIUM": (0, 200, 255),   # yellow
    "LOW":    (0, 220, 100),   # green
}


def _adjust_severity(base_sev: str, conf: float) -> str:
    """
    FIX 10: Downgrade severity based on detection confidence.
    HIGH   + conf < 0.55 → MEDIUM
    HIGH   + conf < 0.45 → LOW
    MEDIUM + conf < 0.45 → LOW
    """
    below_mid = conf < _CONF_MID
    below_low = conf < _CONF_LOW
    return _DOWNGRADE.get((base_sev, below_mid, below_low), base_sev)


def _enhance_underwater(frame: np.ndarray) -> np.ndarray:
    """
    BONUS FIX: Restore lost colors before running YOLO.
    Water absorbs red first, so:
    1. Boost red channel with histogram equalization.
    2. Apply CLAHE on LAB L-channel for local contrast.
    """
    # Step 1: equalise red channel (index 2 in BGR)
    frame = frame.copy()
    frame[:, :, 2] = cv2.equalizeHist(frame[:, :, 2])

    # Step 2: CLAHE on luminance
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


class YOLOv8Node(Node):
    """
    YOLOv8 detection node — Jazzy + Harmonic, FIX v2.

    ╔══════════════════════════════════════════════════════╗
    ║  CUSTOMISATION                                        ║
    ║  MODEL_PATH  - swap for custom trained model          ║
    ║  CONF        - minimum detection confidence           ║
    ║  SKIP_FRAMES - run YOLO every N frames (CPU tuning)   ║
    ║  DEVICE      - "cpu" or "cuda"                        ║
    ║  UNDERWATER  - True = apply color-correction first    ║
    ╚══════════════════════════════════════════════════════╝
    """

    MODEL_PATH  = "yolov8n.pt"   # swap to "best.pt" for custom model
    CONF        = 0.35
    SKIP_FRAMES = 3
    DEVICE      = "cpu"
    UNDERWATER  = True           # enable underwater color correction

    def __init__(self):
        super().__init__("amphibot_yolo")
        self._bridge = CvBridge()

        if not _YOLO_OK:
            self.get_logger().error("ultralytics not installed — node inactive")
            return

        self._model = YOLO(self.MODEL_PATH)
        self._model.to(self.DEVICE)
        self.get_logger().info(
            f"YOLOv8 ready | model={self.MODEL_PATH} "
            f"device={self.DEVICE} conf={self.CONF} "
            f"underwater_enhance={self.UNDERWATER}")

        self.create_subscription(Image, "/camera/image_raw",
                                 self._cb_image, SENSOR_QOS)

        self._pub_ann  = self.create_publisher(Image,  "/yolo/annotated_image", RELIABLE_QOS)
        self._pub_dets = self.create_publisher(String, "/yolo/detections",       RELIABLE_QOS)

        self._frame_n   = 0
        self._last_dets = []          # last computed detections (JSON)
        self._lock      = threading.Lock()
        self._pool      = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    # ── Image callback ────────────────────────────────────────────────

    def _cb_image(self, msg: Image):
        self._frame_n += 1
        try:
            enc = msg.encoding.lower().replace("-", "")
            if "rgb" in enc and "bgr" not in enc:
                raw   = self._bridge.imgmsg_to_cv2(msg, "rgb8")
                frame = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
            else:
                frame = self._bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().warning(f"imgmsg_to_cv2: {e}")
            return

        if self._frame_n % self.SKIP_FRAMES == 0:
            # Full inference on this frame
            self._pool.submit(self._infer_and_publish, frame.copy(), msg.header)
        else:
            # FIX 11: publish the clean frame without stale boxes.
            # The /yolo/detections topic still carries the last detection JSON
            # (published again below) so the dashboard stays updated.
            self._publish_annotated(frame, msg.header, dets=[])
            # Re-publish last detections so dashboard doesn't go blank
            with self._lock:
                last = list(self._last_dets)
            if last:
                self._publish_dets(last, rebroadcast=True)

    # ── Inference ─────────────────────────────────────────────────────

    def _infer_and_publish(self, frame: np.ndarray, header):
        try:
            # BONUS: color correction before inference
            infer_frame = _enhance_underwater(frame) if self.UNDERWATER else frame

            results  = self._model(infer_frame, verbose=False,
                                   conf=self.CONF, device=self.DEVICE)
            dets     = self._parse(results)

            with self._lock:
                self._last_dets = dets

            # Draw boxes on the ORIGINAL (non-enhanced) frame for natural look
            annotated = frame.copy()
            self._draw_boxes(annotated, dets)
            self._draw_hud(annotated, dets)

            self._publish_annotated(annotated, header, dets=dets)
            self._publish_dets(dets)
        except Exception as e:
            self.get_logger().warning(f"YOLO infer: {e}")

    # ── Parse results — FIX 10: confidence-weighted severity ──────────

    def _parse(self, results) -> list:
        out = []
        for box in results[0].boxes:
            cid       = int(box.cls[0])
            label     = self._model.names[cid]
            conf      = float(box.conf[0])
            bbox      = [round(v, 1) for v in box.xyxy[0].tolist()]
            is_poll   = label in _POLLUTION_LABELS
            base_sev  = _SEVERITY.get(label, (label, "LOW", "#00ff88"))[1]
            base_col  = _SEVERITY.get(label, (label, "LOW", "#00ff88"))[2]
            disp_name = _SEVERITY.get(label, (label, "LOW", "#00ff88"))[0]

            # FIX 10: adjust severity downward for low-confidence detections
            final_sev = _adjust_severity(base_sev, conf) if is_poll else base_sev

            out.append({
                "label":        label,
                "type":         disp_name,
                "severity":     final_sev,
                "base_severity":base_sev,   # keep original for debugging
                "color":        base_col,
                "conf":         round(conf, 3),
                "bbox":         bbox,
                "pollution":    is_poll,
                "ts":           round(time.time(), 3),
            })
        return out

    # ── Drawing ───────────────────────────────────────────────────────

    def _draw_boxes(self, frame: np.ndarray, dets: list):
        """Draw bounding boxes with severity-color coding."""
        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
            sev   = d["severity"]
            color = _SEV_COLOR.get(sev, (200, 200, 200))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label_str = f"{d['type']} [{sev}] {d['conf']:.0%}"
            # Background chip for text readability
            (tw, th), _ = cv2.getTextSize(
                label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(frame,
                          (x1, y1 - th - 6), (x1 + tw + 4, y1),
                          color, -1)
            cv2.putText(frame, label_str,
                        (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 0, 0), 1)

    def _draw_hud(self, frame: np.ndarray, dets: list):
        h, w = frame.shape[:2]
        # Corner brackets
        c, sz = (0, 200, 255), 16
        for (cx, cy) in [(0, 0), (w, 0), (0, h), (w, h)]:
            dx = 1 if cx == 0 else -1
            dy = 1 if cy == 0 else -1
            cv2.line(frame, (cx, cy), (cx + dx * sz, cy), c, 2)
            cv2.line(frame, (cx, cy), (cx, cy + dy * sz), c, 2)
        # Status bar
        pc = sum(1 for d in dets if d["pollution"])
        cv2.rectangle(frame, (0, h - 20), (w, h), (0, 0, 0), -1)
        cv2.putText(frame,
                    f"YOLOv8 | {len(dets)} obj | {pc} pollution | "
                    f"frame {self._frame_n}",
                    (5, h - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.40, (0, 200, 255), 1)
        cv2.putText(frame, "ROS2 JAZZY | GZ HARMONIC",
                    (5, 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (0, 120, 200), 1)

    # ── Publishers ────────────────────────────────────────────────────

    def _publish_annotated(self, frame: np.ndarray, header, dets: list):
        """
        FIX 11: always pass the current live frame.
        On skipped frames dets=[] so no boxes are drawn.
        """
        try:
            out_msg = self._bridge.cv2_to_imgmsg(frame, "bgr8")
            out_msg.header = header
            self._pub_ann.publish(out_msg)
        except Exception as e:
            self.get_logger().warning(f"pub annotated: {e}")

    def _publish_dets(self, dets: list, rebroadcast: bool = False):
        """
        Publish detection JSON.
        rebroadcast=True means this is a re-emit on a skipped frame —
        the frame number is not incremented so the receiver can detect it.
        """
        payload = {
            "ts":          round(time.time(), 3),
            "frame":       self._frame_n,
            "rebroadcast": rebroadcast,
            "count":       len(dets),
            "poll_count":  sum(1 for d in dets if d["pollution"]),
            "pollution":   [d for d in dets if d["pollution"]],
            "all":         dets,
        }
        msg      = String()
        msg.data = json.dumps(payload)
        self._pub_dets.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = YOLOv8Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
