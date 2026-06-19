# -*- coding: utf-8 -*-
"""
autonomous_mission_v2.py  —  Scout Mini Agile edition  (voice-command build)
============================================================================
Physical bounds (base only):  612 mm (L) x 580 mm (W) x 245 mm (H)
LiDAR is mounted higher — keep clearance above 245 mm in mind.
Camera: Intel RealSense (colour + depth)

VOICE-COMMAND CHANGE
────────────────────
Instead of picking a waypoint from the keyboard at start-up, Scout now
connects to the STT server over a direct TCP socket (same 16-byte-header
framing Pepper uses) and waits in IDLE for JSON commands:

    {"cmd": "goto", "label": "36"}    -> drive to the matching waypoint
    {"cmd": "stop"}                   -> voice E-stop
    {"cmd": "resume"}                 -> clear voice E-stop
    {"cmd": "home"}                   -> return to start
    {"cmd": "cancel"}                 -> abort, return to IDLE

After completing a goal Scout now ALWAYS returns home automatically, then
returns to IDLE and waits for the next command. The keyboard ENTER E-stop
still works.

Label matching is tolerant: the server strips leading zeros ("036" -> "36"),
and resolve_waypoint() matches "36" back to the "036" key in waypoints.json.

Key behaviour changes vs v1 (all preserved)
────────────────────────────────────────────
1. PATH-WAIT logic, 2. Scout footprint flooring, 3. Person stop offset,
4. Glass scan-in-place, 5. Soft speed ramp-up, 6. Reactive obstacle steering.

CHANGE in this build
────────────────────
After reaching a waypoint Scout ALWAYS returns home automatically. The old
~return_after_goal switch no longer gates this — auto-return is unconditional.
"""

import rospy
import json
import math
import time
import threading
import socket
import re
import sys
import os

import numpy as np
import cv2

from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from std_msgs.msg import String
from sensor_msgs.msg import Image

import tf.transformations as tft

# ═══════════════════════════════════════════════════════════
# SCOUT MINI PHYSICAL CONSTANTS
# ═══════════════════════════════════════════════════════════
SCOUT_LENGTH_M  = 0.612   # metres
SCOUT_WIDTH_M   = 0.580
SCOUT_BASE_H_M  = 0.245   # base height — LiDAR is higher
SCOUT_HALF_DIAG = math.sqrt((SCOUT_LENGTH_M/2)**2 + (SCOUT_WIDTH_M/2)**2)
SCOUT_SAFE_DIST_DEFAULT = round(SCOUT_HALF_DIAG + 0.25, 2)   # ≈ 0.67 m

PERSON_STOP_OFFSET_M = 0.50
RAMP_DURATION_S = 1.5

REACT_SLOW_DIST  = 1.20   # m: start slowing when centre this close
REACT_STOP_DIST  = 0.75   # m: full stop if centre closer than this (true wall)
REACT_STEER_GAIN = 1.8    # how hard to steer away from blocked side
AVOID_COOLDOWN_S = 2.0    # kept for legacy compat

# ═══════════════════════════════════════════════════════════
# TERMINAL COLOURS
# ═══════════════════════════════════════════════════════════
R   = "\033[1;31m"
G   = "\033[1;32m"
Y   = "\033[1;33m"
B   = "\033[1;34m"
C   = "\033[1;36m"
W   = "\033[1;37m"
DIM = "\033[2m"
RS  = "\033[0m"

def clr(colour, text):
    return "{}{}{}".format(colour, text, RS)

def banner():
    os.system("clear")
    print(clr(C, "╔══════════════════════════════════════════════════╗"))
    print(clr(C, "║") + clr(W, "    AUTONOMOUS MISSION — SCOUT MINI AGILE         ") + clr(C, "║"))
    print(clr(C, "║") + clr(DIM, "    base 612×580×245 mm  │  safety ≥{:.2f} m         ".format(SCOUT_SAFE_DIST_DEFAULT)) + clr(C, "║"))
    print(clr(C, "╚══════════════════════════════════════════════════╝"))
    print("")

# ═══════════════════════════════════════════════════════════
# STATE MACHINE STATES
# ═══════════════════════════════════════════════════════════
S_IDLE      = "IDLE"
S_GO        = "GO_WAYPOINT"
S_AT        = "AT_WAYPOINT"
S_RETURN    = "RETURN_HOME"
S_DONE      = "DONE"
S_ESTOP     = "ESTOP"
S_WAIT_PATH = "WAIT_PATH"
S_SCAN      = "GLASS_SCAN"
S_AVOID     = "AVOID_OBS"

# ═══════════════════════════════════════════════════════════
# SHARED STATE
# ═══════════════════════════════════════════════════════════
lock            = threading.Lock()

current_pose    = None
home_pose       = None
goal_pose       = None
effective_goal  = None
goal_label      = ""
waypoints       = {}

mission_state   = S_IDLE
prev_mission_state = S_IDLE
estop_reason    = ""

flag_manual     = False
flag_depth      = False
flag_person     = False
flag_glass      = False

obstacle_side        = None
depth_confirm_ctr    = 0
depth_clear_ctr      = 0

rgb_frame       = None
depth_frame     = None
prev_gray       = None
glass_clear_ts  = 0.0

path_clear_since = 0.0
ramp_start_ts    = 0.0
avoid_last_ts    = 0.0

# ── Voice-command link (commands from the STT server over a direct socket) ──
pending_cmd      = None      # latest command dict from server; applied in main loop
flag_voice_stop  = False     # voice-issued stop (treated like a manual E-stop)
_cmd_sock        = None
_cmd_sock_lock   = threading.Lock()

# ═══════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════
def yaw_from_quat(q):
    _, _, yaw = tft.euler_from_quaternion([q.x, q.y, q.z, q.w])
    return yaw

def angle_diff(a, b):
    d = a - b
    while d >  math.pi: d -= 2.0 * math.pi
    while d < -math.pi: d += 2.0 * math.pi
    return d

def dist2d(p1, p2):
    return math.sqrt((p1["x"] - p2["x"])**2 + (p1["y"] - p2["y"])**2)

def bearing_to(src, tgt):
    return math.atan2(tgt["y"] - src["y"], tgt["x"] - src["x"])

def zero_twist():
    t = Twist()
    t.linear.x = t.angular.z = 0.0
    return t

def point_offset_toward(src, tgt, offset_m):
    """Return a point that is `offset_m` metres before tgt along src→tgt."""
    d = dist2d(src, tgt)
    if d < 1e-3:
        return dict(tgt)
    ratio = max(0.0, (d - offset_m) / d)
    return {
        "x": src["x"] + (tgt["x"] - src["x"]) * ratio,
        "y": src["y"] + (tgt["y"] - src["y"]) * ratio,
    }

def ramp_factor():
    """Returns a 0→1 multiplier for the post-stop speed ramp."""
    global ramp_start_ts
    if ramp_start_ts <= 0.0:
        return 1.0
    elapsed = time.time() - ramp_start_ts
    if elapsed >= RAMP_DURATION_S:
        ramp_start_ts = 0.0
        return 1.0
    return elapsed / RAMP_DURATION_S

# ═══════════════════════════════════════════════════════════
# CALLBACKS
# ═══════════════════════════════════════════════════════════
def pose_cb(msg):
    global current_pose, home_pose
    p = msg.pose.pose
    with lock:
        current_pose = {
            "x":   p.position.x,
            "y":   p.position.y,
            "yaw": yaw_from_quat(p.orientation),
        }
        if home_pose is None:
            home_pose = {"x": current_pose["x"], "y": current_pose["y"]}

def depth_cb(msg):
    global depth_frame, flag_depth, estop_reason, obstacle_side
    global depth_confirm_ctr, depth_clear_ctr

    min_valid_mm = int(rospy.get_param("~min_valid_dist", 0.25) * 1000)
    safety_mm    = int(rospy.get_param("~safety_dist",    1.00) * 1000)

    CONFIRM_FRAMES = 4
    CLEAR_FRAMES   = 8

    try:
        arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(
            (msg.height, msg.width)).copy()
        with lock:
            depth_frame = arr

        H, W = arr.shape

        row_top = int(H * 0.20)
        row_bot = int(H * 0.55)
        thirds  = W // 4

        cols = {
            "left":   arr[row_top:row_bot,  0       : thirds   ],
            "centre": arr[row_top:row_bot,  thirds  : W-thirds ],
            "right":  arr[row_top:row_bot,  W-thirds: W        ],
        }

        col_min = {}
        for name, roi in cols.items():
            valid = roi[(roi > min_valid_mm) & (roi < 8000)]
            col_min[name] = int(valid.min()) if valid.size > 0 else 65535

        centre_blocked = col_min["centre"] < safety_mm
        left_tight     = col_min["left"]   < int(safety_mm * 0.75)
        right_tight    = col_min["right"]  < int(safety_mm * 0.75)

        if centre_blocked:
            depth_confirm_ctr += 1
            depth_clear_ctr    = 0
        else:
            depth_clear_ctr   += 1
            depth_confirm_ctr  = 0

        if centre_blocked:
            side = "left" if col_min["left"] >= col_min["right"] else "right"
        elif left_tight and not right_tight:
            side = "right"
        elif right_tight and not left_tight:
            side = "left"
        else:
            side = None

        with lock:
            if not flag_depth and depth_confirm_ctr >= CONFIRM_FRAMES:
                flag_depth    = True
                estop_reason  = "Obstacle C:{:.2f}m L:{:.2f}m R:{:.2f}m".format(
                    col_min["centre"]/1000.0,
                    col_min["left"]  /1000.0,
                    col_min["right"] /1000.0)
                obstacle_side = side
            elif flag_depth and depth_clear_ctr >= CLEAR_FRAMES:
                flag_depth    = False
                obstacle_side = side
            elif not flag_depth:
                obstacle_side = side

    except Exception as e:
        rospy.logwarn_throttle(5, "[SAFETY] depth_cb: {}".format(e))

def rgb_cb(msg):
    global rgb_frame
    try:
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(
            (msg.height, msg.width, -1)).copy()
        if msg.encoding == "rgb8":
            arr = arr[:, :, ::-1]
        with lock:
            rgb_frame = arr
    except Exception as e:
        rospy.logwarn_throttle(5, "[SAFETY] rgb_cb: {}".format(e))

# ═══════════════════════════════════════════════════════════
# PERSON DETECTION
# ═══════════════════════════════════════════════════════════
def detect_person(gray_small, thresh):
    global prev_gray
    if prev_gray is None or prev_gray.shape != gray_small.shape:
        prev_gray = gray_small.copy()
        return False, 0.0

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, gray_small, None,
        0.5, 3, 15, 3, 5, 1.2, 0)
    prev_gray = gray_small.copy()

    med_x = float(np.median(flow[..., 0]))
    med_y = float(np.median(flow[..., 1]))
    flow[..., 0] -= med_x
    flow[..., 1] -= med_y

    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])

    H, W = mag.shape
    band = mag[H // 4: 3 * H // 4, W // 6: 5 * W // 6]

    _, hot = cv2.threshold(band, thresh * 0.6, 1.0, cv2.THRESH_BINARY)
    hot_u8 = (hot * 255).astype(np.uint8)
    blob_frac = float(np.count_nonzero(hot_u8)) / max(1, hot_u8.size)

    peak = float(np.percentile(band, 95))
    fired = (peak > thresh) and (blob_frac > 0.02)
    return fired, peak

# ═══════════════════════════════════════════════════════════
# GLASS DETECTION  — 4-cue system tuned for glass doors/walls
# ═══════════════════════════════════════════════════════════
def detect_glass(rgb, depth, params):
    H, W = rgb.shape[:2]

    mid_depth = depth[int(H*0.25):int(H*0.65), int(W*0.15):int(W*0.85)]
    valid_all  = mid_depth[(mid_depth > 100) & (mid_depth < 8000)]
    nearest_m  = float(valid_all.min()) / 1000.0 if valid_all.size > 0 else 99.0
    det = {"nearest_m": round(nearest_m, 2)}

    glass_max_dist = params.get("glass_max_dist_m", 2.5)
    if valid_all.size > 0 and nearest_m > glass_max_dist:
        return 0, det

    if nearest_m < 1.5:
        r_top, r_bot = int(H * 0.25), int(H * 0.70)
        r_left, r_right = int(W * 0.20), int(W * 0.80)
    else:
        r_top, r_bot = int(H * params["roi_top_frac"]), int(H * params["roi_bot_frac"])
        r_left, r_right = int(W * 0.08), int(W * 0.92)

    roi_rgb   = rgb  [r_top:r_bot, r_left:r_right]
    roi_depth = depth[r_top:r_bot, r_left:r_right]
    kernel5   = np.ones((5, 5), np.uint8)
    kernel3   = np.ones((3, 3), np.uint8)
    score     = 0

    gray = cv2.cvtColor(roi_rgb, cv2.COLOR_BGR2GRAY)
    rH, rW = gray.shape

    _, spec = cv2.threshold(gray, params["specular_thresh"], 255, cv2.THRESH_BINARY)
    spec    = cv2.morphologyEx(spec, cv2.MORPH_OPEN, kernel5)
    spec_r  = np.count_nonzero(spec) / float(spec.size)
    det["spec"] = round(spec_r, 4)
    if spec_r > 0.05:
        score += 1

    edges   = cv2.Canny(gray, 50, 140)
    d_zero  = (roi_depth < 100).astype(np.uint8) * 255
    d_miss  = cv2.morphologyEx(d_zero, cv2.MORPH_DILATE, kernel5)
    overlap = cv2.bitwise_and(edges, d_miss)
    edge_px = max(1, np.count_nonzero(edges))
    hole_r  = np.count_nonzero(overlap) / float(edge_px)
    edge_r  = np.count_nonzero(edges)   / float(edges.size)
    det["hole"] = round(hole_r, 3)
    det["edge"] = round(edge_r, 4)
    if hole_r > params["depth_hole_ratio"]:
        score += 1

    zero_mask = (roi_depth < 100).astype(np.uint8)
    zero_frac = float(np.count_nonzero(zero_mask)) / max(1, zero_mask.size)
    if zero_frac > 0.08:
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            zero_mask * 255, connectivity=8)
        if num_labels > 1:
            largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if num_labels > 1 else 0
            blob_frac = largest / float(zero_mask.size)
            det["zero_blob"] = round(blob_frac, 3)
            if blob_frac > 0.06:
                score += 1
        det["zero_frac"] = round(zero_frac, 3)

    sobelx  = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely  = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    abs_x   = np.abs(sobelx)
    abs_y   = np.abs(sobely)
    with np.errstate(divide='ignore', invalid='ignore'):
        vert_ratio = np.where((abs_x + abs_y) > 10,
                              abs_x / (abs_x + abs_y + 1e-6), 0.0)
    vert_dom = float(np.mean(vert_ratio[vert_ratio > 0.0])) if np.any(vert_ratio > 0) else 0.0
    det["vert"] = round(vert_dom, 3)
    if vert_dom > 0.58 and edge_r > 0.06:
        score += 1

    return score, det

# ═══════════════════════════════════════════════════════════
# SAFETY THREAD  (15 Hz)
# ═══════════════════════════════════════════════════════════
def safety_thread(params, alert_pub):
    global flag_person, flag_glass, flag_depth, estop_reason
    global glass_clear_ts, effective_goal
    rate              = rospy.Rate(15)
    glass_active      = False
    glass_confirm_ctr = 0
    glass_clear_ctr   = 0
    person_confirm_ctr = 0
    person_clear_ctr   = 0

    GLASS_CONFIRM_FRAMES  = params.get("glass_confirm_frames", 6)
    GLASS_CLEAR_FRAMES    = params.get("glass_clear_frames",  20)
    PERSON_CONFIRM_FRAMES = params.get("person_confirm_frames", 8)
    PERSON_CLEAR_FRAMES   = params.get("person_clear_frames",  20)

    while not rospy.is_shutdown():
        with lock:
            rgb   = rgb_frame.copy()   if rgb_frame   is not None else None
            depth = depth_frame.copy() if depth_frame is not None else None
            pose  = dict(current_pose) if current_pose is not None else None
            gp    = dict(goal_pose)    if goal_pose    is not None else None

        if rgb is None or depth is None:
            rate.sleep()
            continue

        if depth.shape[:2] != rgb.shape[:2]:
            depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]),
                               interpolation=cv2.INTER_NEAREST)

        H, W = rgb.shape[:2]

        small   = cv2.resize(rgb, (int(W * 0.25), int(H * 0.25)))
        g_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        p_fired, flow_val = detect_person(g_small, params["person_flow_thresh"])

        g_score, g_det = detect_glass(rgb, depth, params)
        gl_fired = g_score >= params["glass_score_thresh"]

        if p_fired:
            person_confirm_ctr += 1
            person_clear_ctr    = 0
        else:
            person_clear_ctr   += 1
            person_confirm_ctr  = 0

        if gl_fired:
            glass_confirm_ctr += 1
            glass_clear_ctr    = 0
        else:
            glass_clear_ctr   += 1
            glass_confirm_ctr  = 0

        now = time.time()
        with lock:
            if not flag_person and person_confirm_ctr >= PERSON_CONFIRM_FRAMES:
                flag_person  = True
                estop_reason = "Moving person (flow={:.1f})".format(flow_val)
                if pose and gp:
                    effective_goal = point_offset_toward(pose, gp, PERSON_STOP_OFFSET_M)
                rospy.logwarn("[PERSON] Activated after {} frames".format(PERSON_CONFIRM_FRAMES))
            elif flag_person and person_clear_ctr >= PERSON_CLEAR_FRAMES:
                flag_person = False
                if effective_goal and gp and effective_goal != gp:
                    effective_goal = gp
                rospy.loginfo("[PERSON] Cleared after {} frames".format(PERSON_CLEAR_FRAMES))

            if not glass_active and glass_confirm_ctr >= GLASS_CONFIRM_FRAMES:
                glass_active      = True
                glass_clear_ctr   = 0
                flag_glass        = True
                estop_reason      = "Glass confirmed score={}/3 dist={:.1f}m".format(
                    g_score, g_det.get("nearest_m", 0))
                rospy.logwarn("[GLASS] Activated after {} frames".format(GLASS_CONFIRM_FRAMES))

            elif glass_active and glass_clear_ctr >= GLASS_CLEAR_FRAMES:
                glass_active      = False
                glass_confirm_ctr = 0
                flag_glass        = False
                rospy.loginfo("[GLASS] Cleared after {} frames".format(GLASS_CLEAR_FRAMES))

        alert_pub.publish(String(data=json.dumps({
            "person":        p_fired,
            "person_active": flag_person,
            "person_ctr":    person_confirm_ctr,
            "glass":         gl_fired,
            "glass_active":  glass_active,
            "flow":          round(flow_val, 2),
            "glass_score":   g_score,
            "spec_ratio":    round(g_det.get("spec", 0), 3),
            "hole_ratio":    round(g_det.get("hole", 0), 3),
            "nearest_m":     g_det.get("nearest_m", -1),
            "glass_ctr":     glass_confirm_ctr,
        })))
        rate.sleep()

# ── bearing history for smoothing (module-level) ──────────
_bearing_history = []
_last_ang_cmd    = 0.0

# ═══════════════════════════════════════════════════════════
# NAVIGATION  — smooth fluid driving
# ═══════════════════════════════════════════════════════════
def navigate_to(target, cmd_pub, max_lin, max_ang, tol):
    global _bearing_history, _last_ang_cmd

    with lock:
        pose = dict(current_pose) if current_pose else None
        side = obstacle_side
    if pose is None:
        return False

    d = dist2d(pose, target)
    if d < tol:
        _bearing_history[:] = []
        return True

    raw_bearing = bearing_to(pose, target)

    _bearing_history.append(raw_bearing)
    if len(_bearing_history) > 5:
        _bearing_history.pop(0)
    sin_sum = sum(math.sin(b) for b in _bearing_history)
    cos_sum = sum(math.cos(b) for b in _bearing_history)
    smooth_bearing = math.atan2(sin_sum, cos_sum)

    heading_err = angle_diff(smooth_bearing, pose["yaw"])

    raw_ang = max_ang * max(-1.0, min(1.0, heading_err / (math.pi / 5)))
    if side == "right":
        raw_ang = max(-max_ang, min(max_ang, raw_ang + 0.15))
    elif side == "left":
        raw_ang = max(-max_ang, min(max_ang, raw_ang - 0.15))
    alpha   = 0.35
    ang_cmd = alpha * raw_ang + (1.0 - alpha) * _last_ang_cmd
    _last_ang_cmd = ang_cmd

    heading_factor = max(0.0, math.cos(heading_err))

    approach_dist  = 2.5
    if d >= approach_dist:
        dist_factor = 1.0
    else:
        t_norm      = max(0.0, (d - tol) / (approach_dist - tol))
        dist_factor = 0.25 + 0.75 * (3 * t_norm**2 - 2 * t_norm**3)

    rf = ramp_factor()

    lin_cmd = max_lin * heading_factor * dist_factor * rf
    if d > tol * 2 and abs(heading_err) < math.pi / 2:
        lin_cmd = max(lin_cmd, 0.06)

    t = Twist()
    t.linear.x  = lin_cmd
    t.angular.z = ang_cmd
    cmd_pub.publish(t)
    return False

# ═══════════════════════════════════════════════════════════
# GLASS SCAN  — rotate slowly ± scan_angle, gather score
# ═══════════════════════════════════════════════════════════
def do_glass_scan(cmd_pub, scan_angle_deg=15, scan_speed=0.15):
    st = do_glass_scan._state
    now = time.time()

    scan_angle_rad = math.radians(scan_angle_deg)

    if st["phase"] == "start":
        with lock:
            p = dict(current_pose) if current_pose else None
        if p is None:
            return False
        st["base_yaw"] = p["yaw"]
        st["phase"]    = "left"
        st["started"]  = now

    with lock:
        p = dict(current_pose) if current_pose else None
    if p is None:
        return False

    yaw  = p["yaw"]
    base = st["base_yaw"]
    t    = Twist()

    if st["phase"] == "left":
        err = angle_diff(base + scan_angle_rad, yaw)
        if abs(err) < 0.03:
            st["phase"] = "right"
        else:
            t.angular.z = scan_speed if err > 0 else -scan_speed

    elif st["phase"] == "right":
        err = angle_diff(base - scan_angle_rad, yaw)
        if abs(err) < 0.03:
            st["phase"] = "centre"
        else:
            t.angular.z = scan_speed if err > 0 else -scan_speed

    elif st["phase"] == "centre":
        err = angle_diff(base, yaw)
        if abs(err) < 0.03:
            st["phase"] = "done"
        else:
            t.angular.z = scan_speed if err > 0 else -scan_speed

    elif st["phase"] == "done":
        do_glass_scan._state = {"phase": "start"}
        cmd_pub.publish(zero_twist())
        return True

    cmd_pub.publish(t)
    return False

do_glass_scan._state = {"phase": "start"}

# ═══════════════════════════════════════════════════════════
# REACTIVE OBSTACLE STEERING
# ═══════════════════════════════════════════════════════════
def reactive_steer(target, cmd_pub, max_lin, max_ang, tol):
    global _last_ang_cmd, _bearing_history

    with lock:
        pose  = dict(current_pose) if current_pose else None
        side  = obstacle_side
        fd    = flag_depth
        df    = depth_frame.copy() if depth_frame is not None else None

    if pose is None:
        return False

    d = dist2d(pose, target)
    if d < tol:
        return True

    centre_dist_m = REACT_SLOW_DIST
    if df is not None:
        H, W    = df.shape
        row_top = int(H * 0.20)
        row_bot = int(H * 0.55)
        thirds  = W // 4
        centre_roi = df[row_top:row_bot, thirds:W-thirds]
        min_valid  = int(rospy.get_param("~min_valid_dist", 0.25) * 1000)
        valid      = centre_roi[(centre_roi > min_valid) & (centre_roi < 8000)]
        if valid.size > 0:
            centre_dist_m = float(valid.min()) / 1000.0

    raw_bearing = bearing_to(pose, target)
    _bearing_history.append(raw_bearing)
    if len(_bearing_history) > 5:
        _bearing_history.pop(0)
    sin_sum = sum(math.sin(b) for b in _bearing_history)
    cos_sum = sum(math.cos(b) for b in _bearing_history)
    goal_bearing = math.atan2(sin_sum, cos_sum)
    heading_err  = angle_diff(goal_bearing, pose["yaw"])

    if centre_dist_m >= REACT_SLOW_DIST:
        obs_factor = 0.0
    elif centre_dist_m <= REACT_STOP_DIST:
        obs_factor = 1.0
    else:
        obs_factor = 1.0 - (centre_dist_m - REACT_STOP_DIST) / (REACT_SLOW_DIST - REACT_STOP_DIST)

    if side == "left":
        steer_bias = -REACT_STEER_GAIN * obs_factor * max_ang
    elif side == "right":
        steer_bias =  REACT_STEER_GAIN * obs_factor * max_ang
    else:
        steer_bias = 0.0

    goal_ang = max_ang * max(-1.0, min(1.0, heading_err / (math.pi / 4)))
    raw_ang  = max(-max_ang, min(max_ang, goal_ang + steer_bias))
    alpha    = 0.35
    ang_cmd  = alpha * raw_ang + (1.0 - alpha) * _last_ang_cmd
    _last_ang_cmd = ang_cmd

    speed_scale  = 1.0 - obs_factor * 0.70
    heading_fac  = max(0.0, math.cos(heading_err))

    approach_dist = 2.5
    if d >= approach_dist:
        dist_fac = 1.0
    else:
        t_norm   = max(0.0, (d - tol) / (approach_dist - tol))
        dist_fac = 0.25 + 0.75 * (3 * t_norm**2 - 2 * t_norm**3)

    lin_cmd = max_lin * heading_fac * dist_fac * speed_scale * ramp_factor()
    if d > tol * 2 and abs(heading_err) < math.pi / 2:
        lin_cmd = max(lin_cmd, 0.06)

    if centre_dist_m < REACT_STOP_DIST and side is None:
        lin_cmd = 0.0
        rospy.logwarn_throttle(2, "[REACT] Hard stop — no clear side at {:.2f}m".format(centre_dist_m))

    t = Twist()
    t.linear.x  = lin_cmd
    t.angular.z = ang_cmd
    cmd_pub.publish(t)
    return False

def do_avoid(cmd_pub): return True     # stub — no longer used
do_avoid._state = {"phase": "start"}   # kept so state machine refs don't crash

# ═══════════════════════════════════════════════════════════
# VOICE COMMAND LINK  — receives JSON commands from the STT server
# ═══════════════════════════════════════════════════════════
# Same framing as Pepper: 16-byte left-justified ASCII size header + UTF-8
# payload.  Payload is a JSON command, e.g.:
#     {"cmd": "goto", "label": "36"}
#     {"cmd": "stop"} / {"cmd": "resume"} / {"cmd": "home"} / {"cmd": "cancel"}
# The socket thread only stashes the latest command in `pending_cmd`; it is
# applied by the main loop so every state change stays single-threaded.
# ═══════════════════════════════════════════════════════════
def _recvall(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def send_ack(status, detail=""):
    """Best-effort status report back to the STT server (same framing)."""
    msg = json.dumps({"ack": status, "detail": detail, "label": goal_label})
    with _cmd_sock_lock:
        s = _cmd_sock
    if s is None:
        return
    try:
        payload = msg.encode("utf-8")
        s.sendall(str(len(payload)).ljust(16).encode("ascii"))
        s.sendall(payload)
    except Exception:
        pass


def command_thread(server_ip, server_port, reconnect_s):
    """Connect to the STT server and receive JSON navigation commands."""
    global pending_cmd, _cmd_sock
    while not rospy.is_shutdown():
        s = None
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.connect((server_ip, server_port))
            with _cmd_sock_lock:
                _cmd_sock = s
            rospy.loginfo("[CMD] Connected to STT server {}:{}".format(server_ip, server_port))

            while not rospy.is_shutdown():
                header = _recvall(s, 16)
                if header is None:
                    break
                try:
                    size = int(header.strip())
                except ValueError:
                    rospy.logwarn("[CMD] bad header: {!r}".format(header))
                    break
                payload = _recvall(s, size)
                if payload is None:
                    break
                try:
                    cmd = json.loads(payload.decode("utf-8", "ignore"))
                except ValueError:
                    rospy.logwarn("[CMD] bad JSON: {!r}".format(payload))
                    continue
                rospy.loginfo("[CMD] received: {}".format(cmd))
                with lock:
                    pending_cmd = cmd

        except Exception as e:
            rospy.logwarn("[CMD] link error: {} — reconnecting in {:.1f}s".format(e, reconnect_s))
        finally:
            with _cmd_sock_lock:
                _cmd_sock = None
            try:
                if s is not None:
                    s.close()
            except Exception:
                pass
        time.sleep(reconnect_s)


def _digits(s):
    """Digit-only form with leading zeros stripped: '036' -> '36', 'lab07' -> '7'."""
    d = re.sub(r"\D", "", s).lstrip("0")
    return d


def _norm(s):
    """Normalise a label for fuzzy matching (lowercase, strip articles/punct)."""
    s = s.lower().strip()
    s = re.sub(r"^(?:the|a|to|room|raum)\s+", "", s)
    s = re.sub(r"[^a-z0-9 ]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def resolve_waypoint(label):
    """Match an incoming voice label against waypoints.json keys.
       Returns (key, wp_dict) or (None, None).
       Tolerant of leading zeros: server '36' matches key '036'."""
    if not label:
        return None, None
    target     = _norm(label)
    tgt_digits = _digits(label)

    # 1. normalised exact match
    for k in waypoints:
        if _norm(k) == target:
            return k, waypoints[k]
    # 2. room-number match (leading zeros ignored): '36' == '036'
    if tgt_digits:
        for k in waypoints:
            if _digits(k) == tgt_digits:
                return k, waypoints[k]
    # 3. substring either direction (last resort)
    for k in waypoints:
        nk = _norm(k)
        if target and (target in nk or nk in target):
            return k, waypoints[k]
    return None, None


def apply_command(cmd, cmd_pub):
    """Apply a voice command dict. Called from the main loop only."""
    global mission_state, prev_mission_state, estop_reason
    global goal_label, goal_pose, effective_goal
    global flag_voice_stop, path_clear_since, ramp_start_ts, _last_ang_cmd

    action = (cmd.get("cmd") or "").lower()

    # Keyboard E-stop overrides everything — never auto-move while it's latched.
    with lock:
        manual = flag_manual
    if manual and action in ("goto", "home", "resume"):
        rospy.logwarn("[CMD] manual E-STOP active — ignoring '{}'".format(action))
        send_ack("blocked_estop", action)
        return

    if action == "goto":
        label   = cmd.get("label", "")
        key, wp = resolve_waypoint(label)
        if wp is None:
            rospy.logwarn("[CMD] goto '{}' — no matching waypoint".format(label))
            send_ack("unknown_waypoint", str(label))
            return
        with lock:
            goal_label         = key
            goal_pose          = {"x": wp["x"], "y": wp["y"]}
            effective_goal     = dict(goal_pose)
            flag_voice_stop    = False
            mission_state      = S_GO
            prev_mission_state = S_GO
            path_clear_since   = 0.0
        ramp_start_ts       = time.time()
        _bearing_history[:] = []
        _last_ang_cmd       = 0.0
        rospy.loginfo("[CMD] goto -> {} (x={:.3f} y={:.3f})".format(key, wp["x"], wp["y"]))
        send_ack("going", key)

    elif action == "stop":
        with lock:
            flag_voice_stop = True
            estop_reason    = "VOICE STOP"
        cmd_pub.publish(zero_twist())
        rospy.logwarn("[CMD] voice STOP")
        send_ack("stopped")

    elif action == "resume":
        with lock:
            flag_voice_stop = False
        rospy.loginfo("[CMD] voice RESUME")
        send_ack("resumed")

    elif action == "home":
        with lock:
            mission_state      = S_RETURN
            prev_mission_state = S_RETURN
            path_clear_since   = 0.0
        ramp_start_ts = time.time()
        rospy.loginfo("[CMD] returning home")
        send_ack("returning")

    elif action == "cancel":
        with lock:
            mission_state = S_IDLE
            goal_label    = ""
        cmd_pub.publish(zero_twist())
        rospy.loginfo("[CMD] cancelled -> IDLE")
        send_ack("cancelled")

    else:
        rospy.logwarn("[CMD] unknown action: {}".format(cmd))
        send_ack("unknown_cmd", str(action))

# ═══════════════════════════════════════════════════════════
# TERMINAL STATUS
# ═══════════════════════════════════════════════════════════
_last_status_len = 0

def print_status(state, reason=""):
    global _last_status_len
    with lock:
        p   = current_pose  or {}
        gp  = effective_goal or goal_pose or {}
        hp  = home_pose     or {}
        fd  = flag_depth
        fp  = flag_person
        fg  = flag_glass
        fm  = flag_manual
        fv  = flag_voice_stop

    dist_to_goal = dist2d(p, gp) if (p and gp) else 0.0
    rf           = ramp_factor()

    sc = {
        S_GO:        G,
        S_AT:        C,
        S_RETURN:    Y,
        S_DONE:      G,
        S_ESTOP:     R,
        S_WAIT_PATH: Y,
        S_SCAN:      C,
        S_AVOID:     B,
        S_IDLE:      DIM,
    }.get(state, W)

    flags = []
    if fd:
        with lock:
            side = obstacle_side
        side_str = " [{}]".format(side) if side else ""
        flags.append(clr(R, "DEPTH{}".format(side_str)))
    elif obstacle_side:
        with lock:
            side = obstacle_side
        flags.append(clr(Y, "wall-{}".format(side)))
    if fp: flags.append(clr(R, "PERSON"))
    if fg: flags.append(clr(R, "GLASS"))
    if fm: flags.append(clr(R, "MANUAL"))
    if fv: flags.append(clr(R, "VOICE-STOP"))
    flag_str = "  ".join(flags) if flags else clr(G, "clear")

    ramp_bar = "[{}{}]".format(
        "█" * int(rf * 10), "░" * (10 - int(rf * 10)))

    lines = [
        "",
        clr(DIM, "────────────────────────────────────────────────────"),
        "  State  : {}".format(clr(sc, state)),
        "  Target : {}  ({:.2f} m away)".format(
            clr(W, goal_label if goal_label else "—"), dist_to_goal),
        "  Pose   : x={:.3f}  y={:.3f}".format(p.get("x", 0), p.get("y", 0)),
        "  Safety : {}".format(flag_str),
        "  Ramp   : {} {:.0f}%".format(ramp_bar, rf * 100),
    ]
    if state in (S_ESTOP, S_WAIT_PATH, S_SCAN) and reason:
        lines.append("  Reason : {}".format(clr(Y, reason)))
    if state == S_IDLE:
        lines.append("  {}".format(clr(DIM, "Awaiting command from STT server...")))
    if state == S_WAIT_PATH:
        with lock:
            clear_since = path_clear_since
        hold = float(rospy.get_param("~path_clear_hold", 3.0))
        remaining = max(0.0, hold - (time.time() - clear_since)) if clear_since > 0 else hold
        lines.append("  Resume in : {:.1f} s (hold={:.0f} s)".format(remaining, hold))
    lines.append(clr(DIM,
        "  [ENTER] manual E-STOP / resume   [Ctrl+C] quit"))
    lines.append("")

    if _last_status_len > 0:
        sys.stdout.write("\033[{}A\033[J".format(_last_status_len))
    for l in lines:
        print(l)
    _last_status_len = len(lines)
    sys.stdout.flush()

# ═══════════════════════════════════════════════════════════
# KEYBOARD THREAD
# ═══════════════════════════════════════════════════════════
def keyboard_thread():
    global flag_manual, estop_reason
    while not rospy.is_shutdown():
        try:
            raw_input("")
        except NameError:
            input("")
        except EOFError:
            break
        with lock:
            if flag_manual:
                flag_manual  = False
                rospy.loginfo("[MISSION] Manual E-STOP cleared")
            else:
                flag_manual  = True
                estop_reason = "MANUAL E-STOP by operator"
                rospy.logwarn("[ESTOP] Manual stop activated")

# ═══════════════════════════════════════════════════════════
# WAYPOINT PICKER  (manual fallback — not used in voice-command mode)
# ═══════════════════════════════════════════════════════════
def pick_waypoint(wps):
    labels = sorted(wps.keys())
    banner()
    print(clr(W, "  Available waypoints:"))
    print("")
    for i, label in enumerate(labels):
        wp = wps[label]
        print("  {}{}{}   {}x={:.3f}  y={:.3f}{}   {}".format(
            clr(C, "["), clr(W, str(i + 1).rjust(2)), clr(C, "]"),
            clr(DIM, ""), wp["x"], wp["y"], RS,
            clr(Y, label)))
    print("")
    while True:
        try:
            raw_inp = raw_input
        except NameError:
            raw_inp = input
        try:
            ans = raw_inp(clr(W, "  Enter number: ")).strip()
            idx = int(ans) - 1
            if 0 <= idx < len(labels):
                chosen = labels[idx]
                print("")
                print(clr(G, "  ✓ Selected: ") + clr(W, chosen) +
                      clr(DIM, "  (x={:.3f}  y={:.3f})".format(
                          wps[chosen]["x"], wps[chosen]["y"])))
                print("")
                return chosen
            else:
                print(clr(R, "  Out of range, try again."))
        except (ValueError, KeyboardInterrupt):
            print(clr(R, "  Enter a number."))

# ═══════════════════════════════════════════════════════════
# TELEMETRY LINK  — stream camera + mission status to the server
# ═══════════════════════════════════════════════════════════
# Sends to the server's telemetry port (default 5007), same size-header
# framing, with a 1-byte type prefix on the payload:
#     b'S' + <utf-8 JSON status>     (mission status)
#     b'F' + <JPEG bytes>            (camera frame)
# The server relays both to the Pepper tablet web page.
# ═══════════════════════════════════════════════════════════
def _build_status():
    with lock:
        p      = dict(current_pose) if current_pose else {}
        gp     = effective_goal or goal_pose or {}
        st     = mission_state
        lbl    = goal_label
        reason = estop_reason
        fl = {
            "depth":      flag_depth,
            "person":     flag_person,
            "glass":      flag_glass,
            "manual":     flag_manual,
            "voice_stop": flag_voice_stop,
        }
        side = obstacle_side
    dist = dist2d(p, gp) if (p and gp) else 0.0
    return {
        "state":         st,
        "target":        lbl,
        "dist_m":        round(dist, 2),
        "flags":         fl,
        "obstacle_side": side,
        "pose":          {"x": round(p.get("x", 0.0), 3), "y": round(p.get("y", 0.0), 3)},
        "reason":        reason,
        "ts":            round(time.time(), 2),
    }


def telemetry_thread(server_ip, server_port, reconnect_s, fps, jpeg_quality, max_width):
    period = 1.0 / max(1, fps)
    while not rospy.is_shutdown():
        s = None
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.connect((server_ip, server_port))
            rospy.loginfo("[TLM] Connected to telemetry {}:{}".format(server_ip, server_port))

            while not rospy.is_shutdown():
                # ---- status ----
                sjson   = json.dumps(_build_status()).encode("utf-8")
                payload = b"S" + sjson
                s.sendall(str(len(payload)).ljust(16).encode("ascii"))
                s.sendall(payload)

                # ---- frame (Scout's RealSense colour image) ----
                with lock:
                    fr = rgb_frame.copy() if rgb_frame is not None else None
                if fr is not None:
                    h, w = fr.shape[:2]
                    if w > max_width:
                        nh = int(h * (float(max_width) / w))
                        fr = cv2.resize(fr, (max_width, nh))
                    ok, buf = cv2.imencode(".jpg", fr,
                                           [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
                    if ok:
                        payload = b"F" + buf.tobytes()
                        s.sendall(str(len(payload)).ljust(16).encode("ascii"))
                        s.sendall(payload)

                time.sleep(period)

        except Exception as e:
            rospy.logwarn("[TLM] link error: {} — reconnecting in {:.1f}s".format(e, reconnect_s))
        finally:
            try:
                if s is not None:
                    s.close()
            except Exception:
                pass
        time.sleep(reconnect_s)

# ═══════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════
def main():
    global mission_state, prev_mission_state
    global estop_reason, goal_label, goal_pose, effective_goal
    global path_clear_since, ramp_start_ts, avoid_last_ts
    global depth_confirm_ctr, depth_clear_ctr
    global pending_cmd

    waypoints_file = "waypoints.json"
    for arg in sys.argv[1:]:
        if arg.startswith("_waypoints_file:="):
            waypoints_file = arg.split(":=", 1)[1]

    try:
        with open(waypoints_file, "r") as f:
            waypoints.update(json.load(f))
    except Exception as e:
        print(clr(R, "[ERROR] Cannot load {}: {}".format(waypoints_file, e)))
        sys.exit(1)

    if not waypoints:
        print(clr(R, "[ERROR] waypoints.json is empty."))
        sys.exit(1)

    banner()
    print(clr(W, "  Voice-command mode — Scout waits for the STT server."))
    print(clr(DIM, "  Known waypoints: ") + clr(Y, ", ".join(sorted(waypoints.keys()))))
    print("")

    rospy.init_node("autonomous_mission", anonymous=False)

    # ── parameters ─────────────────────────────────────────
    max_lin  = float(rospy.get_param("~max_linear",      0.30))
    max_ang  = float(rospy.get_param("~max_angular",     0.55))
    tol      = float(rospy.get_param("~goal_tolerance",  0.25))
    loop_hz  = int  (rospy.get_param("~loop_hz",         10))

    path_clear_hold = float(rospy.get_param("~path_clear_hold", 3.0))

    # ── links to the STT server ────────────────────────────
    cmd_ip      = rospy.get_param("~cmd_server_ip",      "testbed-gpu.info.uvt.ro")
    cmd_port    = int  (rospy.get_param("~cmd_server_port", 5006))
    cmd_recon   = float(rospy.get_param("~cmd_reconnect_s",  2.0))

    # Auto-return-home is now UNCONDITIONAL (always on). The old
    # ~return_after_goal param is no longer read — after reaching any
    # waypoint Scout always drives back home, then returns to IDLE.

    # ── telemetry (camera + status to the tablet via the server) ──
    tlm_port    = int  (rospy.get_param("~tlm_server_port",  5007))
    tlm_fps     = int  (rospy.get_param("~tlm_fps",          10))
    tlm_quality = int  (rospy.get_param("~tlm_jpeg_quality", 60))
    tlm_width   = int  (rospy.get_param("~tlm_max_width",    640))

    safety_params = {
        "person_flow_thresh":    float(rospy.get_param("~person_flow_thresh",    6.0)),
        "person_confirm_frames":  int (rospy.get_param("~person_confirm_frames",  8)),
        "person_clear_frames":    int (rospy.get_param("~person_clear_frames",   20)),
        "specular_thresh":       int  (rospy.get_param("~specular_thresh",       240)),
        "depth_hole_ratio":      float(rospy.get_param("~depth_hole_ratio",      0.55)),
        "edge_density_min":      float(rospy.get_param("~edge_density_min",      0.12)),
        "glass_score_thresh":    int  (rospy.get_param("~glass_score_thresh",    3)),
        "glass_max_dist_m":      float(rospy.get_param("~glass_max_dist_m",      2.0)),
        "glass_confirm_frames":   int (rospy.get_param("~glass_confirm_frames",   6)),
        "glass_clear_frames":     int (rospy.get_param("~glass_clear_frames",    20)),
        "roi_top_frac":          float(rospy.get_param("~roi_top_frac",          0.20)),
        "roi_bot_frac":          float(rospy.get_param("~roi_bot_frac",          0.70)),
    }
    rospy.loginfo("[MISSION] Scout Mini  body={:.0f}x{:.0f}mm  min_valid={:.2f}m  safety={:.2f}m".format(
        SCOUT_LENGTH_M*1000, SCOUT_WIDTH_M*1000,
        rospy.get_param("~min_valid_dist", 0.25),
        rospy.get_param("~safety_dist",    1.00)))

    # ── publishers ──────────────────────────────────────────
    cmd_pub    = rospy.Publisher("/cmd_vel",           Twist,  queue_size=1)
    alert_pub  = rospy.Publisher("/safety/alert",      String, queue_size=1)
    status_pub = rospy.Publisher("/web_bridge/status", String, queue_size=1)

    # ── subscribers ─────────────────────────────────────────
    rospy.Subscriber("/aft_mapped_to_init",
                     Odometry, pose_cb, queue_size=1)
    rospy.Subscriber("/camera/depth/image_rect_raw",
                     Image, depth_cb, queue_size=1, buff_size=2**24)
    rospy.Subscriber("/camera/color/image_raw",
                     Image, rgb_cb,   queue_size=1, buff_size=2**24)

    # ── background threads ───────────────────────────────────
    st = threading.Thread(target=safety_thread,
                          args=(safety_params, alert_pub), name="safety")
    st.daemon = True
    st.start()

    kt = threading.Thread(target=keyboard_thread, name="keyboard")
    kt.daemon = True
    kt.start()

    ct = threading.Thread(target=command_thread,
                          args=(cmd_ip, cmd_port, cmd_recon), name="command")
    ct.daemon = True
    ct.start()

    tt = threading.Thread(target=telemetry_thread,
                          args=(cmd_ip, tlm_port, cmd_recon, tlm_fps, tlm_quality, tlm_width),
                          name="telemetry")
    tt.daemon = True
    tt.start()

    # ── wait for pose ─────────────────────────────────────────
    rate = rospy.Rate(loop_hz)
    banner()
    print(clr(W, "  Scout Mini ready — listening for commands from the STT server."))
    print(clr(DIM, "  STT server : {}  (cmd:{}  tlm:{})".format(cmd_ip, cmd_port, tlm_port)))
    print(clr(DIM, "  Waiting for /aft_mapped_to_init ..."))
    print("")

    while not rospy.is_shutdown() and current_pose is None:
        rate.sleep()

    with lock:
        hp = dict(home_pose)

    print(clr(G, "  ✓ Pose received. Home: x={:.3f}  y={:.3f}".format(hp["x"], hp["y"])))
    print(clr(DIM, "  Idle — awaiting voice commands.  [ENTER] manual E-STOP"))

    mission_state      = S_IDLE
    prev_mission_state = S_IDLE
    path_clear_since   = 0.0
    ramp_start_ts      = 0.0

    # ════════════════════════════════════════════════════════
    # MAIN STATE MACHINE LOOP
    # ════════════════════════════════════════════════════════
    while not rospy.is_shutdown():

        # Apply any voice command received since the last tick
        # (done here so all state changes stay single-threaded).
        with lock:
            cmd = pending_cmd
            pending_cmd = None
        if cmd is not None:
            apply_command(cmd, cmd_pub)

        with lock:
            any_stop = flag_manual or flag_voice_stop or flag_person or flag_glass
            reason   = estop_reason
            eg       = dict(effective_goal) if effective_goal else None
            gp       = dict(goal_pose)      if goal_pose      else None
            hp_now   = dict(home_pose)      if home_pose      else None
            pose_now = dict(current_pose)   if current_pose   else None

        # ── transitions: only manual/voice/person/glass cause state changes ──
        if any_stop and mission_state not in (
                S_ESTOP, S_WAIT_PATH, S_SCAN, S_AVOID, S_IDLE, S_DONE):

            if flag_manual or flag_voice_stop:
                prev_mission_state = mission_state
                mission_state      = S_ESTOP

            elif flag_glass:
                prev_mission_state   = mission_state
                mission_state        = S_SCAN
                do_glass_scan._state = {"phase": "start"}

            elif flag_person:
                prev_mission_state = mission_state
                mission_state      = S_WAIT_PATH
                path_clear_since   = 0.0

            cmd_pub.publish(zero_twist())
            ramp_start_ts = 0.0
            _bearing_history[:] = []
            _last_ang_cmd = 0.0

        # ══════════════════════════════════════════════════
        # STATE: IDLE  (waiting for a command from the server)
        # ══════════════════════════════════════════════════
        if mission_state == S_IDLE:
            cmd_pub.publish(zero_twist())
            print_status(S_IDLE)
            rate.sleep()
            continue

        # ══════════════════════════════════════════════════
        # STATE: MANUAL / VOICE ESTOP
        # ══════════════════════════════════════════════════
        if mission_state == S_ESTOP:
            cmd_pub.publish(zero_twist())
            print_status(S_ESTOP, reason)
            with lock:
                cleared = not (flag_manual or flag_voice_stop)
            if cleared:
                rospy.sleep(1.0)
                mission_state = prev_mission_state
                ramp_start_ts = time.time()
            rate.sleep()
            continue

        # ══════════════════════════════════════════════════
        # STATE: WAIT_PATH  (depth obstacle or person)
        # ══════════════════════════════════════════════════
        if mission_state == S_WAIT_PATH:
            cmd_pub.publish(zero_twist())
            print_status(S_WAIT_PATH, reason)

            with lock:
                still_blocked = (flag_depth or flag_person or flag_glass
                                 or flag_manual or flag_voice_stop)

            if still_blocked:
                path_clear_since = 0.0
            else:
                now = time.time()
                if path_clear_since == 0.0:
                    path_clear_since = now
                elif (now - path_clear_since) >= path_clear_hold:
                    rospy.loginfo("[MISSION] Path clear — resuming")
                    with lock:
                        fd = flag_depth
                    if fd:
                        mission_state   = S_AVOID
                        do_avoid._state = {"phase": "start"}
                    else:
                        mission_state = prev_mission_state
                    path_clear_since = 0.0
                    ramp_start_ts    = time.time()

            rate.sleep()
            continue

        # ══════════════════════════════════════════════════
        # STATE: GLASS_SCAN  (rotate to assess glass surface)
        # ══════════════════════════════════════════════════
        if mission_state == S_SCAN:
            print_status(S_SCAN, reason)
            scan_done = do_glass_scan(cmd_pub)
            if scan_done:
                with lock:
                    glass_still = flag_glass
                if glass_still:
                    rospy.logwarn("[MISSION] Glass confirmed after scan — waiting")
                    mission_state    = S_WAIT_PATH
                    path_clear_since = 0.0
                else:
                    rospy.loginfo("[MISSION] Glass scan: surface clear, resuming")
                    mission_state = prev_mission_state
                    ramp_start_ts = time.time()
            rate.sleep()
            continue

        # ══════════════════════════════════════════════════
        # STATE: AVOID_OBS  — side-step around static obstacle
        # ══════════════════════════════════════════════════
        if mission_state == S_AVOID:
            print_status(S_AVOID, estop_reason)
            result = do_avoid(cmd_pub)
            if result is True:
                avoid_last_ts = time.time()
                rospy.sleep(0.3)
                with lock:
                    depth_still = flag_depth
                if depth_still:
                    rospy.logwarn("[MISSION] Obstacle still present after avoid — retrying")
                    do_avoid._state = {"phase": "start"}
                    depth_confirm_ctr = 0
                else:
                    mission_state = prev_mission_state
                    ramp_start_ts = time.time()
                    rospy.loginfo("[MISSION] Avoid complete — resuming")
            elif result == "blocked":
                rospy.logwarn("[MISSION] Avoid blocked mid-manoeuvre — waiting")
                mission_state    = S_WAIT_PATH
                path_clear_since = 0.0
            rate.sleep()
            continue

        # ══════════════════════════════════════════════════
        # STATE: GO_WAYPOINT
        # ══════════════════════════════════════════════════
        if mission_state == S_GO:
            print_status(S_GO)
            target = eg if eg else gp
            if target is None:
                mission_state = S_IDLE
            else:
                with lock:
                    fd = flag_depth
                nav_fn = reactive_steer if fd else navigate_to
                if nav_fn(target, cmd_pub, max_lin, max_ang, tol):
                    cmd_pub.publish(zero_twist())
                    mission_state = S_AT
                    rospy.sleep(2.0)

        # ══════════════════════════════════════════════════
        # STATE: AT_WAYPOINT  — always return home automatically
        # ══════════════════════════════════════════════════
        elif mission_state == S_AT:
            print_status(S_AT)
            status_pub.publish(String(data=json.dumps({
                "event": "at_waypoint",
                "label": goal_label,
                "pose":  {"x": pose_now["x"], "y": pose_now["y"]} if pose_now else {},
            })))
            send_ack("arrived", goal_label)
            # Auto-return-home is unconditional: after every waypoint Scout
            # drives back home, then goes IDLE for the next command.
            rospy.loginfo("[MISSION] Waypoint reached — returning home automatically")
            mission_state = S_RETURN
            ramp_start_ts = time.time()

        # ══════════════════════════════════════════════════
        # STATE: RETURN_HOME
        # ══════════════════════════════════════════════════
        elif mission_state == S_RETURN:
            print_status(S_RETURN)
            with lock:
                fd = flag_depth
            nav_fn = reactive_steer if fd else navigate_to
            if hp_now and nav_fn(hp_now, cmd_pub, max_lin, max_ang, tol):
                cmd_pub.publish(zero_twist())
                rospy.loginfo("[MISSION] Home reached — idle, awaiting next command")
                send_ack("home")
                with lock:
                    goal_label = ""
                mission_state = S_IDLE

        # ══════════════════════════════════════════════════
        # STATE: DONE  (only reached on explicit shutdown paths)
        # ══════════════════════════════════════════════════
        elif mission_state == S_DONE:
            cmd_pub.publish(zero_twist())
            print_status(S_DONE)
            break

        rate.sleep()

    # ── shutdown ───────────────────────────────────────────
    cmd_pub.publish(zero_twist())
    print("")
    print(clr(G, "  ✓ Scout Mini shutting down."))
    print("")


if __name__ == "__main__":
    main()