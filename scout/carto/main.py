# -*- coding: utf-8 -*-
"""
record_waypoints.py  —  Scout Mini Agile  waypoint recorder ("carto")
=====================================================================
Companion tool to autonomous_mission_v2.py.

The mission script CONSUMES waypoints.json. This tool PRODUCES / edits it.

How it works
────────────
Subscribes to the same pose source the mission uses (/aft_mapped_to_init).
Drive / push Scout to a spot, then from this terminal:

    [ENTER]        capture the current pose  → asks for a label, saves
    l   + ENTER    list all stored waypoints
    d   + ENTER    delete a waypoint by label
    r   + ENTER    rename a waypoint
    h   + ENTER    (re)capture "home" reference (informational only)
    q   + ENTER    quit  (file is already saved after every change)

Each waypoint is written exactly in the format the mission expects:

    { "036": { "x": 1.234, "y": -0.567, "yaw": 1.5708 } }

`yaw` is stored as a convenience/metadata — the mission only reads x and y,
so the extra key is harmless. resolve_waypoint() in the mission strips
leading zeros, so a label typed as "36" will still match a "036" key and
vice-versa; this tool optionally zero-pads pure numbers to 3 digits so the
keys stay tidy (toggle with ~zero_pad).

Run (matches the mission's arg style):
    rosrun <pkg> record_waypoints.py _waypoints_file:=waypoints.json
    # or
    python record_waypoints.py _waypoints_file:=waypoints.json
"""

import rospy
import json
import math
import os
import sys
import threading

from nav_msgs.msg import Odometry
import tf.transformations as tft

# ═══════════════════════════════════════════════════════════
# TERMINAL COLOURS  (same palette as the mission script)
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
    print(clr(C, "║") + clr(W, "    WAYPOINT RECORDER — SCOUT MINI AGILE          ") + clr(C, "║"))
    print(clr(C, "║") + clr(DIM, "    capture poses  →  waypoints.json               ") + clr(C, "║"))
    print(clr(C, "╚══════════════════════════════════════════════════╝"))
    print("")

# ═══════════════════════════════════════════════════════════
# SHARED STATE
# ═══════════════════════════════════════════════════════════
lock         = threading.Lock()
current_pose = None
home_pose    = None

# ═══════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════
def yaw_from_quat(q):
    _, _, yaw = tft.euler_from_quaternion([q.x, q.y, q.z, q.w])
    return yaw

def prompt(text):
    """Python 2/3 compatible blocking input."""
    try:
        return raw_input(text)
    except NameError:
        return input(text)

def normalise_label(label, zero_pad):
    """Tidy a label. Pure numbers optionally zero-padded to 3 digits
       ('36' -> '036') so keys sort and read nicely. Anything else is
       returned trimmed as-is."""
    label = label.strip()
    if zero_pad and label.isdigit():
        return label.zfill(3)
    return label

# ═══════════════════════════════════════════════════════════
# CALLBACK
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
            home_pose = dict(current_pose)

# ═══════════════════════════════════════════════════════════
# FILE I/O
# ═══════════════════════════════════════════════════════════
def load_waypoints(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            print(clr(R, "  [WARN] {} is not a JSON object — starting empty.".format(path)))
            return {}
        return data
    except Exception as e:
        print(clr(R, "  [WARN] Could not read {}: {} — starting empty.".format(path, e)))
        return {}

def save_waypoints(path, wps):
    """Atomic-ish save: write to a temp file then replace."""
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(wps, f, indent=2, sort_keys=True)
            f.write("\n")
        os.rename(tmp, path)
        return True
    except Exception as e:
        print(clr(R, "  [ERROR] Save failed: {}".format(e)))
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        return False

# ═══════════════════════════════════════════════════════════
# UI ACTIONS
# ═══════════════════════════════════════════════════════════
def list_waypoints(wps):
    print("")
    if not wps:
        print(clr(DIM, "  (no waypoints yet)"))
        print("")
        return
    print(clr(W, "  Stored waypoints ({}):".format(len(wps))))
    print("")
    for i, label in enumerate(sorted(wps.keys())):
        wp = wps[label]
        yaw = wp.get("yaw", None)
        yaw_str = "  yaw={:+.3f}".format(yaw) if yaw is not None else ""
        print("  {}{}{}  {}  {}x={:+.3f}  y={:+.3f}{}{}".format(
            clr(C, "["), clr(W, str(i + 1).rjust(2)), clr(C, "]"),
            clr(Y, label.ljust(12)),
            DIM, wp.get("x", 0.0), wp.get("y", 0.0), yaw_str, RS))
    print("")

def capture(wps, path, zero_pad):
    with lock:
        pose = dict(current_pose) if current_pose else None
    if pose is None:
        print(clr(R, "  No pose yet — is /aft_mapped_to_init publishing?"))
        return

    print("")
    print(clr(G, "  Current pose: ") +
          clr(W, "x={:+.3f}  y={:+.3f}  yaw={:+.3f}".format(
              pose["x"], pose["y"], pose["yaw"])))
    raw = prompt(clr(W, "  Label for this waypoint (blank to cancel): "))
    label = normalise_label(raw, zero_pad)
    if not label:
        print(clr(DIM, "  Cancelled."))
        return

    if label in wps:
        ans = prompt(clr(Y, "  '{}' exists — overwrite? [y/N]: ".format(label))).strip().lower()
        if ans not in ("y", "yes"):
            print(clr(DIM, "  Kept existing."))
            return

    wps[label] = {
        "x":   round(pose["x"], 4),
        "y":   round(pose["y"], 4),
        "yaw": round(pose["yaw"], 4),
    }
    if save_waypoints(path, wps):
        print(clr(G, "  ✓ Saved ") + clr(W, label) +
              clr(DIM, "  (x={:+.3f}  y={:+.3f})".format(pose["x"], pose["y"])))

def delete(wps, path):
    if not wps:
        print(clr(DIM, "  Nothing to delete."))
        return
    raw = prompt(clr(W, "  Label to delete (blank to cancel): ")).strip()
    if not raw:
        return
    # accept either the exact key or a digit-tolerant match
    key = raw if raw in wps else None
    if key is None and raw.isdigit():
        want = raw.lstrip("0")
        for k in wps:
            if k.lstrip("0") == want:
                key = k
                break
    if key is None:
        print(clr(R, "  No waypoint matching '{}'.".format(raw)))
        return
    ans = prompt(clr(Y, "  Delete '{}'? [y/N]: ".format(key))).strip().lower()
    if ans in ("y", "yes"):
        del wps[key]
        if save_waypoints(path, wps):
            print(clr(G, "  ✓ Deleted ") + clr(W, key))

def rename(wps, path, zero_pad):
    if not wps:
        print(clr(DIM, "  Nothing to rename."))
        return
    old = prompt(clr(W, "  Current label: ")).strip()
    if old not in wps:
        print(clr(R, "  No waypoint '{}'.".format(old)))
        return
    new = normalise_label(prompt(clr(W, "  New label: ")), zero_pad)
    if not new:
        print(clr(DIM, "  Cancelled."))
        return
    if new in wps and new != old:
        ans = prompt(clr(Y, "  '{}' exists — overwrite? [y/N]: ".format(new))).strip().lower()
        if ans not in ("y", "yes"):
            return
    wps[new] = wps.pop(old)
    if save_waypoints(path, wps):
        print(clr(G, "  ✓ Renamed ") + clr(W, "{} → {}".format(old, new)))

# ═══════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════
def main():
    waypoints_file = "waypoints.json"
    for arg in sys.argv[1:]:
        if arg.startswith("_waypoints_file:="):
            waypoints_file = arg.split(":=", 1)[1]

    rospy.init_node("waypoint_recorder", anonymous=True)

    zero_pad  = bool(rospy.get_param("~zero_pad", True))
    pose_topic = rospy.get_param("~pose_topic", "/aft_mapped_to_init")

    wps = load_waypoints(waypoints_file)

    rospy.Subscriber(pose_topic, Odometry, pose_cb, queue_size=1)

    banner()
    print(clr(W, "  File       : ") + clr(Y, waypoints_file) +
          clr(DIM, "   ({} existing)".format(len(wps))))
    print(clr(W, "  Pose topic : ") + clr(Y, pose_topic))
    print(clr(DIM, "  zero-pad numeric labels: {}".format("on" if zero_pad else "off")))
    print("")
    print(clr(DIM, "  Waiting for first pose on {} ...".format(pose_topic)))

    rate = rospy.Rate(10)
    while not rospy.is_shutdown() and current_pose is None:
        rate.sleep()
    if rospy.is_shutdown():
        return

    print(clr(G, "  ✓ Pose received — ready to record."))
    list_waypoints(wps)

    help_line = clr(DIM,
        "  [ENTER] capture   l list   d delete   r rename   q quit")

    while not rospy.is_shutdown():
        print(help_line)
        try:
            cmd = prompt(clr(W, "  > ")).strip().lower()
        except (EOFError, KeyboardInterrupt):
            break

        if cmd == "":
            capture(wps, waypoints_file, zero_pad)
        elif cmd in ("l", "list"):
            list_waypoints(wps)
        elif cmd in ("d", "del", "delete"):
            delete(wps, waypoints_file)
        elif cmd in ("r", "rename"):
            rename(wps, waypoints_file, zero_pad)
        elif cmd in ("h", "home"):
            with lock:
                hp = dict(home_pose) if home_pose else None
            if hp:
                print(clr(G, "  Home reference: ") +
                      clr(W, "x={:+.3f}  y={:+.3f}".format(hp["x"], hp["y"])))
        elif cmd in ("q", "quit", "exit"):
            break
        else:
            print(clr(R, "  Unknown command '{}'.".format(cmd)))

    print("")
    print(clr(G, "  ✓ Done. {} waypoint(s) in {}.".format(len(wps), waypoints_file)))
    print("")


if __name__ == "__main__":
    main()