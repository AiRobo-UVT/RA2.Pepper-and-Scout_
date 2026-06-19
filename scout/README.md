# scout — Scout Mini Agile autonomy

ROS-based software that runs **on the Scout Mini Agile** ground robot. It drives
the robot to named waypoints on voice command, while watching for obstacles,
people, and glass walls with an Intel RealSense camera.

Physical base: 612 × 580 × 245 mm (the LiDAR sits higher — mind clearance above 245 mm).

## Mission state machine (`auto/`)

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> GO_WAYPOINT: cmd goto
    GO_WAYPOINT --> AT_WAYPOINT: reached
    AT_WAYPOINT --> RETURN_HOME: auto (always)
    RETURN_HOME --> IDLE: home reached

    GO_WAYPOINT --> ESTOP: manual / voice stop
    RETURN_HOME --> ESTOP: manual / voice stop
    ESTOP --> GO_WAYPOINT: cleared
    ESTOP --> RETURN_HOME: cleared

    GO_WAYPOINT --> WAIT_PATH: person / depth obstacle
    WAIT_PATH --> GO_WAYPOINT: path clear (hold)
    WAIT_PATH --> AVOID_OBS: depth still blocking
    AVOID_OBS --> GO_WAYPOINT: clear

    GO_WAYPOINT --> GLASS_SCAN: glass detected
    GLASS_SCAN --> GO_WAYPOINT: surface clear
    GLASS_SCAN --> WAIT_PATH: glass confirmed

    IDLE --> RETURN_HOME: cmd home
    GO_WAYPOINT --> IDLE: cmd cancel
```

Commands arrive as JSON from the STT server; safety flags (depth / person / glass)
and the keyboard E-stop force the transitions out of driving states. After any
waypoint Scout **always** returns home, then waits in `IDLE`.

## Subprojects

| Folder | Tool | Purpose |
|--------|------|---------|
| [`auto/`](auto/) | `main.py` — autonomous mission | Connects to the STT server, waits for voice commands, navigates safely |
| [`carto/`](carto/) | `main.py` — waypoint recorder | Drive Scout around and capture poses into `waypoints.json` |

The recorder **produces** `waypoints.json`; the mission **consumes** it.

## Requirements

- ROS (e.g. Melodic/Noetic) with `rospy`, `tf`, `nav_msgs`, `geometry_msgs`,
  `sensor_msgs`, `std_msgs`
- Python with `numpy` and `opencv` (`cv2`)
- Topics available on the robot:
  - `/aft_mapped_to_init` (Odometry — pose, e.g. from LiDAR SLAM)
  - `/camera/color/image_raw` and `/camera/depth/image_rect_raw` (RealSense)
  - publishes `/cmd_vel`, `/safety/alert`, `/web_bridge/status`

---

## 1. Record waypoints (`carto/`)

```bash
rosrun <pkg> record_waypoints.py _waypoints_file:=waypoints.json
# or
python carto/main.py _waypoints_file:=waypoints.json
```

Drive/push Scout to a spot, then from the terminal:

| Key | Action |
|-----|--------|
| `ENTER` | capture current pose, prompt for a label, save |
| `l` | list stored waypoints |
| `d` | delete a waypoint |
| `r` | rename a waypoint |
| `h` | show captured "home" reference |
| `q` | quit |

Each waypoint is stored as `{ "036": { "x": …, "y": …, "yaw": … } }`. The mission
only reads `x`/`y`; `yaw` is metadata. Pure-number labels are zero-padded to 3
digits (toggle with `~zero_pad`), and matching is leading-zero tolerant.

---

## 2. Run the mission (`auto/`)

```bash
rosrun <pkg> autonomous_mission_v2.py _waypoints_file:=waypoints.json
# or
python auto/main.py _waypoints_file:=waypoints.json
```

Scout loads the waypoints, connects to the STT server, and waits in **IDLE** for
JSON commands (delivered by the server over TCP 5006):

```json
{"cmd": "goto", "label": "36"}   // drive to the matching waypoint
{"cmd": "stop"}                  // voice E-stop
{"cmd": "resume"}                // clear voice E-stop
{"cmd": "home"}                  // return to start
{"cmd": "cancel"}                // abort → IDLE
```

After reaching any waypoint, Scout **always returns home automatically**, then
goes back to IDLE. It streams its camera and status to the server (TCP 5007) for
the Pepper tablet dashboard, and reports acks back to the server.

Press `ENTER` in the terminal at any time for a **manual E-stop** (press again to
clear); `Ctrl+C` quits.

### Safety behaviours

- **Depth obstacle** — front-centre too close → stop and wait, with reactive
  side-steering toward the clearer side.
- **Moving person** — optical-flow detection → stops short with a standoff offset.
- **Glass** — 4-cue detector (specular highlights, depth holes, zero-depth blobs,
  vertical edges) → rotate-in-place scan to confirm before proceeding.
- **Soft speed ramp** after every stop, plus smoothed bearing/heading control for
  fluid driving.

### Key ROS params (`~`)

| Param | Default | Meaning |
|-------|---------|---------|
| `cmd_server_ip` | `testbed-gpu.info.uvt.ro` | STT server host |
| `cmd_server_port` / `tlm_server_port` | `5006` / `5007` | command / telemetry ports |
| `max_linear` / `max_angular` | `0.30` / `0.55` | speed limits (m/s, rad/s) |
| `goal_tolerance` | `0.25` | arrival radius (m) |
| `safety_dist` / `min_valid_dist` | `1.00` / `0.25` | depth stop / min valid range (m) |
| `path_clear_hold` | `3.0` | seconds path must stay clear before resuming |
| `glass_score_thresh` / `glass_max_dist_m` | `3` / `2.0` | glass confirm score / max range |
| `person_flow_thresh` | `6.0` | person optical-flow sensitivity |

(See `auto/main.py` for the full parameter list.)
