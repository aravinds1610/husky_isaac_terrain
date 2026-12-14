# aisens_projection

Turns the AISENS segmentation mask into 3D points that the Nav2 costmap can use, so the robot
stays on ground the model calls drivable.

```
RGB ──► aisens_inference ──► mask (mono8) ───┐                      ┌─► drivable_points     ─► clear ┐
                                              ├─► semantic_projection┤                                 ├─► Nav2 semantic_layer
depth image + CameraInfo ─────────────────────┘  (back-project + TF) └─► non_drivable_points ─► mark  ┘
```

Run it on the robot with `ros2 launch aisens_projection projection.launch.py` (part of
`husky_navigation robot.launch.py`); parameters are in `config/oak_lr.yaml`.

For every masked pixel, the node looks up its depth and back-projects it with the camera
intrinsics:

```
x = (u - cx) * Z / fx      y = (v - cy) * Z / fy      z = Z
```

This is the same math as `New_fusion/camera_3D_projection.py` on `feature/data_pipeline`.
Every pixel with valid depth goes into exactly one of two clouds: masked pixels into
`/perception/drivable_points`, the rest into `/perception/non_drivable_points`. The node then
uses tf2 to move the points from the camera optical frame into `base_link` and publishes both.

There are two differences from the offline script:

- **Intrinsics come from the live `CameraInfo`.** The script had the OAK-D values
  (fx=456.87, cx=379.28) hardcoded.
- **Points are moved with TF at each frame's timestamp,** so the output stays correct
  while the robot is moving.

## Files

| File | What it is |
|---|---|
| `aisens_projection/projection.py` | `backproject(mask, depth, K, ...)` and `split_mask(...)`. Pure numpy with no ROS, so you can call them on recorded frames. |
| `aisens_projection/projection_node.py` | ROS 2 node `semantic_projection`. A thin wrapper around both. |
| `launch/projection.launch.py`, `config/oak_lr.yaml` | Robot launch + OAK-D LR topics and `depth_scale`. |
| `test/test_projection.py` | 22 offline unit tests. |

## The mask contract

`aisens_inference` (`fusion_node`) publishes `/perception/mask` to this contract. Any other mask
source must keep it too:

1. **Values 0/255, `mono8`.** This node counts only pixels above `mask_threshold` (default 127)
   as drivable. A raw 0/1 mask makes **every pixel non-drivable**: the costmap draws a wall
   around the robot and it refuses to move. Either scale to 0/255, or run this node with
   `mask_threshold:=0`.
2. **The header is the source camera image's.** This node pairs mask and depth by timestamp,
   within `sync_slop` (0.05 s). A mask stamped with the time inference finished never pairs,
   and nothing is published.

The mask can stay at 224x224. The node resizes it to the depth image with
nearest-neighbour interpolation.

## What the mask must mean

The node assumes masked pixels are **drivable floor** (`mask_semantics: free`). That
matches the recordings: on all 10 FAPS frames, the top half of every mask is empty, and
`labeling_visualization/` labels the masks "floor".

Nav2 uses the drivable cloud **only to clear** and the non-drivable cloud **only to mark**,
so a grass verge or kerb that the LiDAR cannot see still becomes an obstacle. If the model
ever changes to segment **obstacles** instead, set `mask_semantics: obstacle`: the node then
inverts the mask and the costmap wiring stays as it is.

## Test 1: offline, on recorded frames (no ROS)

```bash
cd <workspace>
python3 -m pytest src/aisens_projection/test/test_projection.py -v
```

To try it on your own frames:

```python
import numpy as np, cv2, sys
sys.path.insert(0, "src/aisens_projection")
from aisens_projection.projection import backproject

mask  = cv2.imread("mask.png", cv2.IMREAD_GRAYSCALE)        # any nonzero = floor
depth = cv2.imread("depth.png", cv2.IMREAD_UNCHANGED)       # uint16 mm
mask  = cv2.resize(mask, depth.shape[::-1], interpolation=cv2.INTER_NEAREST)
K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])         # of the DEPTH image

pts = backproject(mask, depth, K, depth_scale=0.001, max_range=8.0, stride=4)
print(pts.shape, pts.min(0), pts.max(0))
```

Sanity check: the points are in the **optical frame** (z forward, x right, y down). Floor
points should have **positive y**, roughly equal to the camera's height above the floor,
and z should run from about 0.3 m out to max_range.

## Test 2: on the robot / a bag

```bash
ros2 launch aisens_projection projection.launch.py     # OAK topics from config/oak_lr.yaml
```

Then check:

```bash
ros2 topic hz /perception/drivable_points          # should follow the mask rate
ros2 topic echo /perception/drivable_points --once --field width       # >0 on a path
ros2 topic echo /perception/non_drivable_points --once --field width   # >0 beside it
```

In RViz, show both clouds with Fixed Frame `base_link`. The points should lie flat on the
floor (z ≈ -0.13, base_link is 0.13 m above ground) in front of the robot: drivable ones on
the path, non-drivable ones beside it, lining up with the overlay image.

### Parameters

| Parameter | Default | Notes |
|---|---|---|
| `mask_topic` | `/perception/mask` | mono8 |
| `depth_topic` | `/realsense/depth/depth/image_raw` | The default is the **sim** topic; `oak_lr.yaml` sets `/oak/stereo/image_raw`. |
| `camera_info_topic` | `/realsense/color/camera_info` | Must describe the **depth** image; `oak_lr.yaml` sets `/oak/stereo/camera_info`. |
| `drivable_topic` | `/perception/drivable_points` | → `semantic_layer` source `drivable` (clearing) |
| `non_drivable_topic` | `/perception/non_drivable_points` | → `semantic_layer` source `non_drivable` (marking) |
| `publish_non_drivable` | `true` | `false` = clearing only, the old behaviour |
| `target_frame` | `base_link` | |
| `depth_scale` | `0.001` | Multiplies raw depth to get metres. `0.001` for uint16 mm (OAK), `1.0` for 32FC1 metres (sim). |
| `min_range` / `max_range` | `0.3` / `8.0` m | Beyond ~8 m a pixel is coarser than a costmap cell, so those points are dropped. |
| `stride` | `4` | Uses every 4th pixel in each direction (~1/16 of the points), so the costmap isn't flooded. |
| `sync_slop` | `0.05` s | Allowed mask/depth timestamp gap. |
| `sync_queue_size` | `30` | Depth frames held while inference runs (1 s at 30 Hz). |
| `mask_threshold` | `127` | Pixels **above** this count as masked. |
| `mask_semantics` | `free` | `free`: masked = drivable. `obstacle`: masked = NOT drivable (mask inverted). |

## Things that fail silently (check these first if the cloud is empty)

| Symptom | Likely cause |
|---|---|
| Nothing published at all | Mask and depth stamps more than 50 ms apart, or the mask has no header stamp. |
| "waiting for CameraInfo" in the log | `camera_info_topic` is wrong. |
| Drivable cloud always width 0, non-drivable full | Mask is 0/1 with threshold 127 (see trap 1). |
| Both clouds width 0 | `depth_scale` is wrong for the depth encoding. |
| "TF ... ->base_link" warnings | The depth image's `frame_id` isn't in the TF tree. |
| Points offset sideways or at the wrong distance | Depth is not aligned to the RGB image, or the CameraInfo doesn't match the depth image. |

Check the depth encoding with:

```bash
ros2 topic echo <depth topic> --once --field encoding
#   16UC1 -> depth_scale 0.001     32FC1 -> depth_scale 1.0
```

## How it plugs into Nav2

Both costmaps in `husky_navigation/config/navigation_params.yaml` carry a dedicated layer:

```yaml
semantic_layer:
  plugin: "nav2_costmap_2d::ObstacleLayer"
  min_obstacle_height: -0.6        # layer-level gate too (Jazzy); ground is at z ~ -0.13
  max_obstacle_height: 0.2
  observation_sources: drivable non_drivable
  drivable:     {topic: /perception/drivable_points,     marking: False, clearing: True,  min_obstacle_height: -0.6, max_obstacle_height: 0.2}
  non_drivable: {topic: /perception/non_drivable_points, marking: True,  clearing: False, min_obstacle_height: -0.6, max_obstacle_height: 0.2}
```

- **Negative `min_obstacle_height`, at both levels.** `base_link` (z = 0 in odom/map) is 0.13 m
  above the floor, so ground points sit at z ≈ -0.13; the default 0.0 drops every one.
- **Low `max_obstacle_height`.** The layer classifies *ground*. Tall things belong to the LiDAR
  `scan` and OAK `oak_depth` sources, which stay in their own layers. Without the cap, a person
  seen once would stay painted in the global costmap.
- **Marks within 4 m** (`obstacle_max_range`), the same as the OAK voxel layer. Clearing reaches 6.5 m.
- **Its own layer.** LiDAR clearing never erases a semantic mark and vice versa. Within one
  update the layer clears first and marks second, so a drivable ray passing over a verge cell
  does not erase it.

The model is never the only thing detecting obstacles.

Limits:

- A path narrower than the robot's footprint (0.70 m wide) cannot be planned once its edges are marked.
- If the model wrongly marks part of the path as not drivable, that patch blocks the path until the
  camera sees it as drivable again.

To run on geometry alone, start `robot.launch.py` with `projection:=false`, or set
`enabled: False` under `semantic_layer` in both costmaps. With no mask publisher the layer stays empty.

## Validation on recorded data

2026-09-15 recordings: two recordings, 194 frames, each with RGB, OAK stereo depth, labelled
drivable-ground masks and `camera_info`. `split_mask()` / `backproject()` ran with the robot
parameters (`config/oak_lr.yaml`), and the `semantic_layer` was replayed on a top-down grid:
height gate, clearing by raytrace, marking, then inflation by the footprint.

| Check | Result |
|---|---|
| Mask format | 0/255 at 640×400, the same resolution as depth |
| Mask ↔ depth alignment | 96–98 % of drivable points (median per frame) lie within 10 cm of one ground plane. Depth is aligned to RGB (`stereo.i_align_depth: true` in `husky_bringup/config/oakd_lr.yaml`) and `depth_scale: 0.001` is right. |
| Depth / intrinsics | `16UC1` in `oak_rgb_camera_optical_frame`, fx 380.7, cx 316.1, the same on `/oak/stereo/camera_info` and `/oak/rgb/camera_info` |
| Camera pose in the recordings | 0.53 m above the ground, level. This was the older sensor-array rig, **not** the arch. |
| Plannable path to drivable ground ≥ 3 m ahead | **83 % → 98 %** (166 of 169 frames) after two changes the replay showed were needed, both now in `navigation_params.yaml`: the Husky footprint instead of `robot_radius: 0.54` (which closed corridors), and semantic marking capped at 4 m (stereo errors on a striped roller door created phantom marks). |
| Remaining blocked frames | 2 in a cluttered office (chair bases, a bin) and 1 corridor with a stereo phantom inside 4 m. Another 18 frames face a wall or door, where "no path" is correct. |

Not covered: the live inference node on the robot, Nav2 at runtime, and the model's accuracy from
the higher arch viewpoint.
