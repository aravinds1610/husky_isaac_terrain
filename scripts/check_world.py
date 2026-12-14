"""Independent check of worlds/terrain.usd. Exit 0 = all pass.

Run:  ~/isaacsim/python.sh scripts/check_world.py
"""
import math
import os
import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

MAX_SLOPE_DEG = 15.0   # design limit chosen for step 1 (not an A300 spec)
PAD_CHECK_R = 3.0      # m, must be flat inside this radius
PAD_TOL = 0.01         # m

path = Path(__file__).resolve().parent.parent / "worlds" / "terrain.usd"
results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


stage = Usd.Stage.Open(str(path))
check("file opens", stage is not None, str(path))
if stage:
    check("up axis Z", UsdGeom.GetStageUpAxis(stage) == "Z", UsdGeom.GetStageUpAxis(stage))
    scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    check("physics scene", len(scenes) == 1, f"{len(scenes)} found")

    prim = stage.GetPrimAtPath("/World/Terrain")
    check("terrain prim", prim.IsValid(), "/World/Terrain")
    check("collision API", prim.HasAPI(UsdPhysics.CollisionAPI), "CollisionAPI")
    approx = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
    check("triangle-mesh collider", approx == "none", f"approximation={approx}")

    n = prim.GetCustomDataByKey("terrain:n")
    res = prim.GetCustomDataByKey("terrain:res")
    pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get())
    check("point count", len(pts) == n * n, f"{len(pts)} pts, grid {n}x{n}")
    tri_n = len(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get())
    check("triangle count", tri_n == 2 * (n - 1) ** 2, f"{tri_n} tris")

    H = pts[:, 2].reshape(n, n)
    gy, gx = np.gradient(H, res)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    check("max slope", slope.max() <= MAX_SLOPE_DEG,
          f"{slope.max():.1f} deg (limit {MAX_SLOPE_DEG}), mean {slope.mean():.1f} deg")

    size = prim.GetCustomDataByKey("terrain:size")

    def terrain_h(x, y):  # bilinear on the mesh grid, independent of the builder
        fi = min(max((x + size / 2) / res, 0), n - 1 - 1e-9)
        fj = min(max((y + size / 2) / res, 0), n - 1 - 1e-9)
        i, j = int(fi), int(fj)
        u, v = fi - i, fj - j
        return ((1 - u) * (1 - v) * H[j, i] + u * (1 - v) * H[j, i + 1]
                + (1 - u) * v * H[j + 1, i] + u * v * H[j + 1, i + 1])

    sp = stage.GetPrimAtPath("/World/SpawnPoint")
    check("spawn point", sp.IsValid(), "/World/SpawnPoint")
    st = UsdGeom.Xformable(sp).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    sx, sy = st[0], st[1]
    clear_r = sp.GetCustomDataByKey("spawn:clear_r")
    r = np.hypot(pts[:, 0] - sx, pts[:, 1] - sy)
    pad = np.abs(pts[r <= PAD_CHECK_R, 2]).max()
    check("flat spawn pad", pad <= PAD_TOL,
          f"max |z| within {PAD_CHECK_R} m of spawn ({sx:.1f},{sy:.1f}) = {pad:.4f} m")
    print(f"[info] height range {H.min():.2f}..{H.max():.2f} m, size "
          f"{np.ptp(pts[:,0]):.1f} x {np.ptp(pts[:,1]):.1f} m")

    # ---- scenery ----
    def kids(path):
        q = stage.GetPrimAtPath(path)
        return list(q.GetChildren()) if q.IsValid() else []
    trees, rocks, fences = kids("/World/Scenery/Trees"), kids("/World/Scenery/Rocks"), kids("/World/Scenery/Fences")
    check("trees placed", len(trees) >= 15, f"{len(trees)}")
    check("rocks placed", len(rocks) >= 25, f"{len(rocks)}")
    check("fences few", 1 <= len(fences) <= 10, f"{len(fences)} (100 m world)")

    # NVIDIA tree visuals must stay collider-free; each tree's collider is its "Trunk" hull
    vis_cols = [q for t in trees for c in t.GetChildren() if c.GetName() == "Visual"
                for q in Usd.PrimRange(c, Usd.TraverseInstanceProxies())
                if q.HasAPI(UsdPhysics.CollisionAPI)]
    check("tree visuals collider-free", not vis_cols, f"{len(vis_cols)} with colliders")
    no_trunk = [str(t.GetPath()) for t in trees
                if not t.GetChild("Trunk").HasAPI(UsdPhysics.CollisionAPI)]
    check("every tree has a collider", not no_trunk, f"missing: {no_trunk[:5]}")
    rock_nocol = [str(r.GetPath()) for r in rocks
                  if not any(q.HasAPI(UsdPhysics.CollisionAPI) for q in Usd.PrimRange(r))]
    check("every rock has a collider", not rock_nocol, f"missing: {rock_nocol[:5]}")

    bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    grounded = ([c for t in trees for c in t.GetChildren() if c.GetName() == "Trunk"] + rocks
                + [c for f in fences for c in f.GetChildren() if c.GetName().startswith("Post")])
    colliders = [q for q in stage.Traverse()
                 if q.HasAPI(UsdPhysics.CollisionAPI) and str(q.GetPath()).startswith("/World/Scenery")]
    floating, not_up, out, min_clear = [], [], [], 1e9
    for q in grounded:
        b = bbc.ComputeWorldBound(q).ComputeAlignedRange()
        lo, hi = b.GetMin(), b.GetMax()
        cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
        # bottom must be below the ground at centre and at the 4 edge midpoints (no gap)
        probes = [(cx, cy), (lo[0], cy), (hi[0], cy), (cx, lo[1]), (cx, hi[1])]
        if lo[2] > min(terrain_h(x, y) for x, y in probes):
            floating.append(str(q.GetPath()))
        if hi[2] < terrain_h(cx, cy) + 0.1:
            not_up.append(str(q.GetPath()))
    for q in colliders:
        b = bbc.ComputeWorldBound(q).ComputeAlignedRange()
        lo, hi = b.GetMin(), b.GetMax()
        if min(lo[0], lo[1]) < -size / 2 or max(hi[0], hi[1]) > size / 2:
            out.append(str(q.GetPath()))
        dx = max(lo[0] - sx, 0, sx - hi[0])
        dy = max(lo[1] - sy, 0, sy - hi[1])
        min_clear = min(min_clear, float(np.hypot(dx, dy)))
    check("objects touch ground", not floating, f"{len(grounded)} checked, floating: {floating[:5]}")
    check("objects stick out", not not_up, f"buried: {not_up[:5]}")
    check("inside terrain", not out, f"{len(colliders)} colliders, outside: {out[:5]}")
    check("spawn area clear", min_clear >= clear_r - 1.0,
          f"nearest collider {min_clear:.2f} m from spawn (need >= {clear_r - 1.0:.1f})")

    # Obstacle field: every gap fits the robot, and a robot-sized route exists from spawn to goal.
    # Footprints are the 2-D convex hulls of each collider (mesh vertices exact, primitives by box).
    gp = stage.GetPrimAtPath("/World/GoalPoint")
    check("goal point", gp.IsValid(), "/World/GoalPoint")
    gt = UsdGeom.Xformable(gp).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    gx, gy = gt[0], gt[1]

    def cross2(a, b):  # z of the 2-D cross product (np.cross on 2-D vectors is deprecated in NumPy 2)
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    def hull(P):  # monotone chain, counter-clockwise
        P = np.unique(np.round(P, 4), axis=0)
        if len(P) < 3:
            return P
        def half(pts):
            h = []
            for p in pts:
                while len(h) >= 2 and cross2(h[-1] - h[-2], p - h[-2]) <= 0:
                    h.pop()
                h.append(p)
            return h
        return np.array(half(P)[:-1] + half(P[::-1])[:-1])

    shapes = []  # (object path, hull)
    for q in colliders:
        if q.IsA(UsdGeom.Mesh):
            P = np.array(UsdGeom.Mesh(q).GetPointsAttr().Get(), float)
            M = np.array(UsdGeom.Xformable(q).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            xy = (np.c_[P, np.ones(len(P))] @ M)[:, :2]
        else:
            b = bbc.ComputeWorldBound(q).ComputeAlignedRange()
            lo, hi = b.GetMin(), b.GetMax()
            xy = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
        shapes.append(("/".join(str(q.GetPath()).split("/")[:5]), hull(xy)))

    def pt_seg(P, A, B):  # distance from points P (N,2) to segments A->B (M,2): (N,M)
        AB = B - A
        t = np.clip(((P[:, None] - A[None]) * AB[None]).sum(-1) / np.maximum((AB * AB).sum(-1), 1e-12), 0, 1)
        return np.linalg.norm(P[:, None] - (A[None] + t[..., None] * AB[None]), axis=-1)

    def poly_dist(H1, H2):  # convex polygons; 0 if one has a vertex inside the other
        def inside(P, H):
            e = np.roll(H, -1, 0) - H
            return (cross2(e[None], P[:, None] - H[None]) >= 0).all(1)
        if inside(H1, H2).any() or inside(H2, H1).any():
            return 0.0
        return min(pt_seg(H1, H2, np.roll(H2, -1, 0)).min(), pt_seg(H2, H1, np.roll(H1, -1, 0)).min())

    MIN_GAP = 2.0  # m: Husky A300 width 0.70 m + Nav2 inflation 0.65 m each side
    ctr = np.array([h.mean(0) for _, h in shapes])
    rad = np.array([np.linalg.norm(h - h.mean(0), axis=1).max() for _, h in shapes])
    gap, gap_pair = 1e9, None
    for i in range(len(shapes)):
        near = np.where(np.linalg.norm(ctr - ctr[i], axis=1) < rad + rad[i] + MIN_GAP + 1.0)[0]
        for j in near[near > i]:
            if shapes[i][0] == shapes[j][0]:
                continue  # parts of the same object (fence posts)
            d = poly_dist(shapes[i][1], shapes[j][1])
            if d < gap:
                gap, gap_pair = d, (shapes[i][0], shapes[j][0])
    check("gaps fit the robot", gap >= MIN_GAP,
          f"{len(set(s[0] for s in shapes))} obstacles, narrowest gap {gap:.2f} m (need {MIN_GAP}): {gap_pair}")

    # Reachability: 0.2 m grid; a cell is blocked if the robot circle (0.6 m: half the A300 diagonal)
    # around it touches a footprint. 8-connected search from spawn to goal.
    RES, R_ROBOT, R_DRIVE = 0.2, 0.6, 1.0  # R_DRIVE: extra margin for the scripted drive route
    ng = int(size / RES)
    cs = (np.arange(ng) + 0.5) * RES - size / 2
    from collections import deque
    cell = lambda x, y: (int((y + size / 2) / RES), int((x + size / 2) / RES))

    def grid_route(r):  # -> (cells spawn->goal, [] if none; blocked grid)
        blocked = np.zeros((ng, ng), bool)
        for _, h in shapes:
            lo, hi = h.min(0) - r, h.max(0) + r
            i0, i1 = np.searchsorted(cs, lo[0]), np.searchsorted(cs, hi[0])
            j0, j1 = np.searchsorted(cs, lo[1]), np.searchsorted(cs, hi[1])
            X, Y = np.meshgrid(cs[i0:i1], cs[j0:j1])
            P = np.c_[X.ravel(), Y.ravel()]
            e = np.roll(h, -1, 0) - h
            ins = (cross2(e[None], P[:, None] - h[None]) >= 0).all(1)
            d = pt_seg(P, h, np.roll(h, -1, 0)).min(1)
            blocked[j0:j1, i0:i1] |= ((d < r) | ins).reshape(X.shape)
        blocked[[0, -1], :] = blocked[:, [0, -1]] = True  # terrain edge
        s0, g0 = cell(sx, sy), cell(gx, gy)
        prev = {s0: None}
        dq = deque([s0])
        while dq and g0 not in prev:
            c = dq.popleft()
            for dj in (-1, 0, 1):
                for di in (-1, 0, 1):
                    n2 = (c[0] + dj, c[1] + di)
                    if n2 not in prev and not blocked[n2]:
                        prev[n2] = c
                        dq.append(n2)
        route = []
        c = g0 if g0 in prev else None
        while c is not None:
            route.append(c)
            c = prev[c]
        return route[::-1], blocked

    route, blocked = grid_route(R_ROBOT)
    check("robot-sized route spawn -> goal", bool(route),
          f"{np.linalg.norm(np.diff(np.array(route), axis=0), axis=1).sum() * RES if route else 0:.0f} m grid route ({math.dist((sx, sy), (gx, gy)):.0f} m straight), "
          f"{blocked.mean() * 100:.1f}% of the area blocked for the robot centre")
    # Route for the scripted drive (run_sim.py --drive): 1.0 m from every footprint, world x,y in metres
    drive, _ = grid_route(R_DRIVE)
    check("drive route (1.0 m margin) spawn -> goal", bool(drive), f"{len(drive)} cells")
    if drive:
        import json
        xy = [[round(float(cs[i]), 2), round(float(cs[j]), 2)] for j, i in drive]
        out_json = Path(__file__).resolve().parent.parent / "worlds" / "drive_route.json"
        out_json.write_text(json.dumps({"res": RES, "margin": R_DRIVE, "xy": xy}))
        print(f"[info] drive route saved: {out_json}")
    # Obstacle footprints (convex hulls, world x,y m): ground truth for the /scan and Nav2 clearance checks
    import json
    obs_json = Path(__file__).resolve().parent.parent / "worlds" / "obstacles.json"
    obs_json.write_text(json.dumps({"spawn": [sx, sy], "goal": [gx, gy], "size": size,
                                    "hulls": [{"name": str(nm).split("/")[-1], "xy": np.round(h, 3).tolist()}
                                              for nm, h in shapes]}))
    print(f"[info] obstacle footprints saved: {obs_json} ({len(shapes)})")
    try:  # top-down map for a visual check: obstacles black, robot-blocked grey, route red
        from PIL import Image
        img = np.full((ng, ng, 3), 255, np.uint8)
        img[blocked] = 190
        for _, h in shapes:
            lo, hi = h.min(0), h.max(0)
            img[cell(*lo)[0]:cell(*hi)[0] + 1, cell(*lo)[1]:cell(*hi)[1] + 1] = 0
        for c in route:
            img[c] = (220, 0, 0)
        out_png = Path(__file__).resolve().parent.parent / "renders" / "obstacle_map.png"
        Image.fromarray(img[::-1]).save(out_png)
        print(f"[info] map saved: {out_png}")
    except ImportError:
        print("[info] PIL missing, no map image")

    # ROS 2 graph saved in the world (File > Open + Play publishes the OAK-D topics)
    def node_types(path):
        g = stage.GetPrimAtPath(path)
        return sorted(str(c.GetAttribute("node:type").Get()) for c in g.GetChildren()) if g.IsValid() else []
    types = node_types("/World/ROS2")
    need = {"isaacsim.ros2.bridge.ROS2CameraHelper", "isaacsim.ros2.bridge.ROS2CameraInfoHelper",
            "isaacsim.core.nodes.IsaacCreateRenderProduct",
            "isaacsim.ros2.bridge.ROS2RtxLidarHelper", "isaacsim.ros2.bridge.ROS2SubscribeJointState",
            "isaacsim.core.nodes.IsaacArticulationController", "isaacsim.ros2.bridge.ROS2PublishJointState"}
    check("ROS 2 graph baked in", need <= set(types), f"{len(types)} nodes: {types}")
    imu_types = node_types("/World/ROS2_IMU")
    need = {"isaacsim.core.nodes.OnPhysicsStep", "isaacsim.sensors.physics.IsaacReadIMU",
            "isaacsim.ros2.bridge.ROS2PublishImu", "isaacsim.ros2.bridge.ROS2PublishClock"}
    check("IMU graph baked in", need <= set(imu_types), f"{imu_types}")

    # LiDAR + IMU (Livox MID-360 stand-in) and the physics rate the IMU runs at
    sensors = {q.GetName(): q for q in Usd.PrimRange(stage.GetPrimAtPath("/World/Husky"), Usd.TraverseInstanceProxies())
               if q.GetName() in ("Mid360", "Imu", "PlatformImu")}
    lid, imu = sensors.get("Mid360"), sensors.get("Imu")
    check("LiDAR on livox_frame", lid is not None and lid.GetTypeName() == "OmniLidar"
          and lid.GetParent().GetName() == "livox_frame",
          f"{lid.GetPath() if lid else None} type {lid.GetTypeName() if lid else None}")
    check("IMU on livox_imu_link", imu is not None and imu.GetTypeName() == "IsaacImuSensor"
          and imu.GetParent().GetName() == "livox_imu_link",
          f"{imu.GetPath() if imu else None} type {imu.GetTypeName() if imu else None}")
    chase = next((q for q in Usd.PrimRange(stage.GetPrimAtPath("/World/Husky"), Usd.TraverseInstanceProxies())
                  if q.GetName() == "ChaseCam"), None)
    check("ChaseCam on the robot", chase is not None and chase.GetTypeName() == "Camera"
          and chase.GetParent().GetName() == "chassis_link", f"{chase.GetPath() if chase else None}")
    pimu = sensors.get("PlatformImu")
    check("platform IMU on imu_link", pimu is not None and pimu.GetTypeName() == "IsaacImuSensor"
          and pimu.GetParent().GetName() == "imu_link", f"{pimu.GetPath() if pimu else None}")

    def rigid_ancestor(prim):  # an Isaac IMU reads nothing without one
        while prim and not prim.IsPseudoRoot():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                return prim.GetName()
            prim = prim.GetParent()
        return None
    for name, q in (("Imu", imu), ("PlatformImu", pimu)):
        body = rigid_ancestor(q) if q is not None else None
        check(f"{name} under a rigid body", body is not None, f"nearest rigid body: {body}")
    hz = stage.GetPrimAtPath("/World/PhysicsScene").GetAttribute("physxScene:timeStepsPerSecond").Get()
    check("physics 240 Hz", hz == 240, f"timeStepsPerSecond {hz}")
    ps = stage.GetPrimAtPath("/World/PhysicsScene")
    gpu, bp = ps.GetAttribute("physxScene:enableGPUDynamics").Get(), ps.GetAttribute("physxScene:broadphaseType").Get()
    check("physics on the CPU", gpu is False and bp == "MBP", f"enableGPUDynamics {gpu}, broadphase {bp}")

    # Model D calibration (model_d/config_used.py): camera intrinsics and LiDAR -> camera transform
    named = {q.GetName(): q for q in Usd.PrimRange(stage.GetPrimAtPath("/World/Husky"),
                                                   Usd.TraverseInstanceProxies())
             if q.GetName() in ("oak_rgb_camera_optical_frame", "oak_rgb_camera_frame", "livox_frame",
                                "livox_imu_link", "OakRGB", "base_link")}
    cam = named.get("OakRGB")
    if cam is not None:
        c = UsdGeom.Camera(cam)
        w, h = cam.GetCustomDataByKey("oak:resolution")
        fx = c.GetFocalLengthAttr().Get() * w / c.GetHorizontalApertureAttr().Get()
        fy = c.GetFocalLengthAttr().Get() * h / c.GetVerticalApertureAttr().Get()
        fx_ref = 456.86865 * w / 768
        check("OAK matches model D intrinsics", (w, h) == (1280, 800) and abs(fx - fx_ref) < 0.5
              and abs(fy - fx_ref) < 1.0, f"{w}x{h}, fx {fx:.2f} fy {fy:.2f} (CAM_K scaled: {fx_ref:.2f})")
    else:
        check("OAK matches model D intrinsics", False, "OakRGB camera missing")
    # Sensors at the real robot's (report's) poses, decision 2026-12-14 (scripts/sim_sensors.py REAL_*)
    from sim_sensors import (BASE_LINK_HEIGHT, LIVOX_IMU_OFFSET, REAL_BASE_HEIGHT, REAL_CAM_XYZ,
                             REAL_LIVOX_XYZ)

    def world(p):  # USD row-vector matrix -> 4x4 column-vector numpy
        return np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    want = {"oak_rgb_camera_frame": REAL_CAM_XYZ, "livox_frame": REAL_LIVOX_XYZ,
            "livox_imu_link": tuple(np.add(REAL_LIVOX_XYZ, LIVOX_IMU_OFFSET))}
    if set(want) | {"base_link", "oak_rgb_camera_optical_frame"} <= set(named):
        base = np.linalg.inv(world(named["base_link"]))
        for link, real in want.items():
            p = (base @ world(named[link]))[:3, 3]
            exp = np.array([real[0], real[1], real[2] + REAL_BASE_HEIGHT - BASE_LINK_HEIGHT])
            err = np.abs(p - exp).max()
            check(f"{link} at real URDF pose", err < 1e-3,
                  f"{np.round(p, 4)} in base_link, {exp[2] + BASE_LINK_HEIGHT:.3f} m above ground (error {err:.1e})")
        # fusion_node moves the LiDAR into model D's nominal mounting with this transform
        import yaml
        prm = yaml.safe_load((Path(__file__).resolve().parent.parent /
                              "ros_ws/src/husky_isaac_bridge/config/fusion_isaac.yaml").read_text())
        t_param = np.array(prm["aisens_fusion_node"]["ros__parameters"]["lidar_to_cam"], float).reshape(4, 4)
        t_lc = np.linalg.inv(world(named["oak_rgb_camera_optical_frame"])) @ world(named["livox_imu_link"])
        err = np.abs(t_lc - t_param).max()
        check("fusion_isaac.yaml lidar_to_cam = world", err < 1e-3, f"max element error {err:.1e}")
    else:
        check("sensor frames present", False, f"frames found: {sorted(named)}")

ok = all(results)
print("RESULT:", "ALL PASS" if ok else "FAILURES")
sys.stdout.flush()
# app.close() ends the process with code 0, so exit directly to keep the
# pass/fail code (read-only script, nothing to clean up)
os._exit(0 if ok else 1)
