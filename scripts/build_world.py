"""Build the Husky terrain world as a USD file, headless.

Run:  ~/isaacsim/python.sh scripts/build_world.py
Out:  worlds/terrain.usd
"""
import math
import os
import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})  # must start before any pxr/omni import

import numpy as np  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt  # noqa: E402
from scenery import SPAWN_CLEAR_R, add_scenery  # noqa: E402

# ---- design parameters (all terrain shape comes from here) ----
SIZE = 100.0         # m, square side (was 40; 2026-12-14 expanded for longer drives along the path)
RES = 0.25           # m, grid spacing
SEED = 7             # same seed -> same terrain
N_HILLS = 50         # 0.005 hills per m2 (40 m world: 0.0075): sparser, so overlaps stay under 15 deg
HILL_AMP = (0.3, 0.9)    # m, hill height range (1.0 gave one 15.1 deg overlap in the 100 m world)
HILL_SIGMA = (4.0, 7.0)  # m, hill width range
SPAWN_XY = (-44.0, -44.0)  # m, robot spawn near the (-x, -y) corner
GOAL_XY = (44.0, 44.0)     # m, far corner: navigation goal through the obstacle field (/World/GoalPoint)
SPAWN_YAW = 45.0     # deg, facing the terrain centre
PAD_FLAT_R = 4.0     # m, fully flat radius around SPAWN_XY (spawn pad)
PAD_BLEND_R = 12.0   # m, hills fully back by this radius

NV = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/NVIDIA"
GROUND_MDL = (f"{NV}/Materials/Base/Natural/Grass_Countryside.mdl", "Grass_Countryside")
SKY_HDR = f"{NV}/Assets/Skies/Clear/noon_grass_4k.hdr"
UV_TILE = 2.0        # m of ground per texture repeat
OUT = Path(__file__).resolve().parent.parent / "worlds" / "terrain.usd"
ROBOT_USD = Path(__file__).resolve().parent.parent / "robot" / "usd" / "a300" / "a300.usda"
LIDAR_USD = Path(__file__).resolve().parent.parent / "robot" / "sensors" / "Livox_Mid360_approx.usda"
PHYSICS_HZ = 240     # 4 physics steps per 60 Hz frame; IMU publishes every step (real MID-360 IMU: 200 Hz)
# OAK-D camera matched to model D's calibration: see sim_sensors.py
from sim_sensors import CAM_FX, CAM_H_APERTURE, CAM_RES  # noqa: E402
ROBOT_DROP = 0.03    # m, spawn the wheels this far above the ground, then let it settle


def heightfield():
    n = int(round(SIZE / RES)) + 1
    xs = np.linspace(-SIZE / 2, SIZE / 2, n)
    X, Y = np.meshgrid(xs, xs)  # X varies along columns (i), Y along rows (j)
    rng = np.random.default_rng(SEED)
    H = np.zeros_like(X)
    for _ in range(N_HILLS):
        cx, cy = rng.uniform(-SIZE / 2, SIZE / 2, 2)
        a = rng.uniform(*HILL_AMP)
        s = rng.uniform(*HILL_SIGMA)
        H += a * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * s * s))
    # flatten spawn pad: weight 0 inside PAD_FLAT_R, smoothstep to 1 at PAD_BLEND_R
    r = np.hypot(X - SPAWN_XY[0], Y - SPAWN_XY[1])
    t = np.clip((r - PAD_FLAT_R) / (PAD_BLEND_R - PAD_FLAT_R), 0, 1)
    H *= t * t * (3 - 2 * t)
    return X, Y, H, n


def make_height_at(H, n):
    """Bilinear terrain height at any (x, y) inside the grid (same surface as the mesh)."""
    def height_at(x, y):
        fi = np.clip((x + SIZE / 2) / RES, 0, n - 1 - 1e-9)
        fj = np.clip((y + SIZE / 2) / RES, 0, n - 1 - 1e-9)
        i, j = int(fi), int(fj)
        u, v = fi - i, fj - j
        return float((1 - u) * (1 - v) * H[j, i] + u * (1 - v) * H[j, i + 1]
                     + (1 - u) * v * H[j + 1, i] + u * v * H[j + 1, i + 1])
    return height_at


def add_terrain(stage, X, Y, H, n):
    mesh = UsdGeom.Mesh.Define(stage, "/World/Terrain")
    pts = np.stack([X.ravel(), Y.ravel(), H.ravel()], axis=1)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))

    # two CCW (seen from +Z) triangles per grid cell; vertex index = j*n + i
    j, i = np.mgrid[0 : n - 1, 0 : n - 1]
    v00 = (j * n + i).ravel()
    v10, v01, v11 = v00 + 1, v00 + n, v00 + n + 1
    tris = np.stack([v00, v10, v11, v00, v11, v01], axis=1).reshape(-1, 3)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tris), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tris.ravel().astype(np.int32)))

    # smooth vertex normals from the height gradient
    dHdy, dHdx = np.gradient(H, RES)
    nrm = np.stack([-dHdx.ravel(), -dHdy.ravel(), np.ones(H.size)], axis=1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(nrm.astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    # texture coordinates: planar from x, y so ground textures tile evenly
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                  UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy((pts[:, :2] / UV_TILE).astype(np.float32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([Gf.Vec3f(*pts.min(0)), Gf.Vec3f(*pts.max(0))])

    # static triangle-mesh collider (exact surface, no convex approximation)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")

    # record design params on the prim so checks/tools can read them back
    prim = mesh.GetPrim()
    prim.SetCustomDataByKey("terrain:size", SIZE)
    prim.SetCustomDataByKey("terrain:res", RES)
    prim.SetCustomDataByKey("terrain:n", n)
    prim.SetCustomDataByKey("terrain:seed", SEED)
    return mesh


def add_materials(stage, mesh):
    # look: NVIDIA MDL ground material (RTX), with a plain preview surface as fallback
    mat = UsdShade.Material.Define(stage, "/World/Looks/Ground")
    mdl = UsdShade.Shader.Define(stage, "/World/Looks/Ground/MDL")
    mdl.SetSourceAsset(Sdf.AssetPath(GROUND_MDL[0]), "mdl")
    mdl.SetSourceAssetSubIdentifier(GROUND_MDL[1], "mdl")
    mdl.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for out in ("surface", "displacement", "volume"):
        getattr(mat, f"Create{out.capitalize()}Output")("mdl").ConnectToSource(mdl.ConnectableAPI(), "out")
    sh = UsdShade.Shader.Define(stage, "/World/Looks/Ground/Preview")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.30, 0.33, 0.18))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    # physics: friction for wheel grip (starting value, tune in later phases)
    pmat = UsdShade.Material.Define(stage, "/World/Looks/GroundPhysics")
    pm = UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())
    pm.CreateStaticFrictionAttr(0.9)
    pm.CreateDynamicFrictionAttr(0.8)
    pm.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(
        pmat, UsdShade.Tokens.weakerThanDescendants, "physics"
    )


def add_robot(stage):
    """Reference the imported Husky A300 at the spawn point, PhysX physics variant."""
    if not ROBOT_USD.exists():
        raise FileNotFoundError(f"{ROBOT_USD} missing: run scripts/import_robot.py first")
    # lowest point of the robot in its own frame, so the wheels start just above the ground
    rstage = Usd.Stage.Open(str(ROBOT_USD))
    zmin = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]) \
        .ComputeWorldBound(rstage.GetDefaultPrim()).ComputeAlignedRange().GetMin()[2]
    robot = UsdGeom.Xform.Define(stage, "/World/Husky")
    robot.GetPrim().GetReferences().AddReference(os.path.relpath(ROBOT_USD, OUT.parent))
    robot.GetPrim().GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
    robot.AddTranslateOp().Set(Gf.Vec3d(SPAWN_XY[0], SPAWN_XY[1], -zmin + ROBOT_DROP))
    robot.AddRotateZOp().Set(SPAWN_YAW)
    add_oak_camera(stage)
    add_chase_camera(stage)
    add_lidar_imu(stage)


def robot_link(stage, name):
    """Editable prim of a robot link (fixed links are Xforms under the chassis rigid body)."""
    prim = next((q for q in Usd.PrimRange(stage.GetPrimAtPath("/World/Husky"), Usd.TraverseInstanceProxies())
                 if q.GetName() == name), None)
    if prim is None or prim.IsInstanceProxy():
        raise RuntimeError(f"{name} not found (or not editable) in the robot")
    return prim


def add_lidar_imu(stage):
    """Livox MID-360 stand-in (RTX lidar profile from make_mid360.py) at livox_frame and an IMU at
    livox_imu_link (FAST-LIO's body frame), both moving with the chassis."""
    lidar = stage.DefinePrim(robot_link(stage, "livox_frame").GetPath().AppendChild("Mid360"))
    lidar.GetReferences().AddReference(os.path.relpath(LIDAR_USD, OUT.parent))
    import isaacsim.core.experimental.utils.app as app_utils
    app_utils.enable_extension("isaacsim.sensors.experimental.physics")
    app.update()
    import omni.isaac.IsaacSensorSchema as IsaacSensorSchema
    # Livox IMU (FAST-LIO) and the platform IMU at imu_link (the EKF's imu/data, as on the real Husky)
    for link, name in (("livox_imu_link", "Imu"), ("imu_link", "PlatformImu")):
        imu = IsaacSensorSchema.IsaacImuSensor.Define(stage, robot_link(stage, link).GetPath().AppendChild(name))
        for attr in (imu.CreateLinearAccelerationFilterWidthAttr(), imu.CreateAngularVelocityFilterWidthAttr(),
                     imu.CreateOrientationFilterWidthAttr()):
            attr.Set(1)  # no smoothing: raw readings, as a real IMU driver delivers


def add_oak_camera(stage):
    """USD camera on the OAK-D's optical frame (z forward, x right, y down), moving with the robot."""
    frame = next((q for q in Usd.PrimRange(stage.GetPrimAtPath("/World/Husky"),
                                           Usd.TraverseInstanceProxies())
                  if q.GetName() == "oak_rgb_camera_optical_frame"), None)
    if frame is None or frame.IsInstanceProxy():
        raise RuntimeError("oak_rgb_camera_optical_frame not found (or not editable) in the robot")
    cam = UsdGeom.Camera.Define(stage, frame.GetPath().AppendChild("OakRGB"))
    cam.AddRotateXOp().Set(180.0)  # USD camera looks down -Z with +Y up; optical frame is +Z fwd, +Y down
    cam.CreateHorizontalApertureAttr(CAM_H_APERTURE)
    cam.CreateVerticalApertureAttr(CAM_H_APERTURE * CAM_RES[1] / CAM_RES[0])  # square pixels
    cam.CreateFocalLengthAttr(CAM_FX * CAM_H_APERTURE / CAM_RES[0])
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.2, 1000.0))  # near 0.2 m as Gazebo
    cam.GetPrim().SetCustomDataByKey("oak:resolution", Gf.Vec2i(*CAM_RES))


def add_chase_camera(stage, back=4.0, up=2.2, pitch_deg=20.0):
    """Viewport-only 'ChaseCam' riding on chassis_link: `back` m behind, `up` m above, pitched down. Pick it in the
    viewport's camera menu to follow the robot. No render product uses it, so it costs nothing unless viewed."""
    import math
    cam = UsdGeom.Camera.Define(stage, robot_link(stage, "chassis_link").GetPath().AppendChild("ChaseCam"))
    p = math.radians(pitch_deg)
    fwd = Gf.Vec3d(math.cos(p), 0.0, -math.sin(p))          # view direction in chassis_link (x forward, z up)
    upv = Gf.Vec3d(math.sin(p), 0.0, math.cos(p))
    z_cam, y_cam = -fwd, upv                                 # USD camera looks down -Z with +Y up
    x_cam = Gf.Cross(y_cam, z_cam)
    m = Gf.Matrix4d(x_cam[0], x_cam[1], x_cam[2], 0, y_cam[0], y_cam[1], y_cam[2], 0,
                    z_cam[0], z_cam[1], z_cam[2], 0, -back, 0.0, up, 1)  # USD row-vector convention
    cam.AddTransformOp().Set(m)
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000.0))


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(OUT))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    # long timeline (as Isaac's default stage): with end time 0 the clock wraps every frame
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(1_000_000)
    stage.SetTimeCodesPerSecond(60)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    physx = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physx.CreateTimeStepsPerSecondAttr(PHYSICS_HZ)
    # CPU PhysX: the schema default (GPU dynamics + GPU broadphase) pays off for many robots; for one it only
    # competed with rendering. Full stack 0.39x -> 1.24x real time, odometry/spin checks unchanged (2026-12-14)
    physx.CreateEnableGPUDynamicsAttr(False)
    physx.CreateBroadphaseTypeAttr("MBP")

    X, Y, H, n = heightfield()
    mesh = add_terrain(stage, X, Y, H, n)
    add_materials(stage, mesh)

    counts = add_scenery(stage, np.random.default_rng(SEED + 1), SIZE, SPAWN_XY, make_height_at(H, n), GOAL_XY)

    spawn = UsdGeom.Xform.Define(stage, "/World/SpawnPoint")
    spawn.AddTranslateOp().Set(Gf.Vec3d(SPAWN_XY[0], SPAWN_XY[1], 0.0))
    spawn.AddRotateZOp().Set(SPAWN_YAW)
    spawn.GetPrim().SetCustomDataByKey("spawn:clear_r", SPAWN_CLEAR_R)
    goal = UsdGeom.Xform.Define(stage, "/World/GoalPoint")
    goal.AddTranslateOp().Set(Gf.Vec3d(GOAL_XY[0], GOAL_XY[1], 0.0))
    goal.GetPrim().SetCustomDataByKey("goal:clear_r", SPAWN_CLEAR_R)
    add_robot(stage)

    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(1500)  # was 3000 with a plain grey dome: renders were washed out
    sun.CreateAngleAttr(0.53)       # sun's angular size: crisp but soft-edged shadows
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-45, 30, 0))
    sky = UsdLux.DomeLight.Define(stage, "/World/Sky")  # HDR sky: real sky colour + ambient light
    sky.CreateIntensityAttr(1000)
    sky.CreateTextureFileAttr(SKY_HDR)
    sky.CreateTextureFormatAttr(UsdLux.Tokens.latlong)

    stage.GetRootLayer().Save()
    print(f"[build] wrote {OUT}  grid {n}x{n}  height {H.min():.2f}..{H.max():.2f} m  {counts}")


def bake_ros_graph():
    """Re-open the saved world in Kit, add the ROS 2 graph and save it into the file,
    so File > Open + Play publishes the OAK-D topics without any script."""
    import isaacsim.core.experimental.utils.app as app_utils
    import omni.usd
    from ros_graph import GRAPH_PATH, create_ros_graph

    for ext in ("isaacsim.ros2.bridge", "isaacsim.sensors.rtx.nodes", "isaacsim.sensors.physics.nodes"):
        app_utils.enable_extension(ext)
    app.update()
    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(OUT)):
        raise RuntimeError(f"could not open {OUT} in Kit")
    app.update()
    cam, res = create_ros_graph(ctx.get_stage())
    app.update()
    if not ctx.save_stage():
        raise RuntimeError("saving the world with the ROS 2 graph failed")
    print(f"[build] baked ROS 2 graph {GRAPH_PATH} (camera {cam}, {res[0]}x{res[1]}) into {OUT.name}")


try:
    main()
    bake_ros_graph()
    code = 0
except Exception:
    import traceback
    traceback.print_exc()
    code = 1
sys.stdout.flush()
# app.close() would end the process with exit code 0 even on failure
os._exit(code)
