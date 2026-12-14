"""Scenery placed on the terrain surface: NVIDIA vegetation assets (trees, rocks) and wood fences.

Imported by build_world.py after SimulationApp has started (needs pxr).
Trees and rocks reference NVIDIA's Isaac Sim 6.2 asset library (cm units, Z up, no colliders):
trees get a convex-hull collider built from their own geometry near the ground, rocks get
convex-hull colliders on their meshes. Fences are built from boxes.
"""
import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull

# ---- scenery parameters ----
N_TREES = 90             # 100 m world (2026-12-14): an obstacle field to navigate through
N_ROCKS = 140
N_FENCES = 10
EDGE_MARGIN = 1.5        # m, keep objects this far inside the terrain edge
SPAWN_CLEAR_R = 6.0      # m, nothing placed within this radius of the spawn point
GAP = 2.5                # m, min free space between any two objects' footprints: the robot (0.7 m wide)
                         # plus Nav2 inflation (0.65 m each side) fits through every gap
FENCE_SECTION = 2.0      # m, post spacing
FENCE_SECTIONS = (3, 5)  # sections per fence
POST_H = 1.0             # m above ground
SINK = 0.3               # m, how far posts/trunks go into the ground

VEG = ("https://omniverse-content-production.s3-us-west-2.amazonaws.com"
       "/Assets/Isaac/6.2/NVIDIA/Assets/Vegetation")
# species: (asset, weight, scale range). Native heights: fir 6.0 m, ash 8.4 m, oak 12.4 m,
# juniper 2.5 m, white pine 2.0 m. Sycamore/Black Oak (20 m) left out as too large.
TREES = [
    ("Trees/Douglas_Fir.usd", 4, (0.9, 1.3)),
    ("Trees/Red_Ash.usd", 3, (0.8, 1.1)),
    ("Trees/Scarlet_Oak.usd", 2, (0.6, 0.8)),
    ("Trees/Chinese_Juniper.usd", 2, (0.8, 1.2)),
    ("Trees/White_Pine.usd", 2, (0.9, 1.3)),
]
TREE_SPACING_Z = 0.8     # m, tree spacing (layout) uses the hull of the geometry below this height
TREE_COLLIDER_Z = 0.3    # m, tree collider = convex hull of the geometry below this height (trunk + root flare).
                         # Was 0.8: that hull filled the gaps between low branches with an invisible solid wall the
                         # sensors could not see, and Nav2 drove the robot into it twice (2026-12-14). Branches
                         # above stay visual only; the LiDAR and depth camera still see and mark them.
TREE_COLLIDER_TOP = 1.2  # m, that trunk cross-section is extruded up to here: a 0.3 m-tall hull ended up under the
                         # ground on the uphill side of sloped trees (check_world "objects stick out")
ROCKS = [f"Rocks/rock_small_{i:02d}.usda" for i in range(1, 16)]
ROCK_SIZE = (0.5, 1.8)   # m, longest horizontal side after scaling


def asset_points(url, skip_instancers=False):
    """All mesh points of an asset in metres (asset frame), for colliders and sizing.

    skip_instancers drops meshes under a UsdGeom.PointInstancer. Those are prototypes (the NVIDIA trees'
    leaf branches): the renderer copies them up into the crown, but read as plain meshes they sit at their
    own origin, often at ground level metres from the trunk. A collider built from them is an invisible
    wall no sensor sees (Tree_27 contact, 2026-12-14)."""
    st = Usd.Stage.Open(url)
    mpu = UsdGeom.GetStageMetersPerUnit(st)
    inst = [p.GetPath() for p in st.Traverse(Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.PointInstancer)]
    pts = []
    for p in st.Traverse(Usd.TraverseInstanceProxies()):
        if skip_instancers and any(p.GetPath().HasPrefix(i) for i in inst):
            continue
        if p.IsA(UsdGeom.Mesh):
            P = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
            if len(P):
                M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
                pts.append((np.c_[P, np.ones(len(P))] @ M)[:, :3])
    return np.vstack(pts) * mpu, mpu


class Placer:
    """Rejection sampler: random (x, y) honoring edge, spawn and spacing rules."""

    def __init__(self, rng, size, spawn_xy, goal_xy=None):
        self.rng, self.half, self.spawn = rng, size / 2, np.array(spawn_xy)
        self.goal = None if goal_xy is None else np.array(goal_xy)
        self.taken = []  # (x, y, footprint radius)

    def ok(self, x, y, r):
        lim = self.half - EDGE_MARGIN - r
        if abs(x) > lim or abs(y) > lim:
            return False
        if math.dist((x, y), self.spawn) < SPAWN_CLEAR_R + r:
            return False
        if self.goal is not None and math.dist((x, y), self.goal) < SPAWN_CLEAR_R + r:
            return False
        return all(math.dist((x, y), (tx, ty)) >= r + tr + GAP for tx, ty, tr in self.taken)

    def sample(self, r, tries=500):
        for _ in range(tries):
            x, y = self.rng.uniform(-self.half, self.half, 2)
            if self.ok(x, y, r):
                self.taken.append((x, y, r))
                return x, y
        return None


def make_material(stage, name, rgb, rough=0.9):
    mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    sh = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def box(stage, path, center, x_axis, dims, mat):
    """Unit cube scaled to dims, local x along x_axis (y kept horizontal), static collider."""
    xa = np.asarray(x_axis, float)
    xa /= np.linalg.norm(xa)
    ya = np.cross([0, 0, 1], xa)
    ya /= np.linalg.norm(ya)
    za = np.cross(xa, ya)
    m = Gf.Matrix4d(*(xa * dims[0]), 0, *(ya * dims[1]), 0, *(za * dims[2]), 0, *center, 1)
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTransformOp().Set(m)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    bind(cube.GetPrim(), mat)
    return cube


def ground_min(height_at, x, y, r):
    """Lowest terrain height under a footprint of radius r (centre + 8 rim points)."""
    pts = [(x, y)] + [(x + r * math.cos(a), y + r * math.sin(a))
                      for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
    return min(height_at(px, py) for px, py in pts)


def tree_collider_points(pts, z_max=None):
    """Convex-hull points of a tree's geometry below z_max (TREE_COLLIDER_Z), extended SINK below ground."""
    low = pts[pts[:, 2] < (TREE_COLLIDER_Z if z_max is None else z_max)]
    hull = low[ConvexHull(low).vertices]
    below = hull.copy()
    below[:, 2] = -SINK
    if z_max is not None:  # layout hull: as before
        return np.vstack([hull, below])
    top = hull.copy()
    top[:, 2] = TREE_COLLIDER_TOP  # vertical prism of the trunk's cross-section
    return np.vstack([hull, below, top])


def add_hull_mesh(stage, path, pts):
    """Invisible static convex-hull collider from a point set."""
    h = ConvexHull(pts)
    used = np.unique(h.simplices)
    remap = {o: n for n, o in enumerate(used)}
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts[used].astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(h.simplices), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(
        [remap[v] for t in h.simplices for v in t]))
    mesh.CreateExtentAttr([Gf.Vec3f(*pts.min(0)), Gf.Vec3f(*pts.max(0))])
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    return mesh


def add_trees(stage, placer, rng, height_at, mats):
    UsdGeom.Scope.Define(stage, "/World/Scenery/Trees")
    species = []
    for rel, w, sc in TREES:
        pts, mpu = asset_points(f"{VEG}/{rel}")
        col = tree_collider_points(asset_points(f"{VEG}/{rel}", skip_instancers=True)[0])
        spacing = tree_collider_points(pts, TREE_SPACING_Z)  # with the prototypes: keeps the world layout as it was
        r = float(np.hypot(spacing[:, 0], spacing[:, 1]).max())  # layout reach (unchanged world layout)
        species.append((rel, w, sc, mpu, col, r))
    weights = np.array([sp[1] for sp in species], float)
    count = 0
    for k in range(N_TREES):
        rel, _, sc, mpu, col, r0 = species[rng.choice(len(species), p=weights / weights.sum())]
        s = rng.uniform(*sc)
        xy = placer.sample(r=max(r0 * s, 0.5))
        if xy is None:
            continue
        x, y = xy
        g = ground_min(height_at, x, y, max(r0 * s, 0.2))
        root = UsdGeom.Xform.Define(stage, f"/World/Scenery/Trees/Tree_{k:02d}")
        root.AddTranslateOp().Set(Gf.Vec3d(x, y, g))
        root.AddRotateZOp().Set(float(rng.uniform(0, 360)))
        root.AddScaleOp().Set(Gf.Vec3f(s, s, s))
        root.GetPrim().SetCustomDataByKey("asset", rel)
        vis = UsdGeom.Xform.Define(stage, root.GetPath().AppendChild("Visual"))
        vis.AddScaleOp().Set(Gf.Vec3f(mpu, mpu, mpu))  # asset units (cm) -> m
        vis.GetPrim().GetReferences().AddReference(f"{VEG}/{rel}")
        vis.GetPrim().SetInstanceable(True)  # one shared copy per species in memory
        add_hull_mesh(stage, root.GetPath().AppendChild("Trunk"), col)
        count += 1
    return count


def rock_mesh(rng, half):
    """Faceted convex rock: hull of noisy points on an ellipsoid. Returns pts, tris."""
    axes = half * np.array([1.0, rng.uniform(0.6, 1.0), rng.uniform(0.4, 0.7)])
    d = rng.normal(size=(40, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    p = d * axes * rng.uniform(0.85, 1.0, (40, 1))
    hull = ConvexHull(p)
    used = np.unique(hull.simplices)
    remap = {old: new for new, old in enumerate(used)}
    pts = p[used]
    tris = np.array([[remap[v] for v in s] for s in hull.simplices])
    c = pts.mean(0)
    for t in tris:  # make every face wind outward
        a, b, cc = pts[t]
        if np.dot(np.cross(b - a, cc - a), a - c) < 0:
            t[[1, 2]] = t[[2, 1]]
    return pts, tris


def add_rocks(stage, placer, rng, height_at, mats):
    UsdGeom.Scope.Define(stage, "/World/Scenery/Rocks")
    shapes = {}
    count = 0
    for k in range(N_ROCKS):
        rel = ROCKS[int(rng.integers(len(ROCKS)))]
        if rel not in shapes:
            pts, mpu = asset_points(f"{VEG}/{rel}")
            shapes[rel] = (pts, mpu)
        pts, mpu = shapes[rel]
        size = rng.uniform(*ROCK_SIZE)
        s = size / float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
        # footprint = furthest asset point from the origin in x/y: covers the random yaw and off-centre meshes
        reach = float(np.hypot(pts[:, 0], pts[:, 1]).max()) * s
        xy = placer.sample(r=reach)
        if xy is None:
            continue
        x, y = xy
        zmin, zmax = pts[:, 2].min() * s, pts[:, 2].max() * s
        g = ground_min(height_at, x, y, reach)
        root = UsdGeom.Xform.Define(stage, f"/World/Scenery/Rocks/Rock_{k:02d}")
        root.AddTranslateOp().Set(Gf.Vec3d(x, y, g - zmin - 0.3 * (zmax - zmin)))  # bury 30%
        root.AddRotateZOp().Set(float(rng.uniform(0, 360)))
        root.AddScaleOp().Set(Gf.Vec3f(s, s, s))
        root.GetPrim().SetCustomDataByKey("asset", rel)
        vis = UsdGeom.Xform.Define(stage, root.GetPath().AppendChild("Visual"))
        vis.AddScaleOp().Set(Gf.Vec3f(mpu, mpu, mpu))
        vis.GetPrim().GetReferences().AddReference(f"{VEG}/{rel}")
        for q in Usd.PrimRange(vis.GetPrim()):  # convex-hull collider on the rock's own meshes
            if q.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(q)
                UsdPhysics.MeshCollisionAPI.Apply(q).CreateApproximationAttr("convexHull")
        count += 1
    return count


def add_fences(stage, placer, rng, height_at, mats):
    UsdGeom.Scope.Define(stage, "/World/Scenery/Fences")
    count = 0
    for k in range(N_FENCES):
        for _ in range(300):
            n_sec = int(rng.integers(FENCE_SECTIONS[0], FENCE_SECTIONS[1] + 1))
            x0, y0 = rng.uniform(-placer.half, placer.half, 2)
            yaw = rng.uniform(0, math.pi)
            dx, dy = math.cos(yaw), math.sin(yaw)
            posts = [(x0 + i * FENCE_SECTION * dx, y0 + i * FENCE_SECTION * dy) for i in range(n_sec + 1)]
            if all(placer.ok(px, py, 0.4) for px, py in posts):
                placer.taken += [(px, py, 0.4) for px, py in posts]
                break
        else:
            continue
        root = f"/World/Scenery/Fences/Fence_{k}"
        UsdGeom.Xform.Define(stage, root)
        gz = [height_at(px, py) for px, py in posts]
        for i, ((px, py), g) in enumerate(zip(posts, gz)):
            box(stage, f"{root}/Post_{i}", (px, py, g - SINK + (POST_H + SINK) / 2),
                (dx, dy, 0), (0.1, 0.1, POST_H + SINK), mats["wood"])
        for i in range(n_sec):  # two rails per section, following the ground
            for tag, hgt in (("lo", 0.4), ("hi", 0.85)):
                a = np.array([*posts[i], gz[i] + hgt])
                b = np.array([*posts[i + 1], gz[i + 1] + hgt])
                box(stage, f"{root}/Rail_{i}_{tag}", (a + b) / 2, b - a,
                    (np.linalg.norm(b - a), 0.04, 0.12), mats["wood"])
        count += 1
    return count


def add_scenery(stage, rng, size, spawn_xy, height_at, goal_xy=None):
    mats = {
        "wood": make_material(stage, "Wood", (0.45, 0.30, 0.16), 0.8),
    }
    UsdGeom.Scope.Define(stage, "/World/Scenery")
    placer = Placer(rng, size, spawn_xy, goal_xy)
    # fences first: they are long and hardest to fit
    nf = add_fences(stage, placer, rng, height_at, mats)
    nt = add_trees(stage, placer, rng, height_at, mats)
    nr = add_rocks(stage, placer, rng, height_at, mats)
    return {"trees": nt, "rocks": nr, "fences": nf}
