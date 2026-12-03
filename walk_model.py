#!/usr/bin/env python3
"""Free-walking Unitree G1 on procedural bumpy terrain, with piezo soles and a head LiDAR.

Built with MjSpec from the menagerie G1 (29 DoF):
  - free floating base; waist/arm/wrist joints removed, so the upper body is
    rigid at the zero pose -- the same body layout as Unitree's 12-DoF
    ``g1_12dof.xml`` that their pretrained walking policy was deployed on;
  - 12 leg actuators are explicit PD servos (kp/kd from unitree_rl_gym
    ``deploy_mujoco/configs/g1.yaml``), torque-limited by the joint ranges;
  - each sole is a 4 x 8 grid of small collision spheres ("taxels"); the
    piezo model in ``walk_sensors`` turns their contact forces into voltages;
  - an IMU site on the pelvis and a MID-360-style LiDAR site in the head;
  - a heightfield terrain (flat run-in, fractal noise + round bumps) with a
    few off-path obstacles so the LiDAR has structure to see.

Collision bits: world geoms contype=1/conaffinity=2, robot geoms contype=2/
conaffinity=0, so the robot touches the world but never itself.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))

SIM_DT = 0.002              # physics step (500 Hz)
POLICY_DECIMATION = 10      # 50 Hz policy
LEG_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right")
              for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
NU = len(LEG_JOINTS)        # 12
UPPER_JOINTS = (["waist_yaw", "waist_roll", "waist_pitch"]
                + [f"{s}_{j}" for s in ("left", "right")
                   for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                             "wrist_roll", "wrist_pitch", "wrist_yaw")])
# PD gains from unitree_rl_gym deploy_mujoco/configs/g1.yaml (same joint order).
KP = np.array([100, 100, 100, 150, 40, 40] * 2, dtype=float)
KD = np.array([2, 2, 2, 4, 2, 2] * 2, dtype=float)
DEFAULT_Q = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2)
SPAWN_Z = 0.80

# Taxel sole (ankle_roll_link frame). Rows run heel -> toe, columns right -> left.
TAXEL_ROWS, TAXEL_COLS = 8, 4
TAXEL_X = np.linspace(-0.045, 0.125, TAXEL_ROWS)
TAXEL_Y = np.linspace(-0.027, 0.027, TAXEL_COLS)
TAXEL_R = 0.008
SOLE_Z = -0.035             # sole bottom, same as the stock 4-sphere feet
N_TAXEL = TAXEL_ROWS * TAXEL_COLS
FEET = ("left", "right")
FOOT_FRICTION = 0.8
TAXEL_SLOTS = 8             # contacts per taxel read by its sensor (a sphere on a heightfield gets <= 6)

LIDAR_POS = (0.035, 0.0, 0.40)   # torso_link frame, inside the head
LIDAR_QUAT = (0.0, 1.0, 0.0, 0.0)  # mounted inverted: sensor +z points down

WORLD_CT, WORLD_CA = 1, 2
ROBOT_CT, ROBOT_CA = 2, 0


def g1_dir() -> str:
    env = os.environ.get("DOG_SIM_G1")
    if env:
        return env
    import mujoco_menagerie
    return str(mujoco_menagerie.get("unitree_g1").path())


# ================================================================== terrain
@dataclass
class Terrain:
    """Metric heightmap H[row=y, col=x] on a regular grid centred at (cx, cy)."""
    H: np.ndarray
    res: float
    cx: float
    cy: float

    @property
    def half(self) -> tuple[float, float]:
        nrow, ncol = self.H.shape
        return 0.5 * (ncol - 1) * self.res, 0.5 * (nrow - 1) * self.res

    # MuJoCo min-max normalises hfield elevation data to [0, 1] at compile time (constant data
    # becomes all zeros), so the data must span exactly [0, 1] for the physical surface to equal H.
    @property
    def zmin(self) -> float:
        return float(self.H.min())

    @property
    def zrange(self) -> float:
        return max(float(self.H.max()) - self.zmin, 1e-6)

    def height(self, x, y):
        """Bilinear terrain height at world (x, y) (arrays broadcast)."""
        hx, hy = self.half
        nrow, ncol = self.H.shape
        u = np.clip((np.asarray(x) - self.cx + hx) / self.res, 0, ncol - 1.000001)
        v = np.clip((np.asarray(y) - self.cy + hy) / self.res, 0, nrow - 1.000001)
        c0, r0 = np.floor(u).astype(int), np.floor(v).astype(int)
        fu, fv = u - c0, v - r0
        H = self.H
        return ((1 - fu) * (1 - fv) * H[r0, c0] + fu * (1 - fv) * H[r0, c0 + 1]
                + (1 - fu) * fv * H[r0 + 1, c0] + fu * fv * H[r0 + 1, c0 + 1])


def _fractal(rng, shape, res, wavelengths=(1.2, 0.6, 0.3, 0.15), weights=(1.0, 0.6, 0.35, 0.2)):
    out = np.zeros(shape)
    for lam, w in zip(wavelengths, weights):
        n = gaussian_filter(rng.standard_normal(shape), sigma=lam / res / 2.5, mode="wrap")
        out += w * n / (n.std() + 1e-12)
    return out / (out.std() + 1e-12)


def _bumps(rng, X, Y, n, r_range, h_range, region):
    out = np.zeros_like(X)
    x0, x1, y0, y1 = region
    for _ in range(n):
        bx, by = rng.uniform(x0, x1), rng.uniform(y0, y1)
        r = rng.uniform(*r_range)
        h = rng.uniform(*h_range) * (1 if rng.random() < 0.8 else -0.6)
        out += h * np.exp(-((X - bx) ** 2 + (Y - by) ** 2) / (2 * (r / 2) ** 2))
    return out


def course_terrain(amp: float = 0.03, seed: int = 0, res: float = 0.025,
                   x_range=(-2.0, 18.0), y_range=(-4.0, 4.0)) -> Terrain:
    """Walking course along +x: flat run-in for x < 1 m, bumps ramp in over 1..3 m."""
    rng = np.random.default_rng(seed)
    xs = np.arange(x_range[0], x_range[1] + 1e-9, res)
    ys = np.arange(y_range[0], y_range[1] + 1e-9, res)
    X, Y = np.meshgrid(xs, ys)
    area = (x_range[1] - x_range[0]) * (y_range[1] - y_range[0])
    H = 0.45 * amp * _fractal(rng, X.shape, res)
    H += _bumps(rng, X, Y, int(1.2 * area), (0.12, 0.45), (0.4 * amp, 1.3 * amp),
                (x_range[0], x_range[1], y_range[0], y_range[1]))
    ramp = np.clip((X - 1.0) / 2.0, 0.0, 1.0)
    H = H * ramp * ramp * (3 - 2 * ramp)
    return Terrain(H=H, res=res, cx=0.5 * (xs[0] + xs[-1]), cy=0.5 * (ys[0] + ys[-1]))


def training_terrain(amp_max: float = 0.08, seed: int = 0, res: float = 0.05,
                     half: float = 15.0, flat_radius: float = 2.0) -> Terrain:
    """Square field whose roughness grows with distance from the centre (spawn = curriculum)."""
    rng = np.random.default_rng(seed)
    xs = np.arange(-half, half + 1e-9, res)
    X, Y = np.meshgrid(xs, xs)
    R = np.hypot(X, Y)
    scale = amp_max * np.clip((R - flat_radius) / (half - flat_radius), 0, 1)
    base = 0.5 * _fractal(rng, X.shape, res) + _bumps(
        rng, X, Y, int(0.8 * (2 * half) ** 2), (0.12, 0.5), (0.4, 1.2), (-half, half, -half, half))
    return Terrain(H=scale * base, res=res, cx=0.0, cy=0.0)


def flat_terrain() -> Terrain:
    return Terrain(H=np.zeros((81, 161)), res=0.25, cx=8.0, cy=0.0)


# ================================================================== model
def _world_geom(parent, **kw):
    return parent.add_geom(contype=WORLD_CT, conaffinity=WORLD_CA, group=0, **kw)


def _add_obstacles(spec: mujoco.MjSpec, terrain: Terrain, seed: int) -> None:
    """Off-path structure (|y| >= 2 m, clear of the chase camera) for the LiDAR to see."""
    rng = np.random.default_rng(seed + 101)
    wb = spec.worldbody
    hx, _ = terrain.half
    x0, x1 = terrain.cx - hx + 1.0, terrain.cx + hx - 1.0
    mat_box, mat_pillar, mat_rock = "obst_slate", "obst_accent", "obst_rock"
    for side in (-1, 1):
        # low wall segments
        for xa in np.arange(x0 + 1.0, x1, 4.5):
            L = rng.uniform(1.4, 2.6)
            y = side * rng.uniform(3.2, 3.6)
            z0 = float(terrain.height(xa, y))
            _world_geom(wb, type=mujoco.mjtGeom.mjGEOM_BOX, size=[L / 2, 0.08, 0.35],
                        pos=[xa, y, z0 + 0.33], euler=[0, 0, rng.uniform(-0.2, 0.2)],
                        material=mat_box)
        # crates, pillars, boulders
        for xa in np.arange(x0 + 2.2, x1, 2.3):
            y = side * rng.uniform(2.1, 2.8)
            z0 = float(terrain.height(xa, y))
            kind = rng.integers(3)
            if kind == 0:
                s = rng.uniform(0.15, 0.3)
                _world_geom(wb, type=mujoco.mjtGeom.mjGEOM_BOX, size=[s, s, s], pos=[xa, y, z0 + s - 0.01],
                            euler=[0, 0, rng.uniform(0, 1.5)], material=mat_box)
            elif kind == 1:
                hgt = rng.uniform(0.5, 1.2)
                _world_geom(wb, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[rng.uniform(0.08, 0.14), hgt / 2],
                            pos=[xa, y, z0 + hgt / 2], material=mat_pillar)
            else:
                r = rng.uniform(0.18, 0.35)
                _world_geom(wb, type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                            size=[r * rng.uniform(1.0, 1.6), r, r * rng.uniform(0.5, 0.8)],
                            pos=[xa, y, z0 + 0.2 * r], euler=[0, 0, rng.uniform(0, 3)], material=mat_rock)


def _dress(spec: mujoco.MjSpec) -> None:
    for tex in list(spec.textures):
        if tex.name == "groundplane":
            tex.rgb1 = [0.34, 0.35, 0.38]
            tex.rgb2 = [0.27, 0.28, 0.31]
            tex.markrgb = [0.5, 0.53, 0.58]
        elif tex.builtin == mujoco.mjtBuiltin.mjBUILTIN_GRADIENT:
            tex.rgb1 = [0.1, 0.11, 0.14]
            tex.rgb2 = [0.02, 0.02, 0.03]
    gp = spec.material("groundplane")
    gp.reflectance = 0.0
    gp.texrepeat = [4, 4]
    spec.add_material(name="obst_slate", rgba=[0.24, 0.26, 0.31, 1.0])
    spec.add_material(name="obst_accent", rgba=[0.85, 0.5, 0.12, 1.0])
    spec.add_material(name="obst_rock", rgba=[0.33, 0.31, 0.29, 1.0])
    spec.add_material(name="taxel", rgba=[0.12, 0.12, 0.14, 1.0])
    spec.visual.rgba.haze = [0.03, 0.03, 0.04, 1.0]
    spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]
    spec.visual.headlight.ambient = [0.2, 0.2, 0.22]
    spec.visual.quality.shadowsize = 4096
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.map.zfar = 60.0
    wb = spec.worldbody
    wb.add_light(pos=[4, -3, 6], dir=[-0.55, 0.5, -0.67], diffuse=[0.85, 0.82, 0.76],
                 specular=[0.25, 0.25, 0.25], castshadow=True, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    wb.add_light(pos=[-2, 3, 4], dir=[0.4, -0.5, -0.7], diffuse=[0.22, 0.28, 0.4],
                 specular=[0.05, 0.05, 0.05], castshadow=False, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)


def build_walk_spec(terrain: Terrain | None = None, seed: int = 0, collisions: str = "full",
                    sole: str = "taxel", obstacles: bool = True, studio: bool = True) -> mujoco.MjSpec:
    assert collisions in ("full", "feet") and sole in ("taxel", "stock")
    terrain = terrain if terrain is not None else course_terrain(seed=seed)
    spec = mujoco.MjSpec.from_file(os.path.join(g1_dir(), "scene.xml"))
    spec.option.timestep = SIM_DT
    for key in list(spec.keys):
        spec.delete(key)
    for act in list(spec.actuators):
        spec.delete(act)
    for name in UPPER_JOINTS:
        spec.delete(spec.joint(f"{name}_joint"))
    for light in list(spec.lights):
        spec.delete(light)

    # Leg joints: match unitree's g1_12dof.xml joint defaults; explicit PD actuators.
    for i, jn in enumerate(LEG_JOINTS):
        j = spec.joint(jn)
        j.damping = [0.001, 0.0, 0.0]
        j.armature, j.frictionloss = 0.01, 0.1
        lo, hi = j.actfrcrange
        spec.add_actuator(
            name=jn, target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
            gainprm=[KP[i]] + [0.0] * 9, biasprm=[0.0, -KP[i], -KD[i]] + [0.0] * 7,
            forcelimited=mujoco.mjtLimited.mjLIMITED_TRUE, forcerange=[lo, hi],
            ctrllimited=mujoco.mjtLimited.mjLIMITED_FALSE)

    # Robot collision filtering (no self-collision; optionally feet only).
    for g in spec.geoms:
        if g.parent.name == "world" or (g.contype == 0 and g.conaffinity == 0):
            continue
        keep = collisions == "full"
        g.contype, g.conaffinity = (ROBOT_CT, ROBOT_CA) if keep else (0, 0)

    # Soles.
    for side in FEET:
        foot = spec.body(f"{side}_ankle_roll_link")
        stock = [g for g in foot.geoms if g.type == mujoco.mjtGeom.mjGEOM_SPHERE]
        for g in stock:
            spec.delete(g)
        if sole == "taxel":
            pts = [(x, y, TAXEL_R) for x in TAXEL_X for y in TAXEL_Y]
        else:
            pts = [(-0.05, 0.025, 0.005), (-0.05, -0.025, 0.005), (0.12, 0.03, 0.005), (0.12, -0.03, 0.005)]
        for k, (x, y, r) in enumerate(pts):
            foot.add_geom(name=f"{side}_taxel_{k}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0, 0],
                          pos=[x, y, SOLE_Z + r], contype=ROBOT_CT, conaffinity=ROBOT_CA, condim=3,
                          priority=1, friction=[FOOT_FRICTION, 0.02, 0.01], group=4, material="taxel")

    # Sensors.
    spec.add_sensor(name="imu_gyro", type=mujoco.mjtSensor.mjSENS_GYRO,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu_in_pelvis")
    spec.add_sensor(name="imu_acc", type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu_in_pelvis")
    spec.add_sensor(name="imu_quat", type=mujoco.mjtSensor.mjSENS_FRAMEQUAT,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu_in_pelvis")
    # One contact sensor per taxel reporting up to TAXEL_SLOTS taxel-terrain contacts
    # (intprm = [dataspec "force normal tangent", reduce "maxforce", num]); each slot
    # gives the contact-frame force plus the frame, so the world-frame force can be
    # rebuilt identically on CPU, MJX-JAX (no "netforce" there) and MJX-Warp.
    for side in FEET:
        for k in range(N_TAXEL if sole == "taxel" else 4):
            spec.add_sensor(name=f"{side}_taxel_{k}_force", type=mujoco.mjtSensor.mjSENS_CONTACT,
                            objtype=mujoco.mjtObj.mjOBJ_GEOM, objname=f"{side}_taxel_{k}",
                            reftype=mujoco.mjtObj.mjOBJ_GEOM, refname="terrain",
                            intprm=[2 | 32 | 64, 2, TAXEL_SLOTS])
    spec.body("torso_link").add_site(name="lidar", pos=list(LIDAR_POS), quat=list(LIDAR_QUAT),
                                     size=[0.01, 0, 0], group=5)

    # Terrain.
    spec.delete(spec.geom("floor"))
    hx, hy = terrain.half
    nrow, ncol = terrain.H.shape
    spec.add_hfield(name="terrain", nrow=nrow, ncol=ncol, size=[hx, hy, terrain.zrange, 0.1],
                    userdata=((terrain.H - terrain.zmin) / terrain.zrange).astype(np.float32).ravel().tolist())
    _world_geom(spec.worldbody, name="terrain", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="terrain",
                pos=[terrain.cx, terrain.cy, terrain.zmin], material="groundplane", friction=[1.0, 0.005, 0.0001])
    if studio:
        _dress(spec)
    else:
        for name in ("obst_slate", "obst_accent", "obst_rock", "taxel"):
            spec.add_material(name=name)
    if obstacles:
        _add_obstacles(spec, terrain, seed)
    return spec


@dataclass
class WalkIndex:
    """Ids and addresses into a compiled walk model."""
    qadr: np.ndarray             # leg joint qpos addresses (12)
    vadr: np.ndarray             # leg joint dof addresses (12)
    taxel_geoms: np.ndarray      # (2, n_taxel) geom ids, [left, right]
    taxel_xy: np.ndarray         # (n_taxel, 2) taxel centres in the foot frame
    taxel_sensor_adr: np.ndarray  # (2 * n_taxel,) sensordata address of each taxel's contact force (3)
    geom_to_taxel: np.ndarray    # (ngeom,) flat taxel index (foot * n + k) or -1
    foot_bodies: np.ndarray      # (2,)
    pelvis: int
    imu_site: int
    lidar_site: int
    terrain_geom: int
    mass: float

    @property
    def n_taxel(self) -> int:
        return self.taxel_geoms.shape[1]


def index(model: mujoco.MjModel) -> WalkIndex:
    for i, jn in enumerate(LEG_JOINTS):
        assert model.actuator(i).name == jn
    qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in LEG_JOINTS])
    vadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in LEG_JOINTS])
    n = sum(1 for g in range(model.ngeom) if model.geom(g).name.startswith("left_taxel_"))
    tg = np.array([[model.geom(f"{s}_taxel_{k}").id for k in range(n)] for s in FEET])
    g2t = -np.ones(model.ngeom, dtype=np.int64)
    g2t[tg.ravel()] = np.arange(tg.size)
    sadr = np.array([model.sensor_adr[model.sensor(f"{s}_taxel_{k}_force").id] for s in FEET for k in range(n)])
    return WalkIndex(
        qadr=qadr, vadr=vadr, taxel_geoms=tg, taxel_xy=model.geom_pos[tg[0], :2].copy(), taxel_sensor_adr=sadr,
        geom_to_taxel=g2t, foot_bodies=np.array([model.body(f"{s}_ankle_roll_link").id for s in FEET]),
        pelvis=model.body("pelvis").id, imu_site=model.site("imu_in_pelvis").id,
        lidar_site=model.site("lidar").id, terrain_geom=model.geom("terrain").id,
        mass=float(model.body_subtreemass[model.body("pelvis").id]))


def reset_pose(model: mujoco.MjModel, data: mujoco.MjData, idx: WalkIndex, terrain: Terrain,
               xy=(0.0, 0.0), yaw: float = 0.0) -> None:
    """Default standing pose with the soles just touching the terrain."""
    mujoco.mj_resetData(model, data)
    data.qpos[0:2] = xy
    data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    data.qpos[idx.qadr] = DEFAULT_Q
    data.qpos[2] = SPAWN_Z
    mujoco.mj_kinematics(model, data)
    lowest = min(data.geom_xpos[g, 2] - model.geom_size[g, 0] - float(terrain.height(*data.geom_xpos[g, :2]))
                 for g in idx.taxel_geoms.ravel())
    data.qpos[2] -= lowest - 0.002
    data.ctrl[:] = DEFAULT_Q
    mujoco.mj_forward(model, data)


def build(terrain: Terrain | None = None, **kw):
    terrain = terrain if terrain is not None else course_terrain(seed=kw.get("seed", 0))
    spec = build_walk_spec(terrain, **kw)
    model = spec.compile()
    return spec, model, index(model), terrain


if __name__ == "__main__":
    for sole in ("taxel", "stock"):
        _, m, idx, terr = build(sole=sole)
        print(f"{sole}: nq={m.nq} nv={m.nv} nu={m.nu} ngeom={m.ngeom} taxels={idx.taxel_geoms.shape} "
              f"mass={idx.mass:.2f} kg hfield={terr.H.shape} z=[{terr.H.min():.3f},{terr.H.max():.3f}]")
