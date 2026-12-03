#!/usr/bin/env python3
"""Unitree G1 humanoid on a gantry, instrumented with limb IMUs.

The pelvis is rigidly mounted to a gantry arm (feet clear the floor), waist and
wrists are locked, and the 20 remaining limb joints are driven by soft PD
position servos, so gravity sag, swing and leg/arm collisions all matter.

Ten IMUs are strapped to the limb segments (thigh, shank, foot per leg; upper
arm, forearm per arm). An IMU reading is its fused world orientation (6D:
first two columns of the rotation matrix) plus its body-frame gyro, so the
observation is 10 x 9 = 90 numbers. Joint angles are *not* observed; they are
only used for rendering, target generation and privileged baselines.
"""
from __future__ import annotations

import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _g1_dir() -> str:
    env = os.environ.get("DOG_SIM_G1")
    if env:
        return env
    import mujoco_menagerie
    return str(mujoco_menagerie.get("unitree_g1").path())


DT_CTRL = 0.04          # control / transition period (25 Hz)
SUBSTEPS = 20           # 2 ms physics steps per control period
PELVIS_HEIGHT = 1.15    # gantry mount height (soles ~0.35 m above the floor)

LEG_JOINTS = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
ARM_JOINTS = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow"]
JOINTS = ([f"left_{j}_joint" for j in LEG_JOINTS] + [f"right_{j}_joint" for j in LEG_JOINTS]
          + [f"left_{j}_joint" for j in ARM_JOINTS] + [f"right_{j}_joint" for j in ARM_JOINTS])
LOCKED = ["waist_yaw", "waist_roll", "waist_pitch", "wrist_roll", "wrist_pitch", "wrist_yaw"]

# Commanded joint-target box (rad): action a in [-1, 1] maps linearly onto it.
_LEG_RANGE = {"hip_pitch": (-1.9, 0.7), "hip_yaw": (-0.7, 0.7), "knee": (0.0, 2.2),
              "ankle_pitch": (-0.8, 0.45), "ankle_roll": (-0.25, 0.25)}
_ARM_RANGE = {"shoulder_pitch": (-2.6, 1.2), "shoulder_yaw": (-1.2, 1.2), "elbow": (-0.6, 2.0)}
# Soft servos: (kp, damping ratio).
_KP = {"hip_pitch": 150.0, "hip_roll": 150.0, "hip_yaw": 80.0, "knee": 110.0,
       "ankle_pitch": 30.0, "ankle_roll": 30.0,
       "shoulder_pitch": 35.0, "shoulder_roll": 35.0, "shoulder_yaw": 20.0, "elbow": 25.0}
DAMPRATIO = 0.55


def _cmd_range(name: str) -> tuple[float, float]:
    side, short = name.split("_", 1)
    short = short[: -len("_joint")]
    if short == "hip_roll":
        return (-0.25, 0.9) if side == "left" else (-0.9, 0.25)
    if short == "shoulder_roll":
        return (-0.2, 1.8) if side == "left" else (-1.8, 0.2)
    return _LEG_RANGE.get(short) or _ARM_RANGE[short]


ACT_LOW = np.array([_cmd_range(j)[0] for j in JOINTS])
ACT_HIGH = np.array([_cmd_range(j)[1] for j in JOINTS])
ACT_DIM = len(JOINTS)                       # 20

# (name, body, local position, colour group)
IMUS = [
    ("L thigh", "left_hip_yaw_link", (0.005, 0.03, -0.10)),
    ("L shank", "left_knee_link", (0.035, 0.0, -0.13)),
    ("L foot", "left_ankle_roll_link", (0.045, 0.0, -0.02)),
    ("R thigh", "right_hip_yaw_link", (0.005, -0.03, -0.10)),
    ("R shank", "right_knee_link", (0.035, 0.0, -0.13)),
    ("R foot", "right_ankle_roll_link", (0.045, 0.0, -0.02)),
    ("L upper arm", "left_shoulder_yaw_link", (0.0, 0.035, -0.04)),
    ("L forearm", "left_elbow_link", (0.07, 0.025, -0.01)),
    ("R upper arm", "right_shoulder_yaw_link", (0.0, -0.035, -0.04)),
    ("R forearm", "right_elbow_link", (0.07, -0.025, -0.01)),
]
N_IMU = len(IMUS)
IMU_DIM = 9                                  # 6D orientation + 3 gyro
STATE_DIM = N_IMU * IMU_DIM                  # 90
LIMBS = {"Left leg": [0, 1, 2], "Right leg": [3, 4, 5],
         "Left arm": [6, 7], "Right arm": [8, 9]}
# Distal body of each segment, used to define its pointing axis ("where it points").
_SEGMENT_END = {"left_hip_yaw_link": "left_knee_link", "left_knee_link": "left_ankle_pitch_link",
                "right_hip_yaw_link": "right_knee_link", "right_knee_link": "right_ankle_pitch_link",
                "left_shoulder_yaw_link": "left_elbow_link", "left_elbow_link": "left_wrist_yaw_link",
                "right_shoulder_yaw_link": "right_elbow_link", "right_elbow_link": "right_wrist_yaw_link"}


def orient_slice(i: int) -> slice:
    return slice(i * IMU_DIM, i * IMU_DIM + 6)


def gyro_slice(i: int) -> slice:
    return slice(i * IMU_DIM + 6, i * IMU_DIM + 9)


ORIENT_IDX = np.concatenate([np.arange(i * IMU_DIM, i * IMU_DIM + 6) for i in range(N_IMU)])
GYRO_IDX = np.concatenate([np.arange(i * IMU_DIM + 6, i * IMU_DIM + 9) for i in range(N_IMU)])


def action_to_q(a: np.ndarray) -> np.ndarray:
    a = np.clip(a, -1.0, 1.0)
    return ACT_LOW + 0.5 * (a + 1.0) * (ACT_HIGH - ACT_LOW)


def q_to_action(q: np.ndarray) -> np.ndarray:
    return 2.0 * (np.asarray(q) - ACT_LOW) / (ACT_HIGH - ACT_LOW) - 1.0


def r6_to_mat(r6: np.ndarray) -> np.ndarray:
    """(..., 6) -> (..., 3, 3) via Gram-Schmidt (columns x, y, z)."""
    r6 = np.asarray(r6, dtype=float)
    x = r6[..., 0:3]
    y = r6[..., 3:6]
    x = x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)
    y = y - (x * y).sum(-1, keepdims=True) * x
    y = y / (np.linalg.norm(y, axis=-1, keepdims=True) + 1e-9)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=-1)


def mat_to_r6(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def angle_between(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Geodesic angle (deg) between rotation matrices (..., 3, 3)."""
    tr = np.einsum("...ij,...ij->...", Ra, Rb)
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def imu_errors_deg(s: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-IMU orientation error (deg) between two IMU state vectors (..., 90)."""
    s = np.asarray(s).reshape(*np.shape(s)[:-1], N_IMU, IMU_DIM)
    t = np.asarray(target).reshape(*np.shape(target)[:-1], N_IMU, IMU_DIM)
    return angle_between(r6_to_mat(s[..., :6]), r6_to_mat(t[..., :6]))


def build_spec(studio: bool = True) -> mujoco.MjSpec:
    g1 = _g1_dir()
    spec = mujoco.MjSpec.from_file(os.path.join(g1, "scene.xml"))

    for key in list(spec.keys):
        spec.delete(key)
    spec.delete(spec.joint("floating_base_joint"))
    spec.body("pelvis").pos = [0.0, 0.0, PELVIS_HEIGHT]

    locked = [f"{p}{j}_joint" for j in LOCKED
              for p in (("",) if j.startswith("waist") else ("left_", "right_"))]
    for act in list(spec.actuators):
        if act.name in locked:
            spec.delete(act)
    for name in locked:
        spec.delete(spec.joint(name))

    # Pelvis/torso are welded to the world, which disables MuJoCo's parent-child
    # contact filter; restore it for the first link of each limb.
    for parent, child in [("pelvis", "left_hip_pitch_link"), ("pelvis", "right_hip_pitch_link"),
                          ("torso_link", "left_shoulder_pitch_link"),
                          ("torso_link", "right_shoulder_pitch_link")]:
        spec.add_exclude(bodyname1=parent, bodyname2=child)

    for act in spec.actuators:
        short = act.name.split("_", 1)[1][: -len("_joint")]
        kp = _KP[short]
        act.gainprm[0] = kp
        act.biasprm[1] = -kp
        act.biasprm[2] = DAMPRATIO          # positive -> interpreted as damping ratio

    # IMU pods + sensors. Sites are world-aligned in the neutral (all-zero) pose.
    model0 = spec.copy().compile()
    data0 = mujoco.MjData(model0)
    mujoco.mj_kinematics(model0, data0)
    for name, body, pos in IMUS:
        bid = model0.body(body).id
        q_inv = np.zeros(4)
        mujoco.mju_negQuat(q_inv, data0.xquat[bid])
        tag = name.replace(" ", "_")
        spec.body(body).add_site(
            name=f"imu_{tag}", pos=list(pos), quat=list(q_inv),
            type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.016, 0.016, 0.007],
            rgba=[1.0, 0.55, 0.1, 1.0], group=1,
        )
        spec.add_sensor(name=f"quat_{tag}", type=mujoco.mjtSensor.mjSENS_FRAMEQUAT,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"imu_{tag}")
        spec.add_sensor(name=f"gyro_{tag}", type=mujoco.mjtSensor.mjSENS_GYRO,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"imu_{tag}")

    if studio:
        _dress_studio(spec)
    return spec


def _dress_studio(spec: mujoco.MjSpec) -> None:
    """Gantry, dark studio floor and lighting (visual only, no collisions)."""
    wb = spec.worldbody
    metal = dict(contype=0, conaffinity=0, rgba=[0.16, 0.17, 0.2, 1.0], group=0)
    accent = dict(contype=0, conaffinity=0, rgba=[0.95, 0.55, 0.1, 1.0], group=0)
    x_col = -0.85
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x_col, 0, 0.02], size=[0.32, 0.45, 0.02], **metal)
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x_col, 0, 0.66], size=[0.05, 0.05, 0.62], **metal)
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x_col, 0, 1.3], size=[0.07, 0.07, 0.03], **accent)
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[(x_col - 0.08) / 2, 0, PELVIS_HEIGHT + 0.02],
                size=[abs(x_col) / 2 - 0.02, 0.03, 0.03], **metal)
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[-0.1, 0, PELVIS_HEIGHT + 0.02],
                quat=[0.7071, 0, 0.7071, 0], size=[0.045, 0.03], **accent)

    for tex in list(spec.textures):
        if tex.name == "groundplane":
            tex.rgb1 = [0.075, 0.08, 0.095]
            tex.rgb2 = [0.06, 0.065, 0.078]
            tex.markrgb = [0.22, 0.25, 0.3]
        elif tex.builtin == mujoco.mjtBuiltin.mjBUILTIN_GRADIENT:
            tex.rgb1 = [0.1, 0.11, 0.14]
            tex.rgb2 = [0.02, 0.02, 0.03]
    spec.material("groundplane").reflectance = 0.12
    spec.material("groundplane").texrepeat = [8, 8]
    spec.visual.rgba.haze = [0.03, 0.03, 0.04, 1.0]
    spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]
    spec.visual.headlight.ambient = [0.12, 0.12, 0.14]
    spec.visual.quality.shadowsize = 4096
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    wb.add_light(pos=[1.8, -1.6, 3.2], dir=[-0.5, 0.45, -0.75], diffuse=[0.75, 0.73, 0.7],
                 specular=[0.3, 0.3, 0.3], castshadow=True, cutoff=45, exponent=8)
    wb.add_light(pos=[-1.5, 2.0, 2.6], dir=[0.45, -0.6, -0.6], diffuse=[0.25, 0.32, 0.45],
                 specular=[0.1, 0.1, 0.1], castshadow=False, cutoff=60)


class G1GantryEnv:
    """Gantry-mounted G1. ``step`` takes a normalized joint-target action in [-1, 1]^20."""

    def __init__(self, studio: bool = False, rng: np.random.Generator | None = None):
        self.spec = build_spec(studio=studio)
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self.rng = rng if rng is not None else np.random.default_rng(0)
        assert self.model.nu == ACT_DIM and self.model.nq == ACT_DIM, (self.model.nu, self.model.nq)
        for i, j in enumerate(JOINTS):
            assert self.model.actuator(i).name == j and self.model.joint(i).name == j
        self.site_ids = np.array([self.model.site(f"imu_{n.replace(' ', '_')}").id for n, _, _ in IMUS])
        self.quat_adr = np.array([self.model.sensor_adr[self.model.sensor(f"quat_{n.replace(' ', '_')}").id]
                                  for n, _, _ in IMUS])
        self.gyro_adr = np.array([self.model.sensor_adr[self.model.sensor(f"gyro_{n.replace(' ', '_')}").id]
                                  for n, _, _ in IMUS])
        self.jnt_lo = self.model.jnt_range[:, 0].copy()
        self.jnt_hi = self.model.jnt_range[:, 1].copy()
        self.axis_local = self._segment_axes()
        self.reset()

    # ------------------------------------------------------------------ core
    def reset(self, q: np.ndarray | None = None) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.home_q() if q is None else q
        self.data.ctrl[:] = self.data.qpos
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    @staticmethod
    def home_q() -> np.ndarray:
        q = np.zeros(ACT_DIM)
        q[JOINTS.index("left_elbow_joint")] = 0.9
        q[JOINTS.index("right_elbow_joint")] = 0.9
        q[JOINTS.index("left_knee_joint")] = 0.3
        q[JOINTS.index("right_knee_joint")] = 0.3
        return q

    def step(self, a: np.ndarray) -> np.ndarray:
        self.data.ctrl[:] = action_to_q(a)
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        return self.state()

    def state(self) -> np.ndarray:
        return self._imu_from_sensordata(self.data).astype(np.float32)

    def _imu_from_sensordata(self, data: mujoco.MjData) -> np.ndarray:
        out = np.zeros((N_IMU, IMU_DIM))
        R = np.zeros(9)
        for i in range(N_IMU):
            mujoco.mju_quat2Mat(R, data.sensordata[self.quat_adr[i]:self.quat_adr[i] + 4])
            out[i, :6] = mat_to_r6(R.reshape(3, 3))
            out[i, 6:] = data.sensordata[self.gyro_adr[i]:self.gyro_adr[i] + 3]
        return out.reshape(-1)

    def q(self) -> np.ndarray:
        return self.data.qpos.copy()

    # ------------------------------------------------------- kinematic tools
    def imu_from_q(self, q: np.ndarray, scratch: mujoco.MjData | None = None) -> np.ndarray:
        """Static IMU reading (zero gyro) of joint configuration q."""
        d = scratch if scratch is not None else mujoco.MjData(self.model)
        d.qpos[:] = q
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, d)
        out = np.zeros((N_IMU, IMU_DIM))
        for i, sid in enumerate(self.site_ids):
            out[i, :6] = mat_to_r6(d.site_xmat[sid].reshape(3, 3))
        return out.reshape(-1).astype(np.float32)

    def in_collision(self, q: np.ndarray, scratch: mujoco.MjData | None = None) -> bool:
        d = scratch if scratch is not None else mujoco.MjData(self.model)
        d.qpos[:] = q
        mujoco.mj_forward(self.model, d)
        return any(d.contact[k].dist < -0.002 for k in range(d.ncon))

    def ik_from_imu(self, s: np.ndarray, q_init: np.ndarray, scratch: mujoco.MjData,
                    iters: int = 12) -> np.ndarray:
        """Joint angles whose IMU orientations best match state s (Gauss-Newton on SO(3))."""
        Rt = r6_to_mat(np.asarray(s).reshape(N_IMU, IMU_DIM)[:, :6])
        q = np.clip(np.asarray(q_init, dtype=float).copy(), self.jnt_lo, self.jnt_hi)
        nv = self.model.nv
        jacr = np.zeros((3, nv))
        J = np.zeros((3 * N_IMU, nv))
        err = np.zeros(3 * N_IMU)
        for _ in range(iters):
            scratch.qpos[:] = q
            mujoco.mj_kinematics(self.model, scratch)
            mujoco.mj_comPos(self.model, scratch)
            for i, sid in enumerate(self.site_ids):
                Rc = scratch.site_xmat[sid].reshape(3, 3)
                dR = Rt[i] @ Rc.T
                err[3 * i:3 * i + 3] = _log_so3(dR)
                mujoco.mj_jacSite(self.model, scratch, None, jacr, sid)
                J[3 * i:3 * i + 3] = jacr
            dq = np.linalg.solve(J.T @ J + 1e-3 * np.eye(nv), J.T @ err)
            q = np.clip(q + dq, self.jnt_lo, self.jnt_hi)
            if np.abs(dq).max() < 1e-5:
                break
        return q

    def _segment_axes(self) -> np.ndarray:
        """Per-IMU pointing axis in the IMU frame (proximal->distal; foot: sole normal)."""
        d = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, d)
        axes = np.zeros((N_IMU, 3))
        for i, (_, body, _) in enumerate(IMUS):
            if body in _SEGMENT_END:
                v = d.xpos[self.model.body(_SEGMENT_END[body]).id] - d.xpos[self.model.body(body).id]
                v_world = v / np.linalg.norm(v)
            else:
                v_world = np.array([0.0, 0.0, -1.0])
            R = d.site_xmat[self.site_ids[i]].reshape(3, 3)
            axes[i] = R.T @ v_world
        return axes


def _log_so3(R: np.ndarray) -> np.ndarray:
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(cos)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-6:
        return 0.5 * w
    if np.pi - th < 1e-4:
        # near pi: axis from the symmetric part
        A = (R + np.eye(3)) / 2.0
        k = int(np.argmax(np.diag(A)))
        axis = A[:, k] / np.sqrt(max(A[k, k], 1e-12))
        return th * axis
    return th / (2.0 * np.sin(th)) * w


class SmoothBabbler:
    """Uniform random smooth joint-target babbling in the normalized action box."""

    def __init__(self, rng: np.random.Generator, amp: float = 1.0,
                 dur: tuple[float, float] = (0.3, 1.2)):
        self.rng = rng
        self.amp = amp
        self.dur = dur
        self.c0 = np.zeros(ACT_DIM)
        self.c1 = rng.uniform(-amp, amp, ACT_DIM)
        self.tstart = np.zeros(ACT_DIM)
        self.tdur = rng.uniform(*dur, ACT_DIM)
        self.t = 0.0

    def sample(self) -> np.ndarray:
        for j in range(ACT_DIM):
            if self.t >= self.tstart[j] + self.tdur[j]:
                self.tstart[j] = self.t
                self.tdur[j] = self.rng.uniform(*self.dur)
                self.c0[j] = self.c1[j]
                self.c1[j] = self.rng.uniform(-self.amp, self.amp)
        u = np.clip((self.t - self.tstart) / self.tdur, 0.0, 1.0)
        s = u * u * (3 - 2 * u)
        self.t += DT_CTRL
        return (self.c0 + s * (self.c1 - self.c0)).astype(np.float32)
