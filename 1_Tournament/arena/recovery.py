"""Fall recovery for the scripted practice ducks, and random fallen poses for training.

384.195 Robot Learning, Tournament 1.

Team ducks get up with their own low-level policy (no help from here). Only the
scripted CLEAN/BAD practice ducks use the keyframe recovery below. The fallen-pose
helper drops a duck in a random fallen configuration, for practising get-ups.
"""
import mujoco
import numpy as np

from .constants import DEFAULT_POSE, NUM_JOINTS

KF_INTERP_STEPS = 15    # 15 x 0.02 s = 0.30 s per recovery keyframe


def _mirror_joints(q: np.ndarray) -> np.ndarray:
    """Mirror a 14-DOF joint pose left <-> right."""
    return np.array(
        [
            -q[9], -q[10], -q[11], -q[12], -q[13],
            q[5], q[6], -q[7], -q[8],
            -q[0], -q[1], -q[2], -q[3], -q[4],
        ],
        dtype=np.float64,
    )


# Recovery keyframes (absolute joint angles): 14-DOF XL330 servo recovery keyframes:
# 1) Prone (belly) -> push up to sitting -> transition to standing
BELLY_TO_SIT_KFS = (
    np.array([0.052, 0.047, 0.862, -0.528, 0.472, -1.566, 1.571, 0.0, 0.0, -0.052, -0.047, -0.862, 0.528, -0.472]),
    np.array([-0.194, 0.384, 0.370, 0.248, -0.873, -1.148, 1.056, 0.0, 0.0, 0.194, -0.384, -0.370, -0.248, 0.873]),
    np.array([-0.436, 0.094, 1.168, -0.975, -0.849, 1.047, 1.296, 0.0, 0.0, 0.436, -0.094, -1.168, 0.975, 0.849]),
    np.array([-0.241, 0.131, 1.143, -0.640, -1.390, -1.571, 1.506, 0.0, 0.0, 0.241, -0.131, -1.143, 0.640, 1.390]),
    np.array([-0.110, 0.384, -0.742, 1.234, -0.432, -0.124, 1.151, 0.0, 0.0, 0.110, -0.384, 0.742, -1.234, 0.432]),
    np.array([0.034, 0.293, -0.972, 1.571, 0.091, 0.332, 0.283, 0.0, 0.0, -0.034, -0.293, 0.972, -1.571, -0.091]),
)

# 2) Left/Right side -> roll onto belly
LEFT_SIDE_TO_BELLY_KFS = (
    DEFAULT_POSE.copy(),
    np.array([0.436, 0.042, 0.780, -0.202, 0.807, 0.269, -0.141, -1.297, -0.294, -0.423, 0.206, 0.467, 0.219, -0.537]),
    np.array([0.371, -0.094, 0.371, -0.098, -1.244, -1.027, -0.482, -2.399, 0.100, 0.057, -0.262, -0.031, 0.463, -0.584]),
)
RIGHT_SIDE_TO_BELLY_KFS = tuple(_mirror_joints(q) for q in LEFT_SIDE_TO_BELLY_KFS)

# 3) Back / upside-down -> roll onto belly (left-rolling and right-rolling variants)
BACK_ROLL_L_KFS = (
    np.array([-0.032, -0.256, -0.824, 1.106, -0.483, 0.097, 0.551, 1.410, -0.198, -0.313, 0.041, 0.146, 1.571, -0.166]),
    np.array([0.519, -0.018, 1.324, -0.250, -0.236, 0.639, 0.830, -2.604, 0.088, -0.087, 0.199, 1.433, -0.027, 1.013]),
    np.array([-0.220, 0.091, -1.172, 0.328, 0.021, -1.308, -0.082, -2.935, 0.010, 0.270, -0.046, 0.848, -0.434, -0.395]),
)
BACK_ROLL_R_KFS = tuple(_mirror_joints(q) for q in BACK_ROLL_L_KFS)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )



class RecoverableWalker:
    """A scripted duck's walker plus keyframe recovery (roll -> sit -> stand) after a fall."""

    def __init__(self, base_walker):
        self.base_walker = base_walker
        self.active = False
        self._phase = "idle"  # "kf" | "stabilize" | "idle"
        self._kfs = ()
        self._kf_idx = 0
        self._kf_step = 0
        self._q_start = np.zeros(NUM_JOINTS, dtype=np.float64)
        self._stab_steps = 0
        self._attempts = 0

    def reset(self):
        self.active = False
        self._phase = "idle"
        self._kfs = ()
        self._kf_idx = 0
        self._kf_step = 0
        self._stab_steps = 0
        self._attempts = 0

    def start_recovery(self):
        self.active = True
        self._phase = "select"
        self._attempts = 0

    def _select_maneuver(self, obs61: np.ndarray):
        gb = obs61[3:6]  # projected gravity in body frame: upright = [0, 0, -1]
        q_now = DEFAULT_POSE + obs61[6:20].astype(np.float64)
        self._q_start = q_now
        self._kf_idx = 0
        self._kf_step = 0
        self._attempts += 1
        if gb[0] > 0.72 and abs(gb[1]) < 0.50 and gb[2] < 0.25:
            self._kfs = BELLY_TO_SIT_KFS
            self._phase = "kf_belly"
        elif abs(gb[1]) > 0.45:
            self._kfs = LEFT_SIDE_TO_BELLY_KFS if gb[1] > 0.0 else RIGHT_SIDE_TO_BELLY_KFS
            self._phase = "kf_roll"
        else:
            self._kfs = BACK_ROLL_L_KFS if (self._attempts % 2 == 1) else BACK_ROLL_R_KFS
            self._phase = "kf_roll"

    def act(self, obs61: np.ndarray) -> np.ndarray:
        if not self.active:
            return self.base_walker.act(obs61)

        gb = obs61[3:6]
        if self._phase == "select":
            if gb[2] < -0.82:
                self._phase = "stabilize"
                self._stab_steps = 0
            else:
                self._select_maneuver(obs61)

        if self._phase in ("kf_roll", "kf_belly"):
            self._kf_step += 1
            alpha = min(1.0, self._kf_step / float(KF_INTERP_STEPS))
            q_tgt = (1.0 - alpha) * self._q_start + alpha * self._kfs[self._kf_idx]
            if self._kf_step >= KF_INTERP_STEPS:
                self._kf_idx += 1
                self._kf_step = 0
                self._q_start = DEFAULT_POSE + obs61[6:20].astype(np.float64)
                if self._kf_idx >= len(self._kfs):
                    if self._phase == "kf_belly":
                        self._phase = "stabilize"
                        self._stab_steps = 0
                    else:
                        self._phase = "select"
            return (q_tgt - DEFAULT_POSE).astype(np.float32)

        # Stabilize / rise from sitting to full standing using base_walker with zero vx
        self._stab_steps += 1
        cmd_zero = obs61.copy()
        cmd_zero[48:61] = 0.0
        act = self.base_walker.act(cmd_zero)
        if (self._stab_steps >= 30 and gb[2] < -0.92) or self._stab_steps >= 60:
            if gb[2] < -0.85:
                self.active = False
                self._phase = "idle"
            else:
                self._phase = "select"
        return act


def drop_fallen(model, data, adr, servos, rng, tilt_range_deg=(80.0, 165.0), xy=(0.0, 0.0), ground_z=0.0):
    """Put the duck on the ground in a random fallen pose (belly, back, side, upside-down,
    any yaw, random joint angles) and let it settle passively for 0.2 s."""
    yaw = float(rng.uniform(-np.pi, np.pi))
    tilt = float(rng.uniform(*tilt_range_deg))
    axis = float(rng.uniform(0.0, 2.0 * np.pi))
    q_yaw = np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)])
    half = np.radians(tilt) / 2.0
    q_tilt = np.array([np.cos(half), np.sin(half) * np.cos(axis), np.sin(half) * np.sin(axis), 0.0])
    lo = model.jnt_range[model.dof_jntid[adr.dof], 0]
    hi = model.jnt_range[model.dof_jntid[adr.dof], 1]
    mid, half_span = 0.5 * (lo + hi), 0.30 * (hi - lo)
    data.qpos[adr.free : adr.free + 3] = [xy[0], xy[1], ground_z + 0.14]
    data.qpos[adr.free + 3 : adr.free + 7] = _quat_mul(q_yaw, q_tilt)
    data.qpos[adr.qpos] = rng.uniform(mid - half_span, mid + half_span)
    dof = int(model.jnt_dofadr[model.body_jntadr[adr.trunk]])
    data.qvel[dof : dof + 6] = 0.0
    data.qvel[adr.dof] = 0.0
    mujoco.mj_forward(model, data)
    root = int(model.body_rootid[adr.trunk])
    min_z = min(float(data.geom_xpos[g, 2]) for g in range(model.ngeom)
                if int(model.body_rootid[model.geom_bodyid[g]]) == root
                and (model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0))
    data.qpos[adr.free + 2] += ground_z + 0.005 - min_z
    mujoco.mj_forward(model, data)
    for _ in range(40):
        servos.drive(data, data.qpos[adr.qpos].copy())
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
