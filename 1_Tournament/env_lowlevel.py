"""Low-level training environment: one duck learns to walk (and get up) on command.

384.195 Robot Learning, Tournament 1.

Your low-level policy runs at 50 Hz. Every 0.02 s it reads 61 numbers about the
robot and outputs 14 joint targets. The referee builds the observation exactly as
this environment does (arena.runner._observe), so a policy trained here behaves
the same in the race.

Low-level observation (61, float32), in the robot's trunk frame:
    0-2    gyro         trunk angular velocity (rad/s)
    3-5    gravity      gravity direction seen from the trunk; (0, 0, -1) when upright
    6-19   joint_pos    the 14 joint angles minus the standing pose (rad)
    20-33  joint_vel    the 14 joint velocities, measured one control step (0.02 s) earlier (rad/s)
    34-47  last_action  your previous 14 actions (rad)
    48-50  command      vx (m/s), vy (m/s), wz (rad/s) from the high-level policy
    51-60  reserved     always 0 (head/body pose commands of the shipped policies)
Joint order: left hip yaw, hip roll, hip pitch, knee, ankle, neck pitch, head pitch,
head yaw, head roll, right hip yaw, hip roll, hip pitch, knee, ankle.

Low-level action (14, float32): joint target offsets from the standing pose, in rad.
    target_j = stand_pose_j + action_j      (each action clipped to [-12, 12] rad)
The XL330 servo model turns each target into motor torque (firmware gain, 1.75 A
current limit, battery sag, 3-6 substep command delay). A target far from the
current angle means maximum torque; the shipped policies use that a lot.

Episodes: a random walking command (vx, vy, wz) is drawn every 2-5 s. The duck
starts standing, sitting (`sit_start`) or lying in a random fallen pose
(`fallen_start`). There is no termination on falling: getting up is part of the
job. The default reward is a suggestion (velocity tracking when up, height and
uprightness when down); `info` holds every raw quantity for writing your own.
"""
from pathlib import Path
import sys

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from arena.constants import CTRL_DT, DEFAULT_POSE, NUM_JOINTS, OBS_SIZE
from arena.course import compile_stage
from arena.manifest import load_event
from arena.recovery import drop_fallen
from arena.runner import _observe, _reset_by_mujoco, _start
from arena.timeline import Start
from arena.vienna_terrain import POINTS, TRACK, height_at
from submission import LOW_LIMIT

# Command ranges drawn in training (the high-level action allows vx -0.5..1.5, vy +-0.5, wz +-2.5).
CMD_VX = (-0.3, 1.2)
CMD_VY = (-0.3, 0.3)
CMD_WZ = (-1.5, 1.5)
FALL_GZ = -0.5          # trunk tilted more than 60 degrees counts as fallen (as in the race)
STAND_HEIGHT = 0.085    # trunk height (m) above which an upright duck counts as standing
# Sitting crouch (the SIT keyframe of Assignment 3): trunk upright, hips and knees bent.
SIT_POSE = np.array([0.0, 0.0, -0.5236, 1.0472, 0.0, 0.5, 1.6, 0.0, 0.0, 0.0, 0.0, 0.5236, -1.0472, 0.0])


class _ActionBridge:
    """Lets the runner's duck take the action this environment was given."""

    def __init__(self):
        self.action = np.zeros(NUM_JOINTS, dtype=np.float32)

    def reset(self):
        self.action[:] = 0.0

    def act(self, obs61):
        return self.action


class WalkEnv(gym.Env):
    """One MicroDuck, 50 Hz joint control, random walking commands.

    terrain:          "flat" (open stage) or "vienna" (random spots on the race course:
                      washboard, hills and corners included).
    fallen_start:     probability of starting lying on the ground in a random pose.
    sit_start:        probability of starting sitting on the ground (checked after fallen_start).
    episode_s:        episode length in seconds (truncation).
    fixed_command:    (vx, vy, wz) to use instead of random commands (for evaluation).
    cmd_vx/vy/wz:     ranges of the random commands (default: the race's useful range).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, terrain="flat", fallen_start=0.2, sit_start=0.0, episode_s=10.0, fixed_command=None,
                 render_mode=None, cmd_vx=CMD_VX, cmd_vy=CMD_VY, cmd_wz=CMD_WZ):
        super().__init__()
        if terrain not in ("flat", "vienna"):
            raise ValueError("terrain must be 'flat' or 'vienna'")
        self.terrain = terrain
        self.fallen_start = float(fallen_start)
        self.sit_start = float(sit_start)
        self.max_steps = round(float(episode_s) / CTRL_DT)
        self.fixed_command = None if fixed_command is None else np.asarray(fixed_command, dtype=np.float64)
        self.render_mode = render_mode
        self.cmd_ranges = (tuple(cmd_vx), tuple(cmd_vy), tuple(cmd_wz))
        if terrain == "flat":
            self.event = load_event("got-a-talent")
            self._model = compile_stage(self.event, [("legs", Start(x=0.0, y=0.0, yaw_deg=0.0))], strip_visuals=False)
        else:
            self.event = load_event("vienna-ring-20m")
            self._model = compile_stage(self.event, [("legs", Start(x=-1.5, y=0.0, yaw_deg=0.0))], strip_visuals=False)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.Box(-LOW_LIMIT, LOW_LIMIT, shape=(NUM_JOINTS,), dtype=np.float32)
        self._bridge = _ActionBridge()
        self._renderer = None
        self._sim = None

    # ------------------------------------------------------------------ helpers
    def _draw_command(self):
        if self.fixed_command is not None:
            return self.fixed_command.copy()
        cmd = np.zeros(3)
        if self.np_random.random() > 0.15:          # 15 % of commands: stand still
            vx, vy, wz = self.cmd_ranges
            cmd[0] = self.np_random.uniform(*vx)
            cmd[1] = self.np_random.uniform(*vy) if self.np_random.random() < 0.3 else 0.0
            cmd[2] = self.np_random.uniform(*wz) if self.np_random.random() < 0.5 else 0.0
        return cmd

    def _cmd13(self):
        c = np.zeros(13)
        c[0:3] = self.command
        return c

    def _obs(self):
        duck = self._sim.ducks[0]
        return _observe(self._model, self._sim.data, self._adr, duck.last_action, self._cmd13(), duck.prev_qvel)

    def _place_on_course(self):
        """Move the duck to a random spot on the Vienna course, facing along the track."""
        data, a = self._sim.data, self._adr
        seg = int(self.np_random.integers(0, len(POINTS)))
        p0, p1 = POINTS[seg], POINTS[(seg + 1) % len(POINTS)]
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        xy = p0 + float(self.np_random.uniform(0.1, 0.9)) * (p1 - p0) + np.array([-u[1], u[0]]) * float(
            self.np_random.uniform(-0.8, 0.8))
        yaw = float(np.arctan2(u[1], u[0]) + self.np_random.uniform(-0.3, 0.3))
        cx, cy = float(data.qpos[a.free]), float(data.qpos[a.free + 1])
        data.qpos[a.free : a.free + 2] = xy
        data.qpos[a.free + 2] += height_at(*xy) - height_at(cx, cy)
        data.qpos[a.free + 3 : a.free + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        mujoco.mj_forward(self._model, data)
        return xy

    def _sit(self, xy, ground):
        """Put the duck in the sitting crouch (trunk upright, random heading, +-0.03 rad joint noise) and settle."""
        m, d, a = self._model, self._sim.data, self._adr
        duck = self._sim.ducks[0]
        yaw = float(self.np_random.uniform(-np.pi, np.pi))
        d.qpos[a.free + 3 : a.free + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        target = SIT_POSE + self.np_random.uniform(-0.03, 0.03, NUM_JOINTS)
        d.qpos[a.qpos] = target
        d.qpos[a.free : a.free + 3] = [xy[0], xy[1], ground + 0.12]
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        root = int(m.body_rootid[a.trunk])
        min_z = min(float(d.geom_xpos[g, 2]) for g in range(m.ngeom)
                    if int(m.body_rootid[m.geom_bodyid[g]]) == root and (m.geom_contype[g] or m.geom_conaffinity[g]))
        d.qpos[a.free + 2] += ground + 0.003 - min_z
        mujoco.mj_forward(m, d)
        for _ in range(100):                      # settle 0.5 s holding the sitting pose
            duck.servos.drive(d, target)
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        return (target - DEFAULT_POSE).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._bridge.reset()
        self.command = self._draw_command()
        sim_seed = int(self.np_random.integers(0, 2**31 - 1))
        self._sim, _ = _start(self.event, self._model, [self._bridge], [0.0], sim_seed, [np.zeros(13)])
        duck = self._sim.ducks[0]
        self._adr = duck.adr
        self._dof = int(self._model.jnt_dofadr[self._model.body_jntadr[self._adr.trunk]])
        xy, ground = (0.0, 0.0), 0.0
        if self.terrain == "vienna":
            xy = self._place_on_course()
            ground = height_at(*xy)
        start = (options or {}).get("start")
        if start is None:
            fallen = (options or {}).get("fallen", self.np_random.random() < self.fallen_start)
            start = "fallen" if fallen else ("sit" if self.np_random.random() < self.sit_start else "stand")
        duck.last_action[:] = 0.0
        if start == "fallen":
            drop_fallen(self._model, self._sim.data, self._adr, duck.servos, self.np_random, xy=xy, ground_z=ground)
        elif start == "sit":
            duck.last_action[:] = self._sit(xy, ground)
        fallen = start != "stand"
        duck.prev_qvel = self._sim.data.qvel[self._adr.dof].copy()
        self._steps = 0
        self._next_cmd_step = int(self.np_random.uniform(2.0, 5.0) / CTRL_DT)
        self._falls = 0
        self._tipped = 0
        self._was_fallen = bool(fallen)
        self._prev_action = np.zeros(NUM_JOINTS, dtype=np.float32)
        self._ground_xy, self._ground_z = None, 0.0
        return self._obs(), {"start": start, "fallen_start": start == "fallen", "command": self.command.copy()}

    def _ground_below(self):
        """Terrain height under the trunk (0 on flat ground), so height_m is the height above the ground."""
        if self.terrain != "vienna":
            return 0.0
        xy = self._sim.data.qpos[self._adr.free : self._adr.free + 2]
        if self._ground_xy is None or np.hypot(*(xy - self._ground_xy)) > 0.02:   # re-evaluate every 2 cm
            self._ground_xy, self._ground_z = xy.copy(), height_at(float(xy[0]), float(xy[1]))
        return self._ground_z

    def step(self, action):
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.shape != (NUM_JOINTS,):
            raise ValueError(f"action must have {NUM_JOINTS} elements")
        a = np.clip(np.nan_to_num(a, nan=0.0), -LOW_LIMIT, LOW_LIMIT)
        self._bridge.action = a
        self._sim.step([self._cmd13()])
        self._steps += 1
        data = self._sim.data

        rm = data.xmat[self._adr.trunk].reshape(3, 3)
        v_world = data.qvel[self._dof : self._dof + 3]
        v_body = rm.T @ v_world
        wz = float(data.qvel[self._dof + 5])
        upright_z = float(-rm[2, 2])
        height = float(data.qpos[self._adr.free + 2]) - self._ground_below()
        torque = data.qfrc_actuator[self._adr.dof]
        new_fall = False
        if not self._was_fallen:
            self._tipped = self._tipped + 1 if upright_z > FALL_GZ else 0
            if self._tipped >= 15:
                self._was_fallen, new_fall, self._tipped = True, True, 0
                self._falls += 1
        elif upright_z < -0.8 and height > STAND_HEIGHT:     # up again = upright AND standing tall
            self._was_fallen = False

        # Default reward (a suggestion): follow the command while upright; when down, pay for
        # standing up tall (trunk height counts only while upright).
        cmd = self.command
        if self._was_fallen:
            up = max(0.0, -upright_z)
            rew = 2.0 * up * float(np.clip((height - 0.04) / 0.07, 0.0, 1.0)) + 0.5 * up
        else:
            track_xy = np.exp(-float(np.sum((v_body[:2] - cmd[:2]) ** 2)) / 0.25)
            track_wz = np.exp(-(wz - cmd[2]) ** 2 / 1.0)
            rew = 1.0 * track_xy + 0.5 * track_wz + 0.2
        rew -= 0.002 * float(np.sum((a - self._prev_action) ** 2))
        rew -= 5.0 if new_fall else 0.0
        self._prev_action = a.copy()

        if self._steps >= self._next_cmd_step:
            self.command = self._draw_command()
            self._next_cmd_step = self._steps + int(self.np_random.uniform(2.0, 5.0) / CTRL_DT)

        terminated = bool(_reset_by_mujoco(data))
        truncated = self._steps >= self.max_steps and not terminated
        info = {
            "command": cmd.copy(),
            "vel_body": v_body.copy(),
            "yaw_rate": wz,
            "upright_z": upright_z,
            "height_m": height,
            "torque": np.asarray(torque).copy(),
            "fallen": bool(self._was_fallen),
            "falls": self._falls,
        }
        return self._obs(), float(rew), terminated, truncated, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self._model, height=432, width=640)
            self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        cam = mujoco.MjvCamera()
        p = self._sim.data.qpos[self._adr.free : self._adr.free + 3]
        cam.lookat[:] = [p[0], p[1], p[2]]
        cam.distance, cam.azimuth, cam.elevation = 1.0, 135.0, -20.0
        self._renderer.update_scene(self._sim.data, camera=cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
