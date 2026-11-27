"""WalkEnv on the GPU: thousands of ducks in parallel with MuJoCo Warp (NVIDIA GPU only).

384.195 Robot Learning, Tournament 1.

The same model, the same BAM XL330 servo model, the same 61 observations and the same start states as
env_lowlevel.WalkEnv, batched: every tensor has a leading dimension num_envs and lives on the GPU.

    env = GpuWalkEnv(num_envs=4096, terrain="flat", fallen_start=0.25)
    obs = env.reset()                                    # (N, 61) torch tensor on cuda
    obs, reward, terminated, truncated, info = env.step(actions)   # actions (N, 14), radians
    # finished environments reset themselves; info["final_*"] holds what they ended with

Start states (standing, sitting, fallen, flat or on the race course) come from a bank recorded with
the CPU WalkEnv (`python gpu_walk.py --make-bank`, cached in gpu_cache/), so both environments start
from exactly the same distribution. The physics runs in float32 on the GPU and float64 on the CPU:
single trajectories diverge, statistics agree. The race and the referee always run on the CPU, so
judge a GPU-trained policy on the CPU (WalkEnv, make evaluate) before you submit it.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arena.actuator import (ALPHA, DELAY_STEPS, DTHETA_STRIBECK, ERROR_GAIN, FRICTION_BASE, FRICTION_STRIBECK,
                            FRICTION_VISCOUS, KP_FW, KT, LOAD_EXTERNAL, LOAD_EXTERNAL_QUAD, LOAD_EXTERNAL_STRIBECK,
                            LOAD_MOTOR, LOAD_MOTOR_QUAD, LOAD_MOTOR_STRIBECK, MAX_CURRENT, MAX_PWM, R, VIN_DROP_GAIN,
                            VIN_MIN, VIN_NOMINAL)
from arena.constants import DEFAULT_POSE, DECIMATION, NUM_JOINTS
from env_lowlevel import CMD_VX, CMD_VY, CMD_WZ, FALL_GZ, STAND_HEIGHT, WalkEnv
from submission import LOW_LIMIT

CACHE = HERE / "gpu_cache"
RING = DELAY_STEPS[1] + 1
FRICTION_DOF = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)


# ============================================================================ start-state bank (CPU)
def _record(args):
    terrain, start, seed = args
    env = WalkEnv(terrain=terrain, fallen_start=0.0, fixed_command=(0.0, 0.0, 0.0))
    env.reset(seed=seed, options={"start": start})
    d, duck = env._sim.data, env._sim.ducks[0]
    s = duck.servos
    return dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), qacc_warmstart=d.qacc_warmstart.copy(), ctrl=d.ctrl.copy(),
                frictionloss=env._model.dof_frictionloss.copy(), ring=np.array(s.targets), prev_tau=s.prev_tau.copy(),
                prev_qvel=duck.prev_qvel.copy(), last_action=duck.last_action.copy(),
                fallen=float(start != "stand"))


def make_bank(terrain, n=1024, workers=16):
    """Record n start states of each kind (stand, sit, fallen) with the CPU WalkEnv."""
    CACHE.mkdir(exist_ok=True)
    jobs = [(terrain, start, 10_000 * k + i) for k, start in enumerate(("stand", "sit", "fallen")) for i in range(n)]
    with Pool(workers) as pool:
        states = pool.map(_record, jobs, chunksize=16)
    bank = {key: np.stack([s[key] for s in states]) for key in states[0]}
    bank["kind"] = np.repeat(np.arange(3), n)
    np.savez_compressed(CACHE / f"bank_{terrain}.npz", **bank)
    print(f"saved {CACHE / f'bank_{terrain}.npz'}: {len(states)} start states")


# ============================================================================ the GPU environment
def _servo_kernel():
    """The BAM XL330 servo drive of arena/actuator.py, batched: one thread per world, every duck in it."""
    import warp as wp

    @wp.kernel
    def drive(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), qfrc_bias: wp.array2d(dtype=float),
              qfrc_constraint: wp.array2d(dtype=float), qfrc_actuator: wp.array2d(dtype=float),
              nefc: wp.array(dtype=int), efc_type: wp.array2d(dtype=int), efc_id: wp.array2d(dtype=int),
              efc_force: wp.array2d(dtype=float), qposadr: wp.array(dtype=int), dofadr: wp.array(dtype=int),
              actadr: wp.array(dtype=int), target: wp.array2d(dtype=float), ring: wp.array3d(dtype=float),
              prev_tau: wp.array2d(dtype=float), frictionloss: wp.array2d(dtype=float), ctrl: wp.array2d(dtype=float),
              counter: wp.array(dtype=int), seed: int, friction_dof: int, nducks: int):
        w = wp.tid()
        nj = qposadr.shape[0] // nducks
        depth = ring.shape[1]
        state = wp.rand_init(seed, w * 1000003 + counter[w])
        counter[w] = counter[w] + 1
        for duck in range(nducks):
            j0 = duck * nj
            # push this substep's target into the delay ring (oldest first)
            for k in range(depth - 1):
                for j in range(j0, j0 + nj):
                    ring[w, k, j] = ring[w, k + 1, j]
            for j in range(j0, j0 + nj):
                ring[w, depth - 1, j] = target[w, j]
            lag = wp.randi(state, 3, 7)                      # uniform in {3, 4, 5, 6} substeps, per duck
            sag = float(0.0)
            for j in range(j0, j0 + nj):
                sag += wp.abs(prev_tau[w, j])
            vin = wp.max(VIN_NOMINAL - VIN_DROP_GAIN * sag, VIN_MIN)
            for j in range(j0, j0 + nj):
                dof = dofadr[j]
                q = qpos[w, qposadr[j]]
                dq = qvel[w, dof]
                duty = (ring[w, depth - 1 - lag, j] - q) * KP_FW * ERROR_GAIN
                center = KT * dq / vin
                span = R * MAX_CURRENT / vin
                duty = wp.clamp(duty, center - span, center + span)
                duty = wp.clamp(duty, -MAX_PWM, MAX_PWM)
                tau = KT * (vin * duty) / R - KT * KT * dq / R
                fric = float(0.0)
                for i in range(nefc[w]):
                    if efc_type[w, i] == friction_dof and efc_id[w, i] == dof:
                        fric += efc_force[w, i]
                ext = -qfrc_bias[w, dof] + qfrc_constraint[w, dof] - fric
                mot = qfrc_actuator[w, dof]
                s = wp.exp(-wp.pow(wp.abs(dq) / DTHETA_STRIBECK, ALPHA))
                fl = FRICTION_BASE + s * FRICTION_STRIBECK
                fl += wp.abs(ext * LOAD_EXTERNAL - mot * LOAD_MOTOR)
                fl += s * wp.abs(ext * LOAD_EXTERNAL_STRIBECK - mot * LOAD_MOTOR_STRIBECK)
                quad = LOAD_MOTOR_QUAD * mot * mot
                if wp.abs(mot) > wp.abs(ext):
                    quad = LOAD_EXTERNAL_QUAD * ext * ext
                frictionloss[w, dof] = fl + s * quad
                prev_tau[w, j] = tau
                ctrl[w, actadr[j]] = tau

    return drive


class GpuWalkEnv:
    """Batched WalkEnv on the GPU. Same arguments as env_lowlevel.WalkEnv, plus num_envs and device."""

    def __init__(self, num_envs=4096, terrain="flat", fallen_start=0.2, sit_start=0.0, episode_s=10.0,
                 fixed_command=None, cmd_vx=CMD_VX, cmd_vy=CMD_VY, cmd_wz=CMD_WZ, seed=0, device="cuda:0"):
        import warp as wp
        import mujoco_warp as mjw

        self.wp, self.mjw = wp, mjw
        wp.config.quiet = True
        wp.init()
        self.N, self.terrain, self.device = int(num_envs), terrain, torch.device(device)
        self.fallen_start, self.sit_start = float(fallen_start), float(sit_start)
        self.max_steps = round(float(episode_s) / 0.02)
        self.fixed_command = None if fixed_command is None else torch.tensor(fixed_command, dtype=torch.float32,
                                                                             device=self.device)
        self.cmd_ranges = torch.tensor([cmd_vx, cmd_vy, cmd_wz], dtype=torch.float32, device=self.device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.num_obs, self.num_actions = 61, NUM_JOINTS

        bank_file = CACHE / f"bank_{terrain}.npz"
        if not bank_file.exists():
            print(f"recording the start-state bank for terrain={terrain} on the CPU (once) ...", flush=True)
            make_bank(terrain)
        bank = np.load(bank_file)
        dev = self.device
        self.bank = {k: torch.as_tensor(bank[k], dtype=torch.float32, device=dev) for k in bank.files if k != "kind"}
        self.bank_kind = torch.as_tensor(bank["kind"], device=dev)

        cpu = WalkEnv(terrain=terrain, fallen_start=0.0)
        cpu.reset(seed=0, options={"start": "stand"})
        m, d, adr = cpu._model, cpu._sim.data, cpu._adr
        self.adr = adr
        m.dof_damping[adr.dof] = FRICTION_VISCOUS
        self.mjm = m
        self.wm = mjw.put_model(m)
        self.wd = mjw.put_data(m, d, nworld=self.N, nconmax=48, njmax=192)
        try:
            self.wm.opt.warn_overflow = 0
        except Exception:
            pass
        fl = np.tile(m.dof_frictionloss, (self.N, 1)).astype(np.float32)
        self.wm.dof_frictionloss = wp.array(fl, dtype=float)

        T = wp.to_torch
        self.qpos, self.qvel = T(self.wd.qpos), T(self.wd.qvel)
        self.qacc_warmstart, self.ctrl = T(self.wd.qacc_warmstart), T(self.wd.ctrl)
        self.xmat, self.sensordata = T(self.wd.xmat), T(self.wd.sensordata)
        self.qfrc_actuator = T(self.wd.qfrc_actuator)
        self.frictionloss = T(self.wm.dof_frictionloss)

        N = self.N
        self.target_wp = wp.zeros((N, NUM_JOINTS), dtype=float)
        self.ring_wp = wp.zeros((N, RING, NUM_JOINTS), dtype=float)
        self.prev_tau_wp = wp.zeros((N, NUM_JOINTS), dtype=float)
        self.counter_wp = wp.zeros(N, dtype=int)
        self.target, self.ring, self.prev_tau = T(self.target_wp), T(self.ring_wp), T(self.prev_tau_wp)
        self.qposadr_wp = wp.array(adr.qpos.astype(np.int32), dtype=int)
        self.dofadr_wp = wp.array(adr.dof.astype(np.int32), dtype=int)
        self.actadr_wp = wp.array(adr.act.astype(np.int32), dtype=int)
        self.jq = torch.as_tensor(adr.qpos, device=dev)
        self.jd = torch.as_tensor(adr.dof, device=dev)
        self.free, self.trunk, self.gyro = int(adr.free), int(adr.trunk), int(adr.gyro)
        self.dof0 = int(m.jnt_dofadr[m.body_jntadr[adr.trunk]])
        self.default_pose = torch.as_tensor(DEFAULT_POSE, dtype=torch.float32, device=dev)
        self._drive = _servo_kernel()
        self._seed = int(seed) * 7919 + 1

        self.prev_qvel = torch.zeros(N, NUM_JOINTS, device=dev)
        self.last_action = torch.zeros(N, NUM_JOINTS, device=dev)
        self.command = torch.zeros(N, 3, device=dev)
        self.steps = torch.zeros(N, dtype=torch.long, device=dev)
        self.next_cmd = torch.zeros(N, dtype=torch.long, device=dev)
        self.was_fallen = torch.zeros(N, dtype=torch.bool, device=dev)
        self.tipped = torch.zeros(N, dtype=torch.long, device=dev)
        self.falls = torch.zeros(N, dtype=torch.long, device=dev)
        self._height_map()
        self._graph = None

    # ------------------------------------------------------------------ helpers
    def _height_map(self):
        """Ground height under the duck: 0 on flat ground, a 2 cm grid of the race course otherwise."""
        if self.terrain != "vienna":
            self.hmap = None
            return
        from arena.vienna_terrain import POINTS, height_at

        lo, hi = POINTS.min(0) - 1.5, POINTS.max(0) + 1.5
        self.h_lo, self.h_res = torch.tensor(lo, dtype=torch.float32, device=self.device), 0.02
        nx, ny = int((hi[0] - lo[0]) / 0.02) + 2, int((hi[1] - lo[1]) / 0.02) + 2
        cache = CACHE / "heightmap_vienna.npy"
        if cache.exists():
            grid = np.load(cache)
        else:
            xs, ys = lo[0] + 0.02 * np.arange(nx), lo[1] + 0.02 * np.arange(ny)
            grid = np.array([[height_at(x, y) for y in ys] for x in xs], dtype=np.float32)
            CACHE.mkdir(exist_ok=True)
            np.save(cache, grid)
        self.hmap = torch.as_tensor(grid, device=self.device)

    def _ground(self, xy):
        if self.hmap is None:
            return torch.zeros(xy.shape[0], device=self.device)
        g = (xy - self.h_lo) / self.h_res
        i = g.floor().long()
        f = g - i
        i0 = i[:, 0].clamp(0, self.hmap.shape[0] - 2)
        i1 = i[:, 1].clamp(0, self.hmap.shape[1] - 2)
        h = self.hmap
        a = h[i0, i1] * (1 - f[:, 0]) + h[i0 + 1, i1] * f[:, 0]
        b = h[i0, i1 + 1] * (1 - f[:, 0]) + h[i0 + 1, i1 + 1] * f[:, 0]
        return a * (1 - f[:, 1]) + b * f[:, 1]

    def _draw_commands(self, mask):
        n = int(mask.sum())
        if n == 0:
            return
        if self.fixed_command is not None:
            self.command[mask] = self.fixed_command
            return
        r = lambda *s: torch.rand(*s, device=self.device, generator=self.gen)
        lo, hi = self.cmd_ranges[:, 0], self.cmd_ranges[:, 1]
        c = lo + (hi - lo) * r(n, 3)
        c[:, 1] *= (r(n) < 0.3).float()
        c[:, 2] *= (r(n) < 0.5).float()
        c *= (r(n, 1) > 0.15).float()                         # 15 % of commands: stand still
        self.command[mask] = c

    def _drive_launch(self):
        wd = self.wd
        self.wp.launch(self._drive, dim=self.N, inputs=[
            wd.qpos, wd.qvel, wd.qfrc_bias, wd.qfrc_constraint, wd.qfrc_actuator, wd.nefc, wd.efc.type, wd.efc.id,
            wd.efc.force, self.qposadr_wp, self.dofadr_wp, self.actadr_wp, self.target_wp, self.ring_wp,
            self.prev_tau_wp, self.wm.dof_frictionloss, wd.ctrl, self.counter_wp, self._seed, FRICTION_DOF, 1])

    def _physics(self):
        """One control step: 4 x (servos, mj_step), servos once more, forward. Recorded once as a CUDA graph."""
        wp, mjw = self.wp, self.mjw
        if self._graph is None:
            for _ in range(2):                                # compile every kernel before capturing
                for _ in range(DECIMATION):
                    self._drive_launch()
                    mjw.step(self.wm, self.wd)
                self._drive_launch()
                mjw.forward(self.wm, self.wd)
            with wp.ScopedCapture() as cap:
                for _ in range(DECIMATION):
                    self._drive_launch()
                    mjw.step(self.wm, self.wd)
                self._drive_launch()
                mjw.forward(self.wm, self.wd)
            self._graph = cap.graph
            with wp.ScopedCapture() as cap:
                mjw.forward(self.wm, self.wd)
            self._fwd_graph = cap.graph
        wp.capture_launch(self._graph)

    def _reset_envs(self, mask):
        """Copy random bank states of the right kind into the finished environments."""
        idx = mask.nonzero().squeeze(1)
        n = idx.numel()
        if n == 0:
            return
        r = torch.rand(n, device=self.device, generator=self.gen)
        kind = torch.where(r < self.fallen_start, 2, torch.where(r < self.fallen_start + (1 - self.fallen_start)
                                                                    * self.sit_start, 1, 0))
        counts = torch.bincount(self.bank_kind, minlength=3)
        starts = torch.cumsum(counts, 0) - counts
        pick = starts[kind] + (torch.rand(n, device=self.device, generator=self.gen) * counts[kind]).long()
        b = self.bank
        self.qpos[idx] = b["qpos"][pick]
        self.qvel[idx] = b["qvel"][pick]
        self.qacc_warmstart[idx] = b["qacc_warmstart"][pick]
        self.ctrl[idx] = b["ctrl"][pick]
        self.frictionloss[idx] = b["frictionloss"][pick]
        self.ring[idx] = b["ring"][pick]
        self.prev_tau[idx] = b["prev_tau"][pick]
        self.prev_qvel[idx] = b["prev_qvel"][pick]
        self.last_action[idx] = b["last_action"][pick]
        self.was_fallen[idx] = b["fallen"][pick] > 0.5
        self.steps[idx], self.tipped[idx], self.falls[idx] = 0, 0, 0
        self._draw_commands(mask)
        u = torch.rand(n, device=self.device, generator=self.gen)
        self.next_cmd[idx] = (100 + 150 * u).long()           # 2-5 s
        self.wp.capture_launch(self._fwd_graph)

    def _obs(self):
        N = self.N
        rot = self.xmat[:, self.trunk].reshape(N, 3, 3)
        obs = torch.zeros(N, 61, device=self.device)
        obs[:, 0:3] = self.sensordata[:, self.gyro:self.gyro + 3]
        obs[:, 3:6] = -rot[:, 2, :]                           # R^T @ (0, 0, -1)
        obs[:, 6:20] = self.qpos[:, self.jq] - self.default_pose
        obs[:, 20:34] = self.prev_qvel
        obs[:, 34:48] = self.last_action
        obs[:, 48:51] = self.command
        return obs

    # ------------------------------------------------------------------ API
    def reset(self):
        self._physics()                                      # build the graphs
        self._reset_envs(torch.ones(self.N, dtype=torch.bool, device=self.device))
        # stagger the episodes, so that the environments do not all time out in the same step
        self.steps = torch.randint(0, self.max_steps, (self.N,), device=self.device, generator=self.gen)
        self.next_cmd = self.steps + (100 + 150 * torch.rand(self.N, device=self.device, generator=self.gen)).long()
        return self._obs()

    def step(self, actions):
        a = torch.clamp(torch.nan_to_num(actions.to(self.device, torch.float32)), -LOW_LIMIT, LOW_LIMIT)
        cmd = self.command.clone()
        prev_action = self.last_action
        self.prev_qvel = self.qvel[:, self.jd].clone()
        self.last_action = a
        self.target.copy_(self.default_pose + a)
        self._physics()
        self.steps += 1

        N = self.N
        rot = self.xmat[:, self.trunk].reshape(N, 3, 3)
        v_world = self.qvel[:, self.dof0:self.dof0 + 3]
        v_body = torch.einsum("nji,nj->ni", rot, v_world)
        wz = self.qvel[:, self.dof0 + 5]
        upright_z = -rot[:, 2, 2]
        height = self.qpos[:, self.free + 2] - self._ground(self.qpos[:, self.free:self.free + 2])
        torque = self.qfrc_actuator[:, self.jd].clone()
        up_now = ~self.was_fallen
        self.tipped = torch.where(up_now & (upright_z > FALL_GZ), self.tipped + 1, torch.zeros_like(self.tipped))
        new_fall = up_now & (self.tipped >= 15)
        self.falls += new_fall.long()
        self.tipped[new_fall] = 0
        got_up = self.was_fallen & (upright_z < -0.8) & (height > STAND_HEIGHT)
        self.was_fallen = (self.was_fallen | new_fall) & ~got_up

        # the default reward of WalkEnv (a suggestion)
        up = torch.clamp(-upright_z, min=0.0)
        r_down = 2.0 * up * torch.clamp((height - 0.04) / 0.07, 0.0, 1.0) + 0.5 * up
        track_xy = torch.exp(-((v_body[:, :2] - cmd[:, :2]) ** 2).sum(1) / 0.25)
        track_wz = torch.exp(-(wz - cmd[:, 2]) ** 2)
        r_up = track_xy + 0.5 * track_wz + 0.2
        reward = (torch.where(self.was_fallen, r_down, r_up) - 0.002 * ((a - prev_action) ** 2).sum(1)
                  - 5.0 * new_fall.float())

        due = self.steps >= self.next_cmd
        if due.any():
            self._draw_commands(due)
            u = torch.rand(int(due.sum()), device=self.device, generator=self.gen)
            self.next_cmd[due] = self.steps[due] + (100 + 150 * u).long()

        terminated = ~torch.isfinite(self.qpos).all(1) | ~torch.isfinite(self.qvel).all(1)
        truncated = (self.steps >= self.max_steps) & ~terminated
        info = {"command": cmd, "vel_body": v_body, "yaw_rate": wz, "upright_z": upright_z, "height_m": height,
                "torque": torque, "fallen": self.was_fallen.clone(), "new_fall": new_fall, "falls": self.falls.clone()}
        done = terminated | truncated
        obs = self._obs()
        if done.any():
            info["final_obs"] = obs.clone()
            self._reset_envs(done)
            obs = self._obs()
        return obs, reward, terminated, truncated, info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--make-bank", action="store_true", help="record the start-state banks (flat and vienna)")
    p.add_argument("--n", type=int, default=1024, help="start states of each kind")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    if args.make_bank:
        for terrain in ("flat", "vienna"):
            make_bank(terrain, args.n, args.workers)
