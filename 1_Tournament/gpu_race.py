"""ViennaTournamentEnv on the GPU: thousands of 4-duck races in parallel with MuJoCo Warp (NVIDIA GPU only).

384.195 Robot Learning, Tournament 1.

The same race as env_tournament.ViennaTournamentEnv, batched: the same model, servo model, lanes, penalty
rules, takedown blame, practice ducks (tactics, pure-pursuit steering, keyframe get-up, the BAD ducks'
practice shove) and the same 16 high-level observations. Every tensor has a leading dimension num_envs.

    env = GpuRaceEnv(num_envs=1024, low_level=my_walker)            # my_walker: torch module 61 -> 14
    obs = env.reset()                                               # (N, 16), on the GPU
    obs, reward, terminated, truncated, info = env.step(actions)    # actions (N, 3) in [-1, 1]

One env step = one high-level decision = 10 control steps (0.2 s). Finished races reset themselves.
Opponents: "clean", "bad3", "bad4" (the practice ducks) or TorchTeam(high, low) (torch modules).

The physics runs in float32 here and float64 in the referee: single races differ, statistics agree.
The referee races on the CPU, so judge a GPU-trained policy with make evaluate before you submit it.
"""
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arena.actuator import FRICTION_VISCOUS
from arena.constants import DECIMATION, DEFAULT_POSE, NUM_JOINTS
from arena.recovery import (BACK_ROLL_L_KFS, BACK_ROLL_R_KFS, BELLY_TO_SIT_KFS, KF_INTERP_STEPS,
                            LEFT_SIDE_TO_BELLY_KFS, RIGHT_SIDE_TO_BELLY_KFS)
from arena.vienna_terrain import HEIGHTS, MITERS, POINTS, TRACK
from env_tournament import (BOTS, DECISION_STRIDE, MAX_RACE_S, PRACTICE_FIELD, TACTIC_STRIDE, UPRIGHT_GZ,
                            UPRIGHT_STEPS, ViennaRace)
from gpu_walk import FRICTION_DOF, RING, _servo_kernel
from submission import LOW_LIMIT
from walker_net import WalkerMLP

D = 4                      # ducks per race
DT = 0.02
PEN = TRACK["penalties"]


@dataclass
class TorchTeam:
    """An opponent team on the GPU: high (16 -> 3, actions in [-1, 1]) and low (61 -> 14) torch modules."""
    high: torch.nn.Module
    low: torch.nn.Module
    name: str = "team"


def _contact_kernel():
    import warp as wp

    @wp.kernel
    def contacts(nacon: wp.array(dtype=int), worldid: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i),
                 force: wp.array(dtype=wp.spatial_vector), owners: wp.array(dtype=int), city: wp.array(dtype=int),
                 qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), free: wp.array(dtype=int),
                 dof0: wp.array(dtype=int), lane_viol: wp.array2d(dtype=int), time: wp.array(dtype=float),
                 flags: wp.array2d(dtype=int), impulse: wp.array2d(dtype=float), last_att: wp.array2d(dtype=int),
                 last_hit_t: wp.array2d(dtype=float), dt: float):
        c = wp.tid()
        if c >= nacon[0]:
            return
        w = worldid[c]
        g1 = geom[c][0]
        g2 = geom[c][1]
        a = owners[g1]
        b = owners[g2]
        ok = (a >= 0 and city[g2] == 1) or (b >= 0 and city[g1] == 1) or (a >= 0 and b >= 0 and a != b)
        if not ok:
            return
        f = force[c]
        strength = wp.sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2])
        if strength < 1.0e-6:
            return
        if a >= 0:
            if b >= 0:
                wp.atomic_max(flags, w, a, 2)
            else:
                wp.atomic_max(flags, w, a, 1)
            wp.atomic_add(impulse, w, a, strength * dt)
        if b >= 0:
            if a >= 0:
                wp.atomic_max(flags, w, b, 2)
            else:
                wp.atomic_max(flags, w, b, 1)
            wp.atomic_add(impulse, w, b, strength * dt)
        if a >= 0 and b >= 0 and a != b:
            att = a
            vic = b
            if lane_viol[w, a] != lane_viol[w, b]:
                if lane_viol[w, b] == 1:
                    att = b
                    vic = a
            else:
                pax = qpos[w, free[a]]
                pay = qpos[w, free[a] + 1]
                pbx = qpos[w, free[b]]
                pby = qpos[w, free[b] + 1]
                dvx = qvel[w, dof0[a]] - qvel[w, dof0[b]]
                dvy = qvel[w, dof0[a] + 1] - qvel[w, dof0[b] + 1]
                if dvx * (pbx - pax) + dvy * (pby - pay) < 0.0:
                    att = b
                    vic = a
            last_att[w, vic] = att
            last_hit_t[w, vic] = time[w]

    return contacts


class _Course:
    """PolygonLap for 4 lanes, batched over (N, 4)."""

    def __init__(self, course, race_dist, device):
        f = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32, device=device)
        pts = np.asarray(course.waypoints_m, dtype=float)
        P = len(pts)
        ends = np.roll(pts, -1, axis=0)
        vec = ends - pts
        lengths = np.linalg.norm(vec, axis=1)
        units = vec / lengths[:, None]
        lat = np.asarray(TRACK["start_lateral_m"], dtype=float)
        targets = pts[None] + MITERS[None] * lat[:, None, None]                   # (4, P, 2)
        tvec = np.roll(targets, -1, axis=1) - targets
        tlen = np.linalg.norm(tvec, axis=2)
        tunit = tvec / tlen[..., None]
        tsurf = np.hypot(tlen, (np.roll(HEIGHTS, -1) - HEIGHTS)[None])
        normals = []
        for i in range(P):
            n = units[0].copy() if i == P - 1 else units[i] + units[(i + 1) % P]
            normals.append(n / np.linalg.norm(n))
        self.P, self.width, self.half = P, float(course.width_m), float(TRACK.get("lane_half_width_m", 0.26))
        self.total = float(race_dist)
        self.lat = f(lat)
        self.pts, self.ends, self.units, self.lengths = f(pts), f(ends), f(units), f(lengths)
        self.normals = f(np.array(normals))
        self.targets, self.tunit, self.tlen = f(targets), f(tunit), f(tlen)
        self.tends = f(np.roll(targets, -1, axis=1))
        self.cum = f(np.concatenate([np.zeros((4, 1)), np.cumsum(tsurf, axis=1)], axis=1))   # (4, P+1)
        self.tsurf = f(tsurf)
        self.miters = f(MITERS)
        hw = float(course.width_m) / 2
        left, right = pts + MITERS * hw, pts - MITERS * hw                        # PolygonLap.track_quads
        self.quads = f(np.stack([right, np.roll(right, -1, axis=0), np.roll(left, -1, axis=0), left], axis=1))
        nxt = np.roll(units, -1, axis=0)
        turn = units[:, 0] * nxt[:, 1] - units[:, 1] * nxt[:, 0]
        self.gate_r = f(hw * np.linalg.norm(np.roll(MITERS, -1, axis=0), axis=1))   # PolygonLap.gate_radius
        self.gate_outer = f(np.where(np.abs(turn) > 1e-6, np.sign(turn), 0.0))      # PolygonLap.gate_outer
        self.next_miters = f(np.roll(MITERS, -1, axis=0))

    def _lane(self, x):                       # broadcast a (4, ...) lane table to (N, 4, ...)
        return x.unsqueeze(0)

    def route_s(self, p, seg):
        """Distance along the lane route (surface length) of position p (N, 4, 2) on segment seg (N, 4)."""
        i = seg.clamp(max=self.P - 1)
        lane = torch.arange(4, device=p.device).expand_as(i)
        t0, u, L = self.targets[lane, i], self.tunit[lane, i], self.tlen[lane, i]
        along = ((p - t0) * u).sum(-1).clamp(min=0) .minimum(L)
        return self.cum[lane, i] + along / L * self.tsurf[lane, i]

    def deviations(self, p):
        """(offtrack, lane deviation) for positions (N, 4, 2)."""
        a, b = self.quads, self.quads.roll(-1, dims=1)                          # (P, 4, 2)
        q = p[..., None, None, :]                                                # (N, 4, 1, 1, 2)
        cr = (b[..., 0] - a[..., 0]) * (q[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (q[..., 0] - a[..., 0])
        off = ~(((cr >= -1e-6).all(-1)) | ((cr <= 1e-6).all(-1))).any(-1)
        dl = p.unsqueeze(2) - self.targets.unsqueeze(0)                          # (N, 4, P, 2)
        lproj = (dl * self.tunit.unsqueeze(0)).sum(-1).clamp(min=0).minimum(self.tlen.unsqueeze(0))
        lnear = self.targets.unsqueeze(0) + lproj.unsqueeze(-1) * self.tunit.unsqueeze(0)
        dev = (p.unsqueeze(2) - lnear).norm(dim=-1).min(-1).values
        return off, dev

    def lateral_and_heading(self, p, yaw, seg):
        i = seg.clamp(max=self.P - 1)
        lane = torch.arange(4, device=p.device).expand_as(i)
        u = self.tunit[lane, i]
        t0 = self.targets[lane, i]
        lat = (p - t0)[..., 0] * -u[..., 1] + (p - t0)[..., 1] * u[..., 0]
        desired = torch.atan2(u[..., 1], u[..., 0])
        head = torch.atan2(torch.sin(desired - yaw), torch.cos(desired - yaw))
        return lat, head


def _kf_table(device):
    sets = [BELLY_TO_SIT_KFS, LEFT_SIDE_TO_BELLY_KFS, RIGHT_SIDE_TO_BELLY_KFS, BACK_ROLL_L_KFS, BACK_ROLL_R_KFS]
    table = np.zeros((len(sets), 6, NUM_JOINTS))
    lens = []
    for k, s in enumerate(sets):
        lens.append(len(s))
        for j, q in enumerate(s):
            table[k, j] = q
    return (torch.as_tensor(table, dtype=torch.float32, device=device),
            torch.as_tensor(lens, dtype=torch.long, device=device))


class GpuRaceEnv:
    """Batched ViennaTournamentEnv. low_level: torch module (61 -> 14) for your duck."""

    def __init__(self, num_envs=1024, low_level=None, opponents=PRACTICE_FIELD, lane="random",
                 max_race_s=MAX_RACE_S, practice_shove=True, seed=0, device="cuda:0", bank_rounds=2):
        import warp as wp
        import mujoco_warp as mjw

        self.wp, self.mjw = wp, mjw
        wp.config.quiet = True
        wp.init()
        self.N, self.device = int(num_envs), torch.device(device)
        dev = self.device
        self.num_obs, self.num_actions = 16, 3
        self.max_steps = round(float(max_race_s) / DT)
        self.practice_shove = bool(practice_shove)
        self.lane_mode = lane
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self._seed = int(seed) * 7919 + 3

        # ---- policies: your low level, the practice ducks' gaits and tactics, opposing teams
        if low_level is None:
            low_level = WalkerMLP.from_onnx(HERE / "checkpoints" / "base_walker.onnx")
        self.low = low_level.to(dev).eval()
        ck = HERE / "checkpoints"
        self.bot_walkers = [WalkerMLP.from_onnx(ck / BOTS[k][0]).to(dev).eval() for k in ("clean", "bad3", "bad4")]
        tac = np.load(ck / "opponents_tactics.npz")
        self.tactics = []
        for row in range(4):
            self.tactics.append([(torch.as_tensor(tac[f"d{row}_w{i}"], device=dev),
                                  torch.as_tensor(tac[f"d{row}_b{i}"], device=dev)) for i in range(3)])
        opponents = list(opponents)
        assert len(opponents) == 3, "three opponents, one per other lane"
        self.teams = [o for o in opponents if isinstance(o, TorchTeam)]
        for t in self.teams:
            t.high.to(dev).eval()
            t.low.to(dev).eval()
        # opponent code per opponent slot: 0 clean, 1 bad3, 2 bad4, 10 + team index
        self.opp_code = []
        for o in opponents:
            if isinstance(o, TorchTeam):
                self.opp_code.append(10 + self.teams.index(o))
            else:
                self.opp_code.append({"clean": 0, "bad3": 1, "bad4": 2}[o])

        # ---- the race model on the GPU (the CPU ViennaRace builds it)
        cpu = ViennaRace(["clean", "clean", "clean", "clean"])
        cpu.reset(0)
        m, d = cpu._model, cpu._sim.data
        self.event, self.starts = cpu.event, cpu.starts
        self.course = _Course(cpu.event.course, cpu.race_dist, dev)
        self.fall_steps = cpu._fall_steps
        self.fall_gz = float(cpu.event.termination.fall_gravity_z)
        self.base_cmd = torch.as_tensor(np.asarray(cpu._base_cmd), dtype=torch.float32, device=dev)
        adrs = cpu._adrs
        for a in adrs:
            m.dof_damping[a.dof] = FRICTION_VISCOUS
        self.mjm = m
        mujoco.mj_resetDataKeyframe(m, d, adrs[0].stand_key)
        mujoco.mj_forward(m, d)
        self.key_qpos = torch.as_tensor(d.qpos.copy(), dtype=torch.float32, device=dev)
        self.wm = mjw.put_model(m)
        self.wd = mjw.put_data(m, d, nworld=self.N, nconmax=96, njmax=640)
        try:
            self.wm.opt.warn_overflow = 0
        except Exception:
            pass
        fl = np.tile(m.dof_frictionloss, (self.N, 1)).astype(np.float32)
        self.wm.dof_frictionloss = wp.array(fl, dtype=float)

        T = wp.to_torch
        self.qpos, self.qvel = T(self.wd.qpos), T(self.wd.qvel)
        self.qacc_warmstart, self.ctrl, self.time = T(self.wd.qacc_warmstart), T(self.wd.ctrl), T(self.wd.time)
        self.xmat, self.sensordata = T(self.wd.xmat), T(self.wd.sensordata)
        self.frictionloss = T(self.wm.dof_frictionloss)

        J = NUM_JOINTS
        self.jq = torch.as_tensor(np.stack([a.qpos for a in adrs]), device=dev)        # (4, 14)
        self.jd = torch.as_tensor(np.stack([a.dof for a in adrs]), device=dev)
        self.free = torch.as_tensor([a.free for a in adrs], device=dev)
        self.trunk = torch.as_tensor([a.trunk for a in adrs], device=dev)
        self.gyro = torch.as_tensor([a.gyro for a in adrs], device=dev)
        self.dof0 = torch.as_tensor([int(m.jnt_dofadr[m.body_jntadr[a.trunk]]) for a in adrs], device=dev)
        self.target_wp = wp.zeros((self.N, D * J), dtype=float)
        self.ring_wp = wp.zeros((self.N, RING, D * J), dtype=float)
        self.prev_tau_wp = wp.zeros((self.N, D * J), dtype=float)
        self.counter_wp = wp.zeros(self.N, dtype=int)
        self.target, self.ring, self.prev_tau = T(self.target_wp), T(self.ring_wp), T(self.prev_tau_wp)
        cat = lambda key: np.concatenate([getattr(a, key) for a in adrs]).astype(np.int32)
        self.qposadr_wp, self.dofadr_wp, self.actadr_wp = (wp.array(cat(k), dtype=int) for k in ("qpos", "dof", "act"))
        self._drive = _servo_kernel()

        # contacts: which duck owns a geom, which geoms are buildings
        roots = {int(a.trunk): k for k, a in enumerate(adrs)}
        owners = np.array([roots.get(int(m.body_rootid[b]), -1) for b in m.geom_bodyid], dtype=np.int32)
        city = np.array([(m.geom(i).name or "").startswith("city_") for i in range(m.ngeom)], dtype=np.int32)
        self.owners_wp, self.city_wp = wp.array(owners, dtype=int), wp.array(city, dtype=int)
        self.free_wp = wp.array(np.array([a.free for a in adrs], dtype=np.int32), dtype=int)
        self.dof0_wp = wp.array(self.dof0.cpu().numpy().astype(np.int32), dtype=int)
        self.flags_wp = wp.zeros((self.N, D), dtype=int)
        self.impulse_wp = wp.zeros((self.N, D), dtype=float)
        self.last_att_wp = wp.zeros((self.N, D), dtype=int)
        self.last_hit_wp = wp.zeros((self.N, D), dtype=float)
        self.lane_viol_wp = wp.zeros((self.N, D), dtype=int)
        self.flags, self.impulse = T(self.flags_wp), T(self.impulse_wp)
        self.last_att, self.last_hit = T(self.last_att_wp), T(self.last_hit_wp)
        self.lane_viol_i = T(self.lane_viol_wp)
        self.contact_ids = wp.array(np.arange(self.wd.naconmax, dtype=np.int32), dtype=wp.int32)
        self.cforce = wp.zeros(self.wd.naconmax, dtype=wp.spatial_vector)
        self._contacts = _contact_kernel()

        self.default_pose = torch.as_tensor(DEFAULT_POSE, dtype=torch.float32, device=dev)
        self.kf, self.kf_len = _kf_table(dev)
        self._alloc_state()
        self._graph = None
        self._build_bank(bank_rounds)

    # ================================================================== state
    def _alloc_state(self):
        N, dev, J = self.N, self.device, NUM_JOINTS
        z = lambda *s, dtype=torch.float32: torch.zeros(*s, dtype=dtype, device=dev)
        self.lane = z(N, dtype=torch.long)
        self.code = z(N, D, dtype=torch.long)             # -1 learner, 0..2 bots, 10+ teams
        self.prev_qvel, self.last_action = z(N, D, J), z(N, D, J)
        self.cmd = z(N, D, 3)                             # high-level commands (learner, teams)
        self.bot_vx, self.bot_ls = z(N, D), z(N, D)
        self.bot_strike, self.bot_has_strike = z(N, D), z(N, D, dtype=torch.bool)
        self.running = z(N, D, dtype=torch.bool)
        self.finish_time = z(N, D)
        self.status_fall = z(N, D, dtype=torch.bool)
        self.tipped, self.upright_steps = z(N, D, dtype=torch.long), z(N, D, dtype=torch.long)
        self.falls = z(N, D, dtype=torch.long)
        self.fallen = z(N, D, dtype=torch.bool)
        self.grace, self.shove_cd = z(N, D, dtype=torch.long), z(N, D, dtype=torch.long)
        # bot recovery state machine: 0 idle, 1 select, 2 kf_roll, 3 kf_belly, 4 stabilize
        self.rec_phase, self.rec_set = z(N, D, dtype=torch.long), z(N, D, dtype=torch.long)
        self.rec_kf, self.rec_step = z(N, D, dtype=torch.long), z(N, D, dtype=torch.long)
        self.rec_stab, self.rec_attempts = z(N, D, dtype=torch.long), z(N, D, dtype=torch.long)
        self.rec_q0 = z(N, D, J)
        # laps and costs
        self.seg, self.prev_p = z(N, D, dtype=torch.long), z(N, D, 2)
        self.start_route, self.progress = z(N, D), z(N, D)
        self.finished, self.offtrack, self.out_of_lane = (z(N, D, dtype=torch.bool) for _ in range(3))
        self.total_pen, self.lane_pen = z(N, D), z(N, D)
        self.events, self.quiet, self.takedowns = (z(N, D, dtype=torch.long) for _ in range(3))
        self.step_count = z(N, dtype=torch.long)

    # ================================================================== physics
    def _drive_launch(self):
        wd = self.wd
        self.wp.launch(self._drive, dim=self.N, inputs=[
            wd.qpos, wd.qvel, wd.qfrc_bias, wd.qfrc_constraint, wd.qfrc_actuator, wd.nefc, wd.efc.type, wd.efc.id,
            wd.efc.force, self.qposadr_wp, self.dofadr_wp, self.actadr_wp, self.target_wp, self.ring_wp,
            self.prev_tau_wp, self.wm.dof_frictionloss, wd.ctrl, self.counter_wp, self._seed, FRICTION_DOF, D])

    def _physics(self):
        wp, mjw = self.wp, self.mjw
        if self._graph is None:
            for _ in range(2):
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
            with wp.ScopedCapture() as cap:
                self._drive_launch()
                mjw.forward(self.wm, self.wd)
            self._drive_fwd_graph = cap.graph
        wp.capture_launch(self._graph)

    # ================================================================== geometry helpers
    def _poses(self):
        N = self.N
        p = self.qpos[:, self.free.unsqueeze(1) + torch.arange(2, device=self.device)]        # (N, 4, 2)
        rot = self.xmat[:, self.trunk].reshape(N, D, 3, 3)
        yaw = torch.atan2(rot[..., 1, 0], rot[..., 0, 0])
        return p, yaw, rot

    def _obs61(self, rot):
        """The 61 low-level observations of every duck, (N, 4, 61), with its 13-number command."""
        N = self.N
        o = torch.zeros(N, D, 61, device=self.device)
        o[..., 0:3] = self.sensordata[:, self.gyro.unsqueeze(1) + torch.arange(3, device=self.device)]
        o[..., 3:6] = -rot[..., 2, :]
        o[..., 6:20] = self.qpos[:, self.jq] - self.default_pose
        o[..., 20:34] = self.prev_qvel
        o[..., 34:48] = self.last_action
        o[..., 48:61] = self.command13
        return o

    def _nearest(self, k_mask_fn, p, yaw, cand):
        """Body-frame (fwd, left, dist)/2.5 from every duck to its nearest candidate duck. cand: (N, 4, 4) bool."""
        dp = p.unsqueeze(1) - p.unsqueeze(2)                                     # dp[n, k, j] = p_j - p_k
        dist = dp.norm(dim=-1)
        dist = torch.where(cand, dist, torch.full_like(dist, 1e9))
        j = dist.argmin(-1)                                                      # (N, 4)
        has = cand.any(-1)
        dpj = torch.gather(dp, 2, j[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        c, s = torch.cos(yaw), torch.sin(yaw)
        rf = (dpj[..., 0] * c + dpj[..., 1] * s) / 2.5
        rl = (-dpj[..., 0] * s + dpj[..., 1] * c) / 2.5
        dd = dpj.norm(dim=-1) / 2.5
        out = torch.stack([rf.clamp(-1, 1), rl.clamp(-1, 1), dd.clamp(0, 1)], -1)
        none = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        return torch.where(has.unsqueeze(-1), out, none)

    def _observe16(self, p, yaw, rot):
        """The 16 high-level observations of every duck, (N, 4, 16)."""
        lat, head = self.course.lateral_and_heading(p, yaw, self.seg)
        v = self.qvel[:, self.dof0.unsqueeze(1) + torch.arange(2, device=self.device)]
        fwd_speed = v[..., 0] * torch.cos(yaw) + v[..., 1] * torch.sin(yaw)
        prog = self.progress
        eye = torch.eye(D, dtype=torch.bool, device=self.device)
        other_prog = torch.where(eye, torch.full_like(prog.unsqueeze(1).expand(-1, D, -1), -1e9),
                                 prog.unsqueeze(1).expand(-1, D, -1))
        max_other = other_prog.max(-1).values
        clean = (self.code == 0)
        others = self.running.unsqueeze(1) & ~eye                                # [n, k, j]: j is running, j != k
        rivals = others & ~clean.unsqueeze(1)
        cleans = others & clean.unsqueeze(1)
        rv = self._nearest(None, p, yaw, rivals)
        cl = self._nearest(None, p, yaw, cleans)
        dist = self.course.total
        obs = torch.stack([
            ((dist - prog) / dist).clamp(0, 1),
            (lat / 0.5).clamp(-1, 1),
            (head / math.pi).clamp(-1, 1),
            (self.seg == 3).float(),
            (self.seg >= 5).float(),
            ((max_other - prog) / 4.0).clamp(-1, 1),
            -rot[..., 2, 2],
            (fwd_speed / 0.6).clamp(-1, 1),
            self.out_of_lane.float(),
            rv[..., 0], rv[..., 1], rv[..., 2], cl[..., 0], cl[..., 1], cl[..., 2],
            (self.takedowns.float() / 2.0).clamp(max=1.0),
        ], -1)
        return obs, lat

    # ================================================================== practice ducks
    def _plan_bots(self, p, yaw, lat):
        """Tactics of the scripted ducks (arena/tactics.py), every 0.1 s."""
        is_bot = (self.code >= 0) & (self.code < 3) & self.running
        if not is_bot.any():
            return
        N = self.N
        dev = self.device
        commanded = self.code < 0
        commanded |= self.code >= 10
        busy_team = commanded & self.fallen
        status_running = self.running & ~busy_team
        is_bad = (self.code == 1) | (self.code == 2)
        role_clean = ~is_bad                                                     # learner and teams count as clean
        eye = torch.eye(D, dtype=torch.bool, device=dev)
        others = status_running.unsqueeze(1) & ~eye
        has_clean_target = is_bad & (others & role_clean.unsqueeze(1)).any(-1)
        cand = others & ~(has_clean_target.unsqueeze(-1) & ~role_clean.unsqueeze(1))
        dp = p.unsqueeze(1) - p.unsqueeze(2)                                     # p_j - p_k
        d = dp.norm(dim=-1)
        c, s = torch.cos(yaw), torch.sin(yaw)
        rf_raw = dp[..., 0] * c.unsqueeze(-1) + dp[..., 1] * s.unsqueeze(-1)
        prefer = torch.zeros(N, D, dtype=torch.bool, device=dev)
        prefer[torch.arange(N, device=dev), self.lane] = True                   # BAD ducks hunt the learner
        score = d + 0.6 * (is_bad.unsqueeze(-1) & (rf_raw < -0.45)).float() \
            - 6.0 * (is_bad.unsqueeze(-1) & prefer.unsqueeze(1)).float()
        score = torch.where(cand, score, torch.full_like(score, 1e9))
        j = score.argmin(-1)
        has = cand.any(-1)
        g = lambda x: torch.gather(x, 2, j.unsqueeze(-1)).squeeze(-1)
        pj = torch.gather(p.unsqueeze(1).expand(-1, D, -1, -1), 2, j[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        yj = torch.gather(yaw.unsqueeze(1).expand(-1, D, -1), 2, j.unsqueeze(-1)).squeeze(-1)
        lead = 0.18 * is_bad.float().unsqueeze(-1) * torch.stack([torch.cos(yj), torch.sin(yj)], -1)
        aim = pj + lead - p
        rf = aim[..., 0] * c + aim[..., 1] * s
        rl = -aim[..., 0] * s + aim[..., 1] * c
        dj, rfj = g(d), g(rf_raw)
        segj = torch.gather(self.seg.unsqueeze(1).expand(-1, D, -1), 2, j.unsqueeze(-1)).squeeze(-1)
        near = torch.stack([(rf / 2.5).clamp(-1, 1), (rl / 2.5).clamp(-1, 1), (dj / 2.5).clamp(0, 1),
                            ((segj == 3) | (segj == 4)).float(), ((dj <= 4.0) & (rfj > -0.60)).float()], -1)
        near = torch.where(has.unsqueeze(-1), near, torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0], device=dev))
        obs16, _ = self._observe16(p, yaw, self.xmat[:, self.trunk].reshape(N, D, 3, 3))
        tobs = torch.cat([obs16[..., 0:6], near, (self.takedowns.float() / 2.0).clamp(max=1.0).unsqueeze(-1)], -1)
        raw = torch.zeros(N, D, 2, device=dev)
        for code, row in ((0, 1), (1, 2), (2, 3)):
            sel = is_bot & (self.code == code)
            if sel.any():
                x = tobs[sel]
                for i, (w, b) in enumerate(self.tactics[row]):
                    x = x @ w.T + b
                    if i < 2:
                        x = torch.tanh(x)
                raw[sel] = x
        u0, u1 = torch.tanh(raw[..., 0]), torch.tanh(raw[..., 1])
        # map_tactical_action
        own_lat = self.course.lat.unsqueeze(0).expand(N, -1)
        rem = tobs[..., 0]
        scored = tobs[..., 11] >= 0.5
        ambush_ready = (self.code != 2) | (rem < 0.78)
        in_range = tobs[..., 10] > 0.5
        safe = (own_lat + lat).abs() < 1.12
        attack = is_bad & ambush_ready & in_range & ~scored & (rem > 0.15) & safe
        rf_lead, rl_t = tobs[..., 6] * 2.5, tobs[..., 7] * 2.5
        ahead = rf_lead < -0.10
        strike_a = (0.85 * torch.atan2(rl_t, rf_lead.abs().clamp(min=0.25))).clamp(-0.75, 0.75)
        strike_b = (0.95 * torch.atan2(rl_t, rf_lead.clamp(min=0.20))).clamp(-0.80, 0.80)
        vx = torch.where(is_bad, 0.46 + 0.04 * u0, 0.34 + 0.02 * u0)
        vx = torch.where(attack, torch.where(ahead, torch.full_like(vx, 0.25), 0.50 + 0.04 * u0), vx)
        ls = torch.where(is_bad, torch.zeros_like(vx), 0.03 * u1)
        strike = torch.where(ahead, strike_a, strike_b)
        upd = is_bot
        self.bot_vx = torch.where(upd, vx, self.bot_vx)
        self.bot_ls = torch.where(upd, torch.where(attack, torch.zeros_like(ls), ls), self.bot_ls)
        self.bot_strike = torch.where(upd, strike, self.bot_strike)
        self.bot_has_strike = torch.where(upd, attack, self.bot_has_strike)

    def _bot_commands(self, p, yaw):
        """PolygonLap.command: pure pursuit along the (shifted) lane, or the strike heading."""
        N, dev = self.N, self.device
        C = self.course
        i = self.seg.clamp(max=C.P - 1)
        jn = (i + 1) % C.P
        off = C.lat.unsqueeze(0) + self.bot_ls                                   # (N, 4)
        def path(idx):
            a = C.pts[idx] + C.miters[idx] * off.unsqueeze(-1)
            b = C.pts[(idx + 1) % C.P] + C.miters[(idx + 1) % C.P] * off.unsqueeze(-1)
            v = b - a
            L = v.norm(dim=-1)
            return a, v / L.unsqueeze(-1), L
        a_i, u_i, L_i = path(i)
        a_j, u_j, L_j = path(jn)
        along = ((p - a_i) * u_i).sum(-1).clamp(min=0) + 0.24
        tgt = torch.where((along > L_i).unsqueeze(-1),
                          a_j + torch.minimum(along - L_i, L_j).unsqueeze(-1) * u_j,
                          a_i + torch.minimum(along, L_i).unsqueeze(-1) * u_i)
        delta = tgt - p
        desired = torch.atan2(delta[..., 1], delta[..., 0])
        err = torch.atan2(torch.sin(desired - yaw), torch.cos(desired - yaw))
        cmd = torch.zeros(N, D, 3, device=dev)
        se = self.bot_strike
        cmd[..., 0] = torch.where(self.bot_has_strike, self.bot_vx * torch.cos(se).clamp(min=0.35),
                                  self.bot_vx * torch.cos(err).clamp(min=0.15))
        cmd[..., 1] = 0.0
        cmd[..., 2] = torch.where(self.bot_has_strike, (2.8 * se).clamp(-1.2, 1.2), (2.5 * err).clamp(-1.2, 1.2))
        return cmd

    def _bot_recovery_act(self, o61, walker_act):
        """RecoverableWalker.act for every duck in recovery (arena/recovery.py). Returns (actions, mask)."""
        active = self.rec_phase > 0
        if not active.any():
            return walker_act
        gb = o61[..., 3:6]
        q_now = self.default_pose + o61[..., 6:20]
        act = walker_act.clone()
        ph = self.rec_phase
        # select
        sel = active & (ph == 1)
        to_stab = sel & (gb[..., 2] < -0.82)
        self.rec_phase = torch.where(to_stab, torch.full_like(ph, 4), self.rec_phase)
        self.rec_stab = torch.where(to_stab, torch.zeros_like(self.rec_stab), self.rec_stab)
        choose = sel & ~to_stab
        if choose.any():
            belly = (gb[..., 0] > 0.72) & (gb[..., 1].abs() < 0.50) & (gb[..., 2] < 0.25)
            side = gb[..., 1].abs() > 0.45
            attempts = self.rec_attempts + 1
            back = torch.where(attempts % 2 == 1, torch.full_like(ph, 3), torch.full_like(ph, 4))
            st = torch.where(belly, torch.zeros_like(ph),
                             torch.where(side, torch.where(gb[..., 1] > 0, torch.ones_like(ph), torch.full_like(ph, 2)),
                                         back))
            self.rec_set = torch.where(choose, st, self.rec_set)
            self.rec_attempts = torch.where(choose, attempts, self.rec_attempts)
            self.rec_q0 = torch.where(choose.unsqueeze(-1), q_now, self.rec_q0)
            self.rec_kf = torch.where(choose, torch.zeros_like(ph), self.rec_kf)
            self.rec_step = torch.where(choose, torch.zeros_like(ph), self.rec_step)
            self.rec_phase = torch.where(choose, torch.where(belly, torch.full_like(ph, 3), torch.full_like(ph, 2)),
                                         self.rec_phase)
        # keyframes
        kf = active & ((self.rec_phase == 2) | (self.rec_phase == 3))
        if kf.any():
            self.rec_step = torch.where(kf, self.rec_step + 1, self.rec_step)
            alpha = (self.rec_step.float() / KF_INTERP_STEPS).clamp(max=1.0).unsqueeze(-1)
            q_kf = self.kf[self.rec_set, self.rec_kf.clamp(max=5)]
            q_tgt = (1 - alpha) * self.rec_q0 + alpha * q_kf
            act = torch.where(kf.unsqueeze(-1), q_tgt - self.default_pose, act)
            nxt = kf & (self.rec_step >= KF_INTERP_STEPS)
            self.rec_kf = torch.where(nxt, self.rec_kf + 1, self.rec_kf)
            self.rec_step = torch.where(nxt, torch.zeros_like(self.rec_step), self.rec_step)
            self.rec_q0 = torch.where(nxt.unsqueeze(-1), q_now, self.rec_q0)
            done = nxt & (self.rec_kf >= self.kf_len[self.rec_set])
            to_stab = done & (self.rec_phase == 3)
            self.rec_phase = torch.where(to_stab, torch.full_like(ph, 4),
                                         torch.where(done, torch.ones_like(ph), self.rec_phase))
            self.rec_stab = torch.where(to_stab, torch.zeros_like(self.rec_stab), self.rec_stab)
        # stabilize: the walker with a zero command (computed by the caller in walker_act_zero)
        stab = active & (self.rec_phase == 4) & ~kf
        if stab.any():
            self.rec_stab = torch.where(stab, self.rec_stab + 1, self.rec_stab)
            act = torch.where(stab.unsqueeze(-1), self._walker_zero_cmd, act)
            fin = stab & (((self.rec_stab >= 30) & (gb[..., 2] < -0.92)) | (self.rec_stab >= 60))
            up = fin & (gb[..., 2] < -0.85)
            self.rec_phase = torch.where(up, torch.zeros_like(ph), torch.where(fin, torch.ones_like(ph), self.rec_phase))
        return act

    # ================================================================== one control step
    def _control_step(self):
        N, dev = self.N, self.device
        p, yaw, rot = self._poses()
        sc = self.step_count
        decide = (sc % DECISION_STRIDE == 0)
        if self.teams and decide.any():
            obs16, _ = self._observe16(p, yaw, rot)
            for t, team in enumerate(self.teams):
                sel = (self.code == 10 + t) & self.running & decide.unsqueeze(-1)
                if sel.any():
                    with torch.no_grad():
                        a = team.high(obs16[sel]).clamp(-1, 1)
                    a = torch.nan_to_num(a)
                    self.cmd[sel] = torch.stack([0.5 + a[:, 0], 0.5 * a[:, 1], 2.5 * a[:, 2]], -1)
        if (sc % TACTIC_STRIDE == 0).any():
            lat, _ = self.course.lateral_and_heading(p, yaw, self.seg)
            plan = (sc % TACTIC_STRIDE == 0)
            saved = (self.bot_vx.clone(), self.bot_ls.clone(), self.bot_strike.clone(), self.bot_has_strike.clone())
            self._plan_bots(p, yaw, lat)
            keep = ~plan.unsqueeze(-1)
            self.bot_vx = torch.where(keep, saved[0], self.bot_vx)
            self.bot_ls = torch.where(keep, saved[1], self.bot_ls)
            self.bot_strike = torch.where(keep, saved[2], self.bot_strike)
            self.bot_has_strike = torch.where(keep, saved[3], self.bot_has_strike)
        is_bot = (self.code >= 0) & (self.code < 3)
        cmd3 = torch.where(is_bot.unsqueeze(-1), self._bot_commands(p, yaw), self.cmd)
        cmd3 = torch.where(self.running.unsqueeze(-1), cmd3, torch.zeros_like(cmd3))
        self.command13 = torch.zeros(N, D, 13, device=dev)
        self.command13[..., 0:3] = cmd3
        self.command13[..., 3:] = torch.where(is_bot.unsqueeze(-1), self.base_cmd[3:], torch.zeros(10, device=dev))

        o61 = self._obs61(rot)
        self.prev_qvel = self.qvel[:, self.jd].clone()
        act = torch.zeros(N, D, NUM_JOINTS, device=dev)
        with torch.no_grad():
            learner = self.code == -1
            act[learner] = self.low(o61[learner])
            for code, walker in enumerate(self.bot_walkers):
                sel = self.code == code
                if sel.any():
                    act[sel] = walker(o61[sel])
            zero = o61.clone()
            zero[..., 48:61] = 0.0
            self._walker_zero_cmd = torch.zeros_like(act)
            rec = (self.rec_phase > 0) & is_bot
            if rec.any():
                for code, walker in enumerate(self.bot_walkers):
                    sel = rec & (self.code == code)
                    if sel.any():
                        self._walker_zero_cmd[sel] = walker(zero[sel])
            for t, team in enumerate(self.teams):
                sel = self.code == 10 + t
                if sel.any():
                    act[sel] = team.low(o61[sel])
        act = torch.clamp(torch.nan_to_num(act), -LOW_LIMIT, LOW_LIMIT)
        act = torch.where(is_bot.unsqueeze(-1), self._bot_recovery_act(o61, act), act)
        self.last_action = act
        self.target.copy_((self.default_pose + act).reshape(N, D * NUM_JOINTS))
        self._physics()
        self.step_count += 1
        self._post_update()

    def _post_update(self):
        N, dev, wp = self.N, self.device, self.wp
        p, yaw, rot = self._poses()
        # contact costs, with the lap flags of the previous step (as ViennaRace does)
        self.flags.zero_()
        self.impulse.zero_()
        self.lane_viol_i.copy_(self.out_of_lane.int())
        self.mjw.contact_force(self.wm, self.wd, self.contact_ids, False, self.cforce)
        wp.launch(self._contacts, dim=self.wd.naconmax, inputs=[
            self.wd.nacon, self.wd.contact.worldid, self.wd.contact.geom, self.cforce, self.owners_wp, self.city_wp,
            self.wd.qpos, self.wd.qvel, self.free_wp, self.dof0_wp, self.lane_viol_wp, self.wd.time, self.flags_wp,
            self.impulse_wp, self.last_att_wp, self.last_hit_wp, DT])
        enabled = self.running
        new = (self.flags > 0) & (self.quiet >= 10)
        self.quiet = torch.where(self.flags > 0, torch.zeros_like(self.quiet), self.quiet + 1)
        self.events += (new & enabled).long()
        pen = new.float() * PEN["contact_seconds_per_event"] + self.impulse * PEN["contact_seconds_per_ns"]
        pen += self.offtrack.float() * DT * PEN["offtrack_seconds_per_second"]
        lp = self.out_of_lane.float() * DT * PEN.get("lane_violation_seconds_per_second", 1.0) * enabled.float()
        self.lane_pen += lp
        pen = (pen + lp) * enabled.float()
        self.total_pen += pen
        self.grace = (self.grace - 1).clamp(min=0)
        self.shove_cd = (self.shove_cd - 1).clamp(min=0)

        commanded = (self.code == -1) | (self.code >= 10)
        is_bot = ~commanded
        # practice shove: an active BAD duck within 0.18 m of the learner topples it (once per 10 s)
        if self.practice_shove:
            ar = torch.arange(N, device=dev)
            L = self.lane
            tgt_ok = self.running[ar, L] & ~self.fallen[ar, L]
            pL = p[ar, L]
            is_bad = (self.code == 1) | (self.code == 2)
            dpb = pL.unsqueeze(1) - p
            dist = dpb.norm(dim=-1)
            ok = is_bad & self.running & (self.rec_phase == 0) & (self.shove_cd == 0) & (dist < 0.18) & tgt_ok.unsqueeze(-1)
            ok[ar, L] = False
            if ok.any():
                b = torch.where(ok, torch.arange(D, device=dev).expand(N, -1), torch.full((N, D), D, device=dev)).min(-1).values
                hit = b < D
                bi = b.clamp(max=D - 1)
                u = dpb[ar, bi] / dist[ar, bi].clamp(min=1e-4).unsqueeze(-1)
                d0 = self.dof0[L]
                w = ar[hit]
                self.qvel[w, d0[hit]] += 1.4 * u[hit, 0]
                self.qvel[w, d0[hit] + 1] += 1.4 * u[hit, 1]
                self.qvel[w, d0[hit] + 3] += 11.0 * -u[hit, 1]
                self.qvel[w, d0[hit] + 4] += 11.0 * u[hit, 0]
                self.last_att[w, L[hit]] = bi[hit].int()
                self.last_hit[w, L[hit]] = self.time[w]
                self.shove_cd[w, bi[hit]] = 500

        # laps
        off, dev_lane = self.course.deviations(p)
        self.offtrack = torch.where(self.running, off, self.offtrack)
        self.out_of_lane = torch.where(self.running, dev_lane > self.course.half, self.out_of_lane)
        upd = self.running & ~self.offtrack & ~self.finished
        C = self.course
        i = self.seg.clamp(max=C.P - 1)
        lane = torch.arange(D, device=dev).expand(N, -1)
        end, normal, tend = C.ends[i], C.normals[i], C.tends[lane, i]
        before = ((self.prev_p - end) * normal).sum(-1)
        after = ((p - end) * normal).sum(-1)
        cross = upd & (before < 0) & (after >= 0)
        frac = (-before / (after - before).clamp(min=1e-9)).unsqueeze(-1)
        crossing = self.prev_p + (p - self.prev_p) * frac
        rel = crossing - end
        cross = cross & (((crossing - tend).norm(dim=-1) <= C.width / 2)          # near own lane corner
                         | (rel.norm(dim=-1) <= C.gate_r[i])                       # across the track
                         | (C.gate_outer[i] * (rel * C.next_miters[i]).sum(-1) < 0))  # outside of a corner
        self.seg = self.seg + cross.long()
        self.finished = self.finished | (cross & (self.seg == C.P))
        route = C.route_s(p, self.seg)
        prog = torch.where(self.finished, torch.full_like(route, C.total), (route - self.start_route).clamp(min=0))
        self.progress = torch.where(upd, prog, self.progress)
        self.prev_p = torch.where(upd.unsqueeze(-1), p, self.prev_p)

        # falls, recoveries and finishes
        upright_z = -rot[..., 2, 2]
        t_now = self.time
        run = self.running
        # team ducks (and the learner)
        tm = run & commanded
        not_f = tm & ~self.fallen
        self.tipped = torch.where(not_f, torch.where(upright_z > self.fall_gz, self.tipped + 1, torch.zeros_like(self.tipped)),
                                  self.tipped)
        newfall = not_f & (self.tipped >= self.fall_steps)
        was_f = tm & self.fallen
        self.upright_steps = torch.where(was_f, torch.where(upright_z < UPRIGHT_GZ, self.upright_steps + 1,
                                                            torch.zeros_like(self.upright_steps)), self.upright_steps)
        got_up = was_f & (self.upright_steps >= UPRIGHT_STEPS)
        self.fallen = (self.fallen | newfall) & ~got_up
        self.tipped = torch.where(newfall, torch.zeros_like(self.tipped), self.tipped)
        self.upright_steps = torch.where(newfall, torch.zeros_like(self.upright_steps), self.upright_steps)
        # scripted ducks
        bt = run & is_bot
        in_rec = bt & (self.rec_phase > 0)
        self.tipped = torch.where(in_rec, torch.zeros_like(self.tipped), self.tipped)
        self.grace = torch.where(in_rec, torch.full_like(self.grace, 100), self.grace)
        free_bt = bt & ~in_rec
        self.tipped = torch.where(free_bt, torch.where(self.grace > 0, torch.zeros_like(self.tipped),
                                                       torch.where(upright_z > self.fall_gz, self.tipped + 1,
                                                                   torch.zeros_like(self.tipped))), self.tipped)
        botfall = free_bt & (self.tipped >= self.fall_steps)
        self.rec_phase = torch.where(botfall, torch.ones_like(self.rec_phase), self.rec_phase)
        self.rec_attempts = torch.where(botfall, torch.zeros_like(self.rec_attempts), self.rec_attempts)
        self.grace = torch.where(botfall, torch.full_like(self.grace, 125), self.grace)
        self.tipped = torch.where(botfall, torch.zeros_like(self.tipped), self.tipped)
        anyfall = newfall | botfall
        self.falls += anyfall.long()
        if anyfall.any():                                                       # ContactCosts.record_fall
            att = self.last_att.long()
            valid = anyfall & (att >= 0) & (att != torch.arange(D, device=dev)) & \
                ((t_now.unsqueeze(-1) - self.last_hit) <= PEN.get("takedown_window_s", 4.0))
            if valid.any():
                w, v = valid.nonzero(as_tuple=True)
                a = att[w, v]
                self.takedowns.index_put_((w, a), torch.ones_like(a), accumulate=True)
                self.total_pen.index_put_((w, a), torch.full_like(a, PEN["takedown_seconds_per_fall"], dtype=torch.float32),
                                          accumulate=True)
        fin_now = run & self.finished & ((commanded) | (free_bt & ~botfall))
        self.finish_time = torch.where(fin_now, self.step_count.float().unsqueeze(-1) * DT, self.finish_time)
        self.running = self.running & ~fin_now

    # ================================================================== resets
    def _fresh_start(self, mask):
        """ViennaRace.reset for the worlds in mask: keyframe, start noise, settle 0.5 s, move to the start line."""
        N, dev = self.N, self.device
        idx = mask.nonzero().squeeze(1)
        n = idx.numel()
        ev = self.event.start
        q = self.key_qpos.expand(n, -1).clone()
        jn = (torch.rand(n, D, NUM_JOINTS, device=dev, generator=self.gen) * 2 - 1) * ev.joint_rad
        q[:, self.jq.reshape(-1)] += jn.reshape(n, -1)
        yaws = torch.tensor([s.yaw_deg for _, s in self.starts], device=dev)
        yaw = torch.deg2rad(yaws + (torch.rand(n, D, device=dev, generator=self.gen) * 2 - 1) * ev.yaw_deg)
        quat = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
        fq = self.free.unsqueeze(1) + 3 + torch.arange(4, device=dev)
        q[:, fq.reshape(-1)] = quat.reshape(n, -1)
        self.qpos[idx] = q
        self.qvel[idx] = 0.0
        self.qacc_warmstart[idx] = 0.0
        self.ctrl[idx] = 0.0
        self.time[idx] = 0.0
        self.frictionloss[idx] = torch.as_tensor(self.mjm.dof_frictionloss, dtype=torch.float32, device=dev) * 0
        self.prev_tau[idx] = 0.0
        self.ring[idx] = 0.0                     # the reset drive backfills the delay ring with 0 rad targets
        self.target[idx] = 0.0
        self.wp.capture_launch(self._fwd_graph)
        self.wp.capture_launch(self._drive_fwd_graph)

    def _build_bank(self, rounds):
        """Race starts after the 0.5 s settle (which runs every duck's own policy), recorded on the GPU."""
        N, dev = self.N, self.device
        bank = {k: [] for k in ("qpos", "qvel", "qacc_warmstart", "ctrl", "frictionloss", "ring", "prev_tau",
                                "prev_qvel", "last_action", "lane", "time")}
        self._physics()
        for r in range(rounds):
            if self.lane_mode == "random":
                lanes = torch.arange(N, device=dev) % D
            else:
                lanes = torch.full((N,), int(self.lane_mode), device=dev)
            self._set_lineup(torch.ones(N, dtype=torch.bool, device=dev), lanes)
            self._fresh_start(torch.ones(N, dtype=torch.bool, device=dev))
            self.prev_qvel = self.qvel[:, self.jd].clone()
            self.last_action.zero_()
            self.cmd.zero_()
            self.running[:] = True
            self.rec_phase.zero_()
            self.bot_vx.fill_(0.35)
            settle = round(self.event.start.settle_s / DT)
            saved_steps = self.step_count.clone()
            for _ in range(settle):
                self._settle_step()
            # move every duck to its start line, standing still
            p, _, _ = self._poses()
            from arena.vienna_terrain import height_at
            for k, (_, st) in enumerate(self.starts):
                hz = torch.tensor([height_at(float(x), float(y)) for x, y in p[:, k].cpu().numpy()], device=dev)
                self.qpos[:, int(self.free[k])] = st.x
                self.qpos[:, int(self.free[k]) + 1] = st.y
                self.qpos[:, int(self.free[k]) + 2] += height_at(st.x, st.y) - hz
                self.qvel[:, int(self.dof0[k]):int(self.dof0[k]) + 6] = 0.0
            self.wp.capture_launch(self._fwd_graph)
            for key, val in (("qpos", self.qpos), ("qvel", self.qvel), ("qacc_warmstart", self.qacc_warmstart),
                             ("ctrl", self.ctrl), ("frictionloss", self.frictionloss), ("ring", self.ring),
                             ("prev_tau", self.prev_tau), ("prev_qvel", self.prev_qvel),
                             ("last_action", self.last_action), ("lane", lanes), ("time", self.time)):
                bank[key].append(val.clone())
            self.step_count = saved_steps
        self.bank = {k: torch.cat(v) for k, v in bank.items()}

    def _settle_step(self):
        """One settle control step: every duck runs its own walker on a zero command (runner._start)."""
        N, dev = self.N, self.device
        _, _, rot = self._poses()
        self.command13 = torch.zeros(N, D, 13, device=dev)
        o61 = self._obs61(rot)
        self.prev_qvel = self.qvel[:, self.jd].clone()
        act = torch.zeros(N, D, NUM_JOINTS, device=dev)
        with torch.no_grad():
            act[self.code == -1] = self.low(o61[self.code == -1])
            for code, walker in enumerate(self.bot_walkers):
                sel = self.code == code
                if sel.any():
                    act[sel] = walker(o61[sel])
            for t, team in enumerate(self.teams):
                sel = self.code == 10 + t
                if sel.any():
                    act[sel] = team.low(o61[sel])
        act = torch.clamp(torch.nan_to_num(act), -LOW_LIMIT, LOW_LIMIT)
        self.last_action = act
        self.target.copy_((self.default_pose + act).reshape(N, D * NUM_JOINTS))
        self._physics()

    def _set_lineup(self, mask, lanes):
        """Learner in `lanes`, the three opponents in the other lanes in lane order."""
        idx = mask.nonzero().squeeze(1)
        L = lanes[idx] if lanes.numel() == self.N else lanes
        self.lane[idx] = L
        code = torch.full((idx.numel(), D), -1, dtype=torch.long, device=self.device)
        opp = torch.as_tensor(self.opp_code, device=self.device)
        for k in range(D):
            slot = k - (k > L).long()                                            # opponent slot of lane k
            code[:, k] = torch.where(L == k, torch.full_like(L, -1), opp[slot.clamp(0, 2)])
        self.code[idx] = code

    def _reset_envs(self, mask):
        idx = mask.nonzero().squeeze(1)
        n = idx.numel()
        if n == 0:
            return
        pick = (torch.rand(n, device=self.device, generator=self.gen) * self.bank["qpos"].shape[0]).long()
        b = self.bank
        self._set_lineup(mask, self._scatter(idx, b["lane"][pick]))
        for key, dst in (("qpos", self.qpos), ("qvel", self.qvel), ("qacc_warmstart", self.qacc_warmstart),
                         ("ctrl", self.ctrl), ("frictionloss", self.frictionloss), ("ring", self.ring),
                         ("prev_tau", self.prev_tau), ("prev_qvel", self.prev_qvel),
                         ("last_action", self.last_action), ("time", self.time)):
            dst[idx] = b[key][pick]
        z = lambda x, v=0: x.index_fill_(0, idx, v)
        for x in (self.cmd, self.bot_ls, self.bot_strike, self.finish_time, self.tipped, self.upright_steps,
                  self.falls, self.grace, self.shove_cd, self.rec_phase, self.rec_set, self.rec_kf, self.rec_step,
                  self.rec_stab, self.rec_attempts, self.rec_q0, self.seg, self.progress, self.total_pen,
                  self.lane_pen, self.events, self.takedowns, self.step_count):
            z(x)
        for x in (self.fallen, self.bot_has_strike, self.finished, self.offtrack, self.out_of_lane, self.status_fall):
            x[idx] = False
        self.bot_vx[idx] = 0.35
        self.running[idx] = True
        self.quiet[idx] = 10
        self.last_att[idx] = -1
        self.last_hit[idx] = -1e9
        self.wp.capture_launch(self._fwd_graph)
        p, _, _ = self._poses()
        self.prev_p[idx] = p[idx]
        self.seg[idx] = torch.tensor([s for s, _ in self.starts], device=self.device)
        self.start_route[idx] = self.course.route_s(p, self.seg)[idx]

    def _scatter(self, idx, vals):
        out = torch.zeros(self.N, dtype=torch.long, device=self.device)
        out[idx] = vals
        return out

    # ================================================================== API
    def reset(self):
        self._reset_envs(torch.ones(self.N, dtype=torch.bool, device=self.device))
        p, yaw, rot = self._poses()
        obs, _ = self._observe16(p, yaw, rot)
        return obs[torch.arange(self.N, device=self.device), self.lane]

    def step(self, actions):
        N, dev = self.N, self.device
        ar = torch.arange(N, device=dev)
        L = self.lane
        a = torch.nan_to_num(actions.to(dev, torch.float32)).clamp(-1, 1)
        self.cmd[ar, L] = torch.stack([0.5 + a[:, 0], 0.5 * a[:, 1], 2.5 * a[:, 2]], -1)
        prev_prog = self.progress[ar, L].clone()
        prev_pen = self.total_pen[ar, L].clone()
        prev_lane = self.lane_pen[ar, L].clone()
        prev_falls = self.falls[ar, L].clone()
        prev_all_falls = self.falls.clone()
        active = torch.ones(N, dtype=torch.bool, device=dev)
        steps_run = torch.zeros(N, device=dev)
        for _ in range(DECISION_STRIDE):
            # a race whose duck finished keeps running to the end of this decision; it is reset right after
            self._control_step()
            steps_run += active.float()
            active = active & self.running[ar, L] & (self.step_count < self.max_steps)
        unstable = ~torch.isfinite(self.qpos).all(1) | ~torch.isfinite(self.qvel).all(1)
        # rival falls within the takedown window of a contact with your duck (either side attacked)
        win = PEN.get("takedown_window_s", 4.0)
        t_now = self.time.unsqueeze(-1)
        hit_rival = (self.last_att.long() == L.unsqueeze(-1)) & (t_now - self.last_hit <= win)
        hit_me = (self.last_att[ar, L].long().unsqueeze(-1) == torch.arange(D, device=dev)) & \
            (self.time - self.last_hit[ar, L] <= win).unsqueeze(-1)
        new_rival_falls = (self.falls - prev_all_falls).clamp(min=0)
        new_rival_falls[ar, L] = 0
        caused = (new_rival_falls * (hit_rival | hit_me).long()).sum(-1).float()
        me_fin = self.finished[ar, L] & ~self.running[ar, L]
        dp = self.progress[ar, L] - prev_prog
        d_pen = self.total_pen[ar, L] - prev_pen
        d_lane = self.lane_pen[ar, L] - prev_lane
        d_falls = (self.falls[ar, L] - prev_falls).float()
        reward = 12.0 * dp - 0.40 * steps_run * DT - 1.5 * d_lane - 0.5 * (d_pen - d_lane).clamp(min=0) - 15.0 * d_falls
        adjusted = self.finish_time[ar, L] + self.total_pen[ar, L]
        reward = reward + torch.where(me_fin, 50.0 + (65.0 - adjusted).clamp(min=0) * 1.5, torch.zeros_like(reward))
        reward = torch.where(unstable, reward - 40.0, reward)
        terminated = me_fin | unstable
        truncated = (self.step_count >= self.max_steps) & ~terminated
        p, yaw, rot = self._poses()
        obs_all, _ = self._observe16(p, yaw, rot)
        obs = obs_all[ar, L]
        info = {"lane": L.clone(), "progress_m": self.progress[ar, L].clone(), "penalty_s": self.total_pen[ar, L].clone(),
                "lane_violation_s": self.lane_pen[ar, L].clone(), "falls": self.falls[ar, L].clone(),
                "fallen": self.fallen[ar, L].clone(), "takedowns": self.takedowns[ar, L].clone(),
                "time_s": torch.where(me_fin, self.finish_time[ar, L], torch.full_like(adjusted, float("nan"))),
                "finished": me_fin.clone(), "all_falls": self.falls.clone(), "all_progress": self.progress.clone(),
                "all_finish_time": self.finish_time.clone(), "all_penalty": self.total_pen.clone(),
                "all_running": self.running.clone(), "contacts": self.events[ar, L].clone(),
                "all_takedowns": self.takedowns.clone(), "all_contacts": self.events.clone(),
                "d_penalty": d_pen, "d_lane": d_lane, "d_falls": d_falls, "d_progress": dp, "obs": obs.clone(),
                "caused_falls": caused, "rival_falls": new_rival_falls.sum(-1).float()}
        done = terminated | truncated
        if done.any():
            info["final_obs"] = obs.clone()
            self._reset_envs(done)
            p, yaw, rot = self._poses()
            obs_all, _ = self._observe16(p, yaw, rot)
            obs = obs_all[ar, self.lane]
        return obs, reward, terminated, truncated, info
