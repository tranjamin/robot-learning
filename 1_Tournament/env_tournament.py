"""4-Duck Vienna Marathon: the race engine and the high-level training environment.

384.195 Robot Learning, Tournament 1.

Every duck you race is driven by TWO policies, both yours:

    high-level policy  5 Hz   16 race observations  -> 3 actions: walking command (vx, vy, wz)
    low-level policy   50 Hz  61 robot observations -> 14 actions: joint target offsets (rad)

The referee (this file) builds both observations, runs both policies, turns the
joint targets into motor torque with the XL330 servo model, and steps the physics.
The low-level observation contains the high-level command (indices 48-50).

One engine, `ViennaRace`, runs every race: practice, the evaluator and the final.
Each of the four lanes holds one of

    "learner"            your high-level policy, driven through ViennaTournamentEnv.step
    Team(high, low)      a high-level and a low-level policy (callables or .onnx files)
    "clean"              the CLEAN reference duck: steady pace, never leaves its lane
    "bad3", "bad4"       the BAD practice ducks: hunt the learner, then sprint home

The three practice ducks are scripted and get up with keyframes; team ducks get up
with their own low-level policy (the shipped base_walker.onnx cannot: teaching it is your job).

Race rules (13.50 m to the finish line at x = 0, equal for every lane):
    - Out of lane (> 0.26 m from your lane centre): +1.0 s per second.
    - Offtrack (centre off the 2.4 m track surface): +1.0 s per second, on top of the
      out-of-lane penalty; progress pauses until the duck is back on the track.
    - Corners: every corner has a gate across the whole track; pass them in order.
    - Contact with another duck or a building: +0.5 s per contact event
      plus +0.1 s per N*s of contact impulse.
    - Takedown: +15 s if a duck falls within 4.0 s of a contact you are blamed for.
    - Fall: trunk tilted more than 60 degrees for 0.3 s. Your low-level policy must
      get up again; the clock keeps running. The race ends after 85 s.
    - Ranking: finishers by finish time + penalties, then the rest by distance.

High-level observation (16, float32), all relative to YOUR lane:
    0 progress_rem    remaining fraction of the race (1 -> 0)
    1 lat_err         signed offset from your lane centre (+ = left) / 0.5 m
    2 yaw_err         track direction minus your heading / pi
    3 in_washboard    1 on the bumps-and-valleys segment
    4 in_hill         1 on the hill segments
    5 lead_gap        (best rival progress - your progress) / 4 m, clipped to [-1, 1]
    6 upright_z       -R[2,2] of the trunk (-1 upright, 0 on its side)
    7 fwd_speed       forward speed / 0.6 m/s, clipped to [-1, 1]
    8 out_of_lane     1 while the lane penalty clock runs
    9-11  rival_*     nearest running rival (BAD duck or another team): body-frame
                      forward, left and distance / 2.5 m; (0, 0, 1) if none
    12-14 clean_*     the same for the nearest running CLEAN reference duck
    15 takedowns_norm min(1, your takedowns / 2)
High-level action (3, each in [-1, 1]) -> walking command for the low level:
    vx = 0.5 + 1.0 a0   in [-0.5, 1.5] m/s   forward speed
    vy = 0.5 a1         in [-0.5, 0.5] m/s   sideways speed (+ = left)
    wz = 2.5 a2         in [-2.5, 2.5] rad/s turning rate (+ = left)
The low-level observation and action are documented in env_lowlevel.py.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import sys

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from arena.constants import CTRL_DT, RUNNER_VERSION, TRACE_WIDTH
from arena.course import compile_stage
from arena.manifest import load_event
from arena.marathon import ContactCosts
from arena.policy import load_policy
from arena.polygon import PolygonLap, staggered_starts
from arena.recovery import RecoverableWalker
from arena.runner import _start, _reset_by_mujoco
from arena.tactics import TacticalPolicySet, build_tactical_obs, map_tactical_action
from arena.vienna_terrain import TRACK, height_at
from submission import HIGH_ACT, HIGH_OBS, LOW_ACT, LOW_LIMIT, LOW_OBS, load_high_policy, load_low_policy

N_DUCKS = 4
OBS_DIM, ACT_DIM = HIGH_OBS, HIGH_ACT
DECISION_STRIDE = 10   # high-level decisions every 10 x 0.02 s = 0.2 s (5 Hz)
TACTIC_STRIDE = 5      # scripted ducks re-plan every 0.1 s
MAX_RACE_S = 85.0
UPRIGHT_GZ = -0.8      # a fallen team duck counts as up again after 0.5 s with upright_z < -0.8
UPRIGHT_STEPS = 25
DEFAULT_LOW_LEVEL = HERE / "checkpoints" / "base_walker.onnx"
PRACTICE_FIELD = ("clean", "bad3", "bad4")
# Scripted ducks: walker checkpoint, row in opponents_tactics.npz, role.
BOTS = {
    "clean": ("opponent_clean_duck2.onnx", 1, "clean"),
    "bad3": ("opponent_bad_duck3.onnx", 2, "bad"),
    "bad4": ("opponent_bad_duck4.onnx", 3, "bad"),
}
BOT_NAMES = {"clean": "CLEAN reference", "bad3": "BAD duck 3", "bad4": "BAD duck 4"}
VIZ_WIDTH = 26
LIVERIES = (("classic", "#dc7937"), ("blue", "#588eb0"), ("purple", "#9873ba"), ("charcoal", "#465e52"))
_STATUS_NAMES = ("running", "finish", "fall", "offtrack", "timeout")


def map_command(action):
    """High-level action in [-1, 1]^3 -> walking command (vx m/s, vy m/s, wz rad/s). NaN counts as 0."""
    act = np.asarray(action, dtype=np.float64).reshape(-1)
    if act.shape != (ACT_DIM,):
        raise ValueError(f"action must have {ACT_DIM} elements, got shape {np.shape(action)}")
    act = np.clip(np.nan_to_num(act, nan=0.0), -1.0, 1.0)
    return 0.5 + 1.0 * act[0], 0.5 * act[1], 2.5 * act[2]


class LowLevel:
    """Runs a low-level policy for the runner: clips each joint offset to +-12 rad, NaN -> 0."""

    def __init__(self, policy):
        self.policy = policy
        self.nonfinite_actions = 0

    def reset(self):
        pass

    def act(self, obs61):
        fn = self.policy.act if hasattr(self.policy, "act") else self.policy
        a = np.asarray(fn(obs61), dtype=np.float32).reshape(-1)
        if a.size != LOW_ACT:
            raise ValueError(f"low-level policy returned {a.size} numbers, expected {LOW_ACT}")
        if not np.all(np.isfinite(a)):
            self.nonfinite_actions += 1
            a = np.where(np.isfinite(a), a, 0.0).astype(np.float32)
        return np.clip(a, -LOW_LIMIT, LOW_LIMIT)


def as_low_level(spec=None):
    """None -> the shipped gait (base_walker.onnx); a path -> load it; a callable obs61 -> action14 -> as is."""
    if spec is None:
        return load_low_policy(DEFAULT_LOW_LEVEL, name="base_walker")
    if isinstance(spec, (str, Path)):
        path = Path(spec)
        return load_low_policy(path / "low.onnx" if path.is_dir() else path)
    if callable(spec) or hasattr(spec, "act"):
        return spec
    raise ValueError(f"low-level policy {spec!r} is not None, a path to an .onnx file, or a callable")


@dataclass
class Team:
    """A team duck: its high-level policy (callable obs16 -> action3) and low-level policy."""

    high: object
    low: object = None
    name: str = None


def _nearest(k, candidates, positions, yaws):
    """Body-frame (rel_fwd, rel_left, dist) / 2.5 m to the nearest duck in `candidates`; (0, 0, 1) if none."""
    p_k = np.asarray(positions[k][:2], dtype=float)
    yaw_k = float(yaws[k])
    fwd_k = np.array([np.cos(yaw_k), np.sin(yaw_k)], dtype=float)
    left_k = np.array([-np.sin(yaw_k), np.cos(yaw_k)], dtype=float)
    best_d = 1e9
    best = (0.0, 0.0, 1.0)
    for j in candidates:
        dp = np.asarray(positions[j][:2], dtype=float) - p_k
        d = float(np.linalg.norm(dp))
        if d < best_d:
            best_d = d
            rf = float(np.clip(np.dot(dp, fwd_k) / 2.5, -1.0, 1.0))
            rl = float(np.clip(np.dot(dp, left_k) / 2.5, -1.0, 1.0))
            best = (rf, rl, float(np.clip(d / 2.5, 0.0, 1.0)))
    return best


class _Racer:
    """One lane of a race: who drives it, and that duck's race state."""

    def __init__(self, kind, name, walker, high=None, bot=None):
        self.kind = kind            # "learner" | "team" | "bot"
        self.name = name
        self.walker = walker        # what the runner calls at 50 Hz: LowLevel (teams) or RecoverableWalker (bots)
        self.high = high            # callable obs16 -> action3, for kind == "team"
        self.bot = bot              # key of BOTS, for kind == "bot"
        self.role = BOTS[bot][2] if bot else "team"
        self.tactic_row = BOTS[bot][1] if bot else None
        self.livery, self.color = LIVERIES[0]
        self.reset()

    @property
    def commanded(self):
        """True for ducks driven by a high-level policy (teams and the learner)."""
        return self.kind != "bot"

    @property
    def busy(self):
        """Down on the ground: a team duck that has fallen, or a scripted duck in its recovery."""
        return self.fallen if self.commanded else self.walker.active

    def reset(self):
        self.walker.reset()
        self.cmd = (0.0, 0.0, 0.0)                # vx, vy, wz from the high level
        self.bot_cmd = (0.35, 0.0, 0.0, None)    # vx, lat_shift, lat_vel, strike_err (scripted ducks)
        self.status = "running"
        self.time = None
        self.tipped = 0
        self.falls = 0
        self.fallen = False
        self.upright_steps = 0
        self.grace = 0
        self.shove_cd = 0
        self.decisions = 0


class ViennaRace:
    """Four ducks in one shared MuJoCo world. The single code path for practice and the final.

    lineup: four entries, one per lane (lane 0 = -0.78 m, the outermost lane in every corner), each "learner",
            a key of BOTS, a Team(high, low), or a bare high-level callable (low = base_walker).
    learner_low: the learner's low-level policy (None = base_walker.onnx).
    practice_shove: BAD ducks deliver a scripted toppling shove to the learner on
            contact (practice only).
    """

    def __init__(self, lineup=("learner",) + PRACTICE_FIELD, names=None, liveries=None, learner_low=None,
                 max_race_s=MAX_RACE_S, record_trace=False, practice_shove=True):
        self.event = load_event("vienna-ring-20m")
        self.race_dist = float(TRACK.get("race_distance_m", 13.5))
        self.starts = staggered_starts(self.race_dist)
        self.yaws_start = [s.yaw_deg for _, s in self.starts]
        self.max_steps = round(float(max_race_s) / CTRL_DT)
        self.record_trace = bool(record_trace)
        self.practice_shove = bool(practice_shove)

        ckpt = HERE / "checkpoints"
        self._bot_walkers = {key: load_policy(ckpt / spec[0]) for key, spec in BOTS.items()}
        self._tactics = TacticalPolicySet(ckpt / "opponents_tactics.npz")

        layout = [("legs", s) for _, s in self.starts]
        self._model = compile_stage(self.event, layout, strip_visuals=False)
        self._fall_steps = round(self.event.termination.fall_hold_s / CTRL_DT)
        self._base_cmd = np.asarray(self.event.command_at(0.3), dtype=np.float64)

        self.racers = []
        self.set_lineup(lineup, names=names, liveries=liveries, learner_low=learner_low)
        self._sim = None
        self._adrs = None
        self._laps = None
        self._costs = None
        self.step_count = 0
        self.unstable = False
        self.seed = None
        self._renderer = None
        self._trace_frames = []

    # ------------------------------------------------------------------ setup
    def set_lineup(self, lineup, names=None, liveries=None, learner_low=None):
        """Assign who drives each lane; takes effect at the next reset()."""
        lineup = list(lineup)
        if len(lineup) != N_DUCKS:
            raise ValueError(f"lineup needs {N_DUCKS} entries (one per lane), got {len(lineup)}")
        if sum(1 for e in lineup if isinstance(e, str) and e == "learner") > 1:
            raise ValueError("at most one lane can be the learner")
        racers = []
        for lane, entry in enumerate(lineup):
            name = names[lane] if names is not None else None
            if isinstance(entry, str) and entry == "learner":
                r = _Racer("learner", name or "Student", LowLevel(as_low_level(learner_low)))
            elif isinstance(entry, str):
                if entry not in BOTS:
                    raise ValueError(f"unknown duck {entry!r}; use 'learner', a Team, or one of {sorted(BOTS)}")
                r = _Racer("bot", name or BOT_NAMES[entry], RecoverableWalker(self._bot_walkers[entry]), bot=entry)
            else:
                team = entry if isinstance(entry, Team) else Team(high=entry)
                if not (callable(team.high) or hasattr(team.high, "act")):
                    raise ValueError(f"lane {lane}: {entry!r} has no callable high-level policy")
                r = _Racer("team", name or team.name or getattr(team.high, "name", f"Team {lane}"),
                           LowLevel(as_low_level(team.low)), high=team.high)
            r.livery, r.color = (liveries[lane] if liveries is not None else LIVERIES[lane])
            racers.append(r)
        self.racers = racers
        commanded = [k for k, r in enumerate(racers) if r.kind == "learner"] or \
                    [k for k, r in enumerate(racers) if r.kind == "team"] or [0]
        self.prefer = commanded[0]   # the duck BAD ducks hunt

    def reset(self, seed):
        """Start a race. Same seed and lineup -> bit-identical race."""
        for r in self.racers:
            r.reset()
        self.seed = int(seed)
        policies = [r.walker for r in self.racers]
        self._sim, _ = _start(self.event, self._model, policies, self.yaws_start, self.seed, [np.zeros(13)] * N_DUCKS)
        data = self._sim.data
        adrs = [d.adr for d in self._sim.ducks]
        self._adrs = adrs

        for a, (_, start) in zip(adrs, self.starts):
            cx, cy = float(data.qpos[a.free]), float(data.qpos[a.free + 1])
            data.qpos[a.free : a.free + 2] = [start.x, start.y]
            data.qpos[a.free + 2] += height_at(start.x, start.y) - height_at(cx, cy)
            dof = int(self._model.jnt_dofadr[self._model.body_jntadr[a.trunk]])
            data.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(self._model, data)

        self._laps = [
            PolygonLap(
                self.event.course,
                data.qpos[a.free : a.free + 2],
                lateral_offset=TRACK["start_lateral_m"][k],
                start_segment=self.starts[k][0],
                race_distance_m=self.race_dist,
            )
            for k, a in enumerate(adrs)
        ]
        self._costs = ContactCosts(self._model, adrs)
        self.step_count = 0
        self.unstable = False
        self._trace_frames = []
        if self.record_trace:
            self._append_trace_frame(np.zeros(N_DUCKS, dtype=int))

    @property
    def running(self):
        return any(r.status == "running" for r in self.racers)

    @property
    def done(self):
        return self.unstable or not self.running or self.step_count >= self.max_steps

    def _poses(self):
        data = self._sim.data
        positions = [data.qpos[a.free : a.free + 2].copy() for a in self._adrs]
        yaws = []
        for a in self._adrs:
            rm = data.xmat[a.trunk].reshape(3, 3)
            yaws.append(float(np.arctan2(rm[1, 0], rm[0, 0])))
        return positions, yaws

    def observe(self, k):
        """The 16-D command observation of the duck in lane k (see module docstring)."""
        data, adrs, laps, costs = self._sim.data, self._adrs, self._laps, self._costs
        positions, yaws = self._poses()
        lap = laps[k]
        rm = data.xmat[adrs[k].trunk].reshape(3, 3)
        dof = int(self._model.jnt_dofadr[self._model.body_jntadr[adrs[k].trunk]])
        vel = data.qvel[dof : dof + 2]
        fwd_speed = float(vel[0] * np.cos(yaws[k]) + vel[1] * np.sin(yaws[k]))
        max_other = max(laps[j].progress for j in range(N_DUCKS) if j != k)

        others = [j for j in range(N_DUCKS) if j != k and self.racers[j].status == "running"]
        rivals = [j for j in others if self.racers[j].role != "clean"]
        cleans = [j for j in others if self.racers[j].role == "clean"]
        rv_fwd, rv_left, rv_dist = _nearest(k, rivals, positions, yaws)
        cl_fwd, cl_left, cl_dist = _nearest(k, cleans, positions, yaws)

        return np.array(
            [
                float(np.clip((self.race_dist - lap.progress) / self.race_dist, 0.0, 1.0)),
                float(np.clip(lap.signed_lateral_error(positions[k]) / 0.5, -1.0, 1.0)),
                float(np.clip(lap.heading_error(yaws[k]) / np.pi, -1.0, 1.0)),
                1.0 if lap.segment == 3 else 0.0,
                1.0 if lap.segment >= 5 else 0.0,
                float(np.clip((max_other - lap.progress) / 4.0, -1.0, 1.0)),
                float(-rm[2, 2]),
                float(np.clip(fwd_speed / 0.6, -1.0, 1.0)),
                1.0 if lap.out_of_lane else 0.0,
                rv_fwd,
                rv_left,
                rv_dist,
                cl_fwd,
                cl_left,
                cl_dist,
                float(min(1.0, costs.takedowns[k] / 2.0)),
            ],
            dtype=np.float32,
        )

    def set_command(self, k, action):
        """Hold the walking command of lane k until its next decision."""
        self.racers[k].cmd = map_command(action)
        self.racers[k].decisions += 1

    # ------------------------------------------------------------------ stepping
    def _decide_policies(self):
        for k, r in enumerate(self.racers):
            if r.kind == "team" and r.status == "running":
                fn = r.high.act if hasattr(r.high, "act") else r.high
                self.set_command(k, fn(self.observe(k)))

    def _plan_bots(self):
        if not any(r.kind == "bot" and r.status == "running" for r in self.racers):
            return
        pos, yaws = self._poses()
        obs_statuses = ["recovering" if (r.commanded and r.busy) else r.status for r in self.racers]
        roles = ["bad" if r.role == "bad" else "clean" for r in self.racers]
        for k, r in enumerate(self.racers):
            if r.kind == "bot" and r.status == "running":
                obs_t = build_tactical_obs(k, self._laps, pos, yaws, obs_statuses, self._costs.takedowns,
                                           roles=roles, prefer=self.prefer)
                raw_t = self._tactics.act(r.tactic_row, obs_t)
                r.bot_cmd = map_tactical_action(
                    raw_t, r.role, self._laps[k].lateral_offset,
                    self._laps[k].signed_lateral_error(pos[k]), obs=obs_t, ambush_late=(r.bot == "bad4"),
                )

    def _commands(self):
        """The 13-number command each duck's 50 Hz policy sees: (vx, vy, wz) + 10 zeros (head/body pose)."""
        commands = []
        for k, (r, a) in enumerate(zip(self.racers, self._adrs)):
            cmd = np.zeros(13)
            if r.status != "running":
                commands.append(cmd)
                continue
            if r.commanded:
                cmd[0:3] = r.cmd
            else:
                p = self._sim.data.qpos[a.free : a.free + 2]
                rm = self._sim.data.xmat[a.trunk].reshape(3, 3)
                yaw = float(np.arctan2(rm[1, 0], rm[0, 0]))
                vx, ls, lv, se = r.bot_cmd
                cb = self._base_cmd.copy()
                cb[0] = vx
                cmd = self._laps[k].command(p, yaw, cb, lateral_shift=ls, lateral_vel=lv, strike_err=se)
            commands.append(cmd)
        return commands

    def substep(self):
        """Advance one 0.02 s control step. Sets self.unstable if MuJoCo had to reset the state."""
        if self.step_count % DECISION_STRIDE == 0:
            self._decide_policies()
        if self.step_count % TACTIC_STRIDE == 0:
            self._plan_bots()
        self._sim.step(self._commands())
        self.step_count += 1
        if _reset_by_mujoco(self._sim.data):
            self.unstable = True
            return
        self._post_substep_update()

    def run(self):
        """Run until every duck has finished or fallen for good, the clock hits 85 s, or physics fails."""
        while not self.done:
            self.substep()
        for r in self.racers:
            if r.status == "running":
                r.status = "timeout"
        return self.standings()

    def _post_substep_update(self):
        racers, data = self.racers, self._sim.data
        flags, _, _ = self._costs.step(
            self._model,
            data,
            [lap.offtrack for lap in self._laps],
            active=[r.status == "running" for r in racers],
            out_of_lane=[lap.out_of_lane for lap in self._laps],
        )
        for r in racers:
            if r.grace > 0:
                r.grace -= 1
            if r.shove_cd > 0:
                r.shove_cd -= 1
        # Practice only: when an active BAD duck reaches the hunted duck (direct close contact),
        # apply a lateral/toppling tackle impulse so non-evading students actually fall and must get up.
        t = self.prefer
        tgt = racers[t]
        if self.practice_shove and tgt.commanded and tgt.status == "running" and not tgt.busy:
            p0 = data.qpos[self._adrs[t].free : self._adrs[t].free + 2]
            for b, rb in enumerate(racers):
                if b == t or rb.role != "bad" or rb.status != "running" or rb.busy or rb.shove_cd > 0:
                    continue
                pb = data.qpos[self._adrs[b].free : self._adrs[b].free + 2]
                dp = p0 - pb
                dist = float(np.linalg.norm(dp))
                if dist < 0.18:
                    u = dp / max(1e-4, dist)
                    dof0 = int(self._model.jnt_dofadr[self._model.body_jntadr[self._adrs[t].trunk]])
                    # Toppling shove in the impact direction (lin vel + roll/pitch angular kick)
                    data.qvel[dof0 : dof0 + 2] += 1.4 * u
                    data.qvel[dof0 + 3 : dof0 + 5] += 11.0 * np.array([-u[1], u[0]])
                    # Record the duck-to-duck hit so ContactCosts attributes the takedown to BAD duck b
                    self._costs.last_duck_attacker[t] = b
                    self._costs.last_duck_hit_t[t] = float(data.time)
                    rb.shove_cd = 500  # 10.0 s cooldown between tackles of one BAD duck
                    break
        for k, (r, a) in enumerate(zip(racers, self._adrs)):
            if r.status != "running":
                continue
            rm = data.xmat[a.trunk].reshape(3, 3)
            self._laps[k].update(data.qpos[a.free : a.free + 2])
            upright_z = -rm[2, 2]
            if r.commanded:
                # Team duck: count the fall (and blame a takedown), then wait for its own
                # low-level policy to get it up again. The clock keeps running.
                if not r.fallen:
                    r.tipped = r.tipped + 1 if upright_z > self.event.termination.fall_gravity_z else 0
                    if r.tipped >= self._fall_steps:
                        r.fallen, r.tipped, r.upright_steps = True, 0, 0
                        r.falls += 1
                        self._costs.record_fall(k, float(data.time))
                else:
                    r.upright_steps = r.upright_steps + 1 if upright_z < UPRIGHT_GZ else 0
                    if r.upright_steps >= UPRIGHT_STEPS:
                        r.fallen = False
                if self._laps[k].finished:
                    r.status = "finish"
                    r.time = self.step_count * CTRL_DT
                continue
            # Scripted practice duck: keyframe recovery.
            if r.walker.active:
                r.tipped = 0
                r.grace = 100  # 2.0 s grace window after standing back up
                continue
            if r.grace > 0:
                r.tipped = 0
            else:
                r.tipped = r.tipped + 1 if upright_z > self.event.termination.fall_gravity_z else 0
            if r.tipped >= self._fall_steps:
                r.falls += 1
                self._costs.record_fall(k, float(data.time))
                r.tipped = 0
                r.walker.start_recovery()
                r.grace = 125
            elif self._laps[k].finished:
                r.status = "finish"
                r.time = self.step_count * CTRL_DT
        if self.record_trace:
            self._append_trace_frame(flags)

    # ------------------------------------------------------------------ results
    def standings(self):
        """Per-lane result dicts, with `rank` 1..4 (ties broken by lane; the referee scores dead heats itself)."""
        racers, costs, laps = self.racers, self._costs, self._laps

        def adjusted(k):
            return None if racers[k].time is None else float(racers[k].time + costs.total[k])

        order = sorted(
            range(N_DUCKS),
            key=lambda k: (
                0 if racers[k].status == "finish" else 1,
                adjusted(k) if racers[k].time is not None else 1e9,
                -laps[k].progress,
            ),
        )
        ranks = {k: i + 1 for i, k in enumerate(order)}
        return [
            {
                "lane": k,
                "name": r.name,
                "kind": r.kind,
                "role": r.role,
                "rank": ranks[k],
                "status": r.status,
                "time_s": r.time,
                "progress_m": float(laps[k].progress),
                "lane_violation_s": float(costs.lane_penalty[k]),
                "contacts": int(costs.events[k]),
                "takedowns": int(costs.takedowns[k]),
                "falls": int(r.falls),
                "fallen": bool(r.fallen),
                "penalty_s": float(costs.total[k]),
                "adjusted_time_s": adjusted(k),
            }
            for k, r in enumerate(racers)
        ]

    def _append_trace_frame(self, flags):
        frame = np.zeros((N_DUCKS, VIZ_WIDTH), dtype="<f4")
        self._sim.record(frame[:, :TRACE_WIDTH])
        for k, r in enumerate(self.racers):
            st_idx = _STATUS_NAMES.index(r.status) if r.status in _STATUS_NAMES else 0
            frame[k, 21:] = [
                float(self._laps[k].progress),
                min(int(self._laps[k].segment), 8),
                int(flags[k]),
                st_idx,
                float(self._costs.total[k]),
            ]
        self._trace_frames.append(frame)

    def export_visualizer_trace(self, out_dir, label="Vienna 4-Duck Race"):
        """Write race-multi.{bin,json} for the Three.js Vienna 3D visualizer."""
        if not self._trace_frames:
            raise RuntimeError("No trace frames recorded; create the race with record_trace=True.")
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        arr = np.stack(self._trace_frames, axis=0).astype("<f4")
        arr.tofile(dest / "race-multi.bin")
        entries = self.standings()
        winner = min(entries, key=lambda e: e["rank"])
        viz_entries = [
            {
                "name": e["name"],
                "role": e["role"],
                "rank": e["rank"],
                "livery": r.livery,
                "color": r.color,
                "status": e["status"],
                "time_s": e["time_s"],
                "progress_m": e["progress_m"],
                "start_route_m": float(self._laps[k].start_route_m),
                "penalty_s": e["penalty_s"],
                "adjusted_time_s": e["adjusted_time_s"],
                "lane_violation_s": e["lane_violation_s"],
                "takedowns": e["takedowns"],
            }
            for k, (e, r) in enumerate(zip(entries, self.racers))
        ]
        meta = {
            "mode": "race",
            "policy_label": label,
            "dt": CTRL_DT,
            "frames": int(arr.shape[0]),
            "width": VIZ_WIDTH,
            "ducks": N_DUCKS,
            "layout": "frame-duck-column",
            "duration_s": float((arr.shape[0] - 1) * CTRL_DT),
            "runner_version": RUNNER_VERSION,
            "seed": int(self.seed),
            "shared_physics": True,
            "city_collisions": True,
            "staggered_starts": True,
            "race_distance_m": self.race_dist,
            "track_width_m": float(TRACK["width_m"]),
            "penalty_rules": TRACK["penalties"],
            "winner": winner["name"] if winner["status"] == "finish" else None,
            "entries": viz_entries,
        }
        (dest / "race-multi.json").write_text(json.dumps(meta, indent=2) + "\n")
        return dest / "race-multi.bin", dest / "race-multi.json"

    def render(self, follow=None, height=432, width=640):
        """Chase camera behind lane `follow` (default: the leading running duck)."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self._model, height=height, width=width)
            # Shadows and reflections make the software (EGL) renderer ~4x slower for no real gain.
            self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        if follow is None:
            live = [k for k, r in enumerate(self.racers) if r.status == "running"] or list(range(N_DUCKS))
            follow = max(live, key=lambda k: self._laps[k].progress)
        cam = mujoco.MjvCamera()
        a0 = self._adrs[follow]
        p = self._sim.data.qpos[a0.free : a0.free + 3]
        rm = self._sim.data.xmat[a0.trunk].reshape(3, 3)
        yaw = float(np.arctan2(rm[1, 0], rm[0, 0]))
        cam.lookat[:] = [p[0] + 0.35 * np.cos(yaw), p[1] + 0.35 * np.sin(yaw), p[2] + 0.06]
        cam.distance = 2.0
        cam.azimuth = float(np.degrees(yaw) + 180.0 - 15.0)
        cam.elevation = -22.0
        self._renderer.update_scene(self._sim.data, camera=cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def _as_opponent(spec):
    """A bot key, a Team, a high-level callable, or a submission folder (high.onnx + low.onnx)."""
    if isinstance(spec, Team) or callable(spec) or (isinstance(spec, str) and spec in BOTS):
        return spec
    path = Path(spec)
    if path.is_dir():
        from submission import load_submission

        high, low, team = load_submission(path)
        return Team(high=high, low=low, name=str(team["team"]))
    raise ValueError(f"opponent {spec!r} is not one of {sorted(BOTS)}, a Team, a callable, or a submission folder")


class ViennaTournamentEnv(gym.Env):
    """High-level training environment: your high-level policy drives one lane at 5 Hz.

    lane:       0..3, or "random" to draw a new lane every reset. One policy must race in
                every lane; the observation is lane-relative, so train on all of them.
    low_level:  your low-level policy for the learner duck: None (base_walker.onnx, the shipped
                gait: it walks but cannot get up), a path to a low.onnx, or a callable obs61 -> action14.
    opponents:  three entries for the other lanes, filled in lane order: "clean", "bad3",
                "bad4", a Team(high, low), or a submission folder (self-play).
                Default: the practice field ("clean", "bad3", "bad4").
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        lane=0,
        low_level=None,
        opponents=PRACTICE_FIELD,
        max_episode_s=MAX_RACE_S,
        render_mode=None,
        record_trace=False,
        practice_shove=True,
        decision_stride=DECISION_STRIDE,
    ):
        super().__init__()
        if not (lane == "random" or lane in range(N_DUCKS)):
            raise ValueError(f"lane must be 0..{N_DUCKS - 1} or 'random', got {lane!r}")
        opponents = [_as_opponent(o) for o in opponents]
        if len(opponents) != N_DUCKS - 1:
            raise ValueError(f"need {N_DUCKS - 1} opponents, got {len(opponents)}")
        self.decision_stride = int(decision_stride)
        self.render_mode = render_mode
        self.lane_mode = lane
        self.opponents = opponents
        self.low_level = as_low_level(low_level)
        self.lane = 0 if lane == "random" else int(lane)
        self.race = ViennaRace(self._lineup(self.lane), learner_low=self.low_level, max_race_s=max_episode_s,
                               record_trace=record_trace, practice_shove=practice_shove)
        self.race_dist = self.race.race_dist
        self.max_steps = self.race.max_steps
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self._last_subframes = []

    def _lineup(self, lane):
        others = iter(self.opponents)
        return ["learner" if k == lane else next(others) for k in range(N_DUCKS)]

    # Read-only views used by tests and notebooks.
    roles = property(lambda self: [r.role for r in self.race.racers])
    starts = property(lambda self: self.race.starts)
    _model = property(lambda self: self.race._model)
    _sim = property(lambda self: self.race._sim)
    _adrs = property(lambda self: self.race._adrs)
    _laps = property(lambda self: self.race._laps)
    _costs = property(lambda self: self.race._costs)
    _step_count = property(lambda self: self.race.step_count)

    @property
    def learner(self):
        return self.race.racers[self.lane]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        sim_seed = int(seed) if seed is not None else int(self.np_random.integers(1, 100_000))
        lane = (options or {}).get("lane", self.lane_mode)
        if lane == "random":
            lane = int(self.np_random.integers(0, N_DUCKS))
        if int(lane) != self.lane or self.race.racers[int(lane)].kind != "learner":
            self.lane = int(lane)
            self.race.set_lineup(self._lineup(self.lane), learner_low=self.low_level)
        self.race.reset(sim_seed)
        return self.race.observe(self.lane), {"lane": self.lane}

    def step(self, action):
        race, k, me = self.race, self.lane, self.learner
        race.set_command(k, action)
        costs = race._costs
        prev_prog = float(race._laps[k].progress)
        prev_pen = float(costs.total[k])
        prev_lane_pen = float(costs.lane_penalty[k])
        prev_falls = int(me.falls)

        steps_run = 0
        self._last_subframes = []
        for sub in range(self.decision_stride):
            race.substep()
            steps_run += 1
            if self.render_mode == "rgb_array" and sub % 2 == 1:
                self._last_subframes.append(self.render())
            if race.unstable:
                me.status = "fall"
                break
            if me.status != "running" or race.step_count >= race.max_steps:
                break

        dp = float(race._laps[k].progress) - prev_prog
        d_pen = float(costs.total[k]) - prev_pen
        d_lane = float(costs.lane_penalty[k]) - prev_lane_pen
        d_falls = int(me.falls) - prev_falls
        dt_elapsed = steps_run * CTRL_DT

        # Default reward (a suggestion; wrap the env to write your own). Only the race result counts.
        rew = 12.0 * dp - 0.40 * dt_elapsed - 1.5 * d_lane - 0.5 * max(0.0, d_pen - d_lane) - 15.0 * d_falls

        terminated = me.status in ("finish", "fall")
        truncated = bool(race.step_count >= race.max_steps and not terminated)
        adjusted = None if me.time is None else float(me.time + costs.total[k])
        if me.status == "fall":
            rew -= 40.0
        elif me.status == "finish":
            rew += 50.0 + max(0.0, 65.0 - adjusted) * 1.5

        entries = race.standings()
        info = {
            "lane": k,
            "status": me.status,
            "command": tuple(float(c) for c in me.cmd),
            "time_s": me.time,
            "progress_m": float(race._laps[k].progress),
            "penalty_s": float(costs.total[k]),
            "lane_violation_s": float(costs.lane_penalty[k]),
            "takedowns": int(costs.takedowns[k]),
            "falls": int(me.falls),
            "fallen": bool(me.fallen),
            "adjusted_time_s": adjusted,
            "rank": entries[k]["rank"],
            "entries": entries,
        }
        return race.observe(k), float(rew), terminated, truncated, info

    def finish_remaining_opponents(self):
        """Run the opponents to the end after you finish, for a complete result. Returns (your rank, entries)."""
        entries = self.race.run()
        return entries[self.lane]["rank"], entries

    def export_visualizer_trace(self, out_dir, label="Student vs practice field"):
        return self.race.export_visualizer_trace(out_dir, label=label)

    def render(self):
        return self.race.render(follow=self.lane)

    def close(self):
        self.race.close()
