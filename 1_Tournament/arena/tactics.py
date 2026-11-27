"""Competitive multi-duck tactical observations and pure-NumPy PPO policy inference."""
import math
import numpy as np

TACTIC_OBS_DIM = 12


def _nearest_rival(k, laps, positions, yaws, statuses, roles=None, prefer=0):
    """Return (rel_fwd, rel_left, dist_norm, on_washboard, in_strike_range) in body frame.

    `prefer` is the duck a BAD duck hunts first (the learner in practice).
    """
    p_k = np.asarray(positions[k][:2], dtype=float)
    yaw_k = float(yaws[k]) if yaws is not None else 0.0
    fwd_k = np.array([math.cos(yaw_k), math.sin(yaw_k)], dtype=float)
    left_k = np.array([-math.sin(yaw_k), math.cos(yaw_k)], dtype=float)
    is_bad = roles is not None and roles[k] == "bad"
    has_clean_target = is_bad and any(
        j != k and statuses[j] == "running" and roles[j] == "clean"
        for j in range(len(laps))
    )
    # Both BAD ducks actively hunt the preferred duck (the learner) so students must
    # learn both evasion and fall recovery; if it is recovering/down, hunt any running clean duck.
    pref_idx = prefer
    best_score = 1e9
    best = (0.0, 0.0, 1.0, 0.0, 0.0)
    for j in range(len(laps)):
        if j == k or statuses[j] != "running":
            continue
        if has_clean_target and roles[j] != "clean":
            continue
        p_j = np.asarray(positions[j][:2], dtype=float)
        dp_raw = p_j - p_k
        d = float(np.linalg.norm(dp_raw))
        rf_raw = float(np.dot(dp_raw, fwd_k))
        score = d + (0.6 if (is_bad and rf_raw < -0.45) else 0.0) - (6.0 if (is_bad and j == pref_idx) else 0.0)
        if score < best_score:
            best_score = score
            rm_j = yaws[j] if yaws is not None else 0.0
            fwd_j = np.array([math.cos(rm_j), math.sin(rm_j)], dtype=float)
            # Lead the target slightly along its heading for clean side/front body-checks
            aim_dp = (p_j + (0.18 * fwd_j if is_bad else 0.0)) - p_k
            rf = float(np.dot(aim_dp, fwd_k))
            rl = float(np.dot(aim_dp, left_k))
            rel_fwd = float(np.clip(rf / 2.5, -1.0, 1.0))
            rel_left = float(np.clip(rl / 2.5, -1.0, 1.0))
            w_dist = float(np.clip(d / 2.5, 0.0, 1.0))
            on_wb = 1.0 if laps[j].segment in (3, 4) else 0.0
            in_range = 1.0 if (d <= 4.0 and rf_raw > -0.60) else 0.0
            best = (rel_fwd, rel_left, w_dist, on_wb, in_range)
    return best


def build_tactical_obs(k, laps, positions, yaws, statuses, takedowns, roles=None, prefer=0):
    """Build 12-D competitive observation for duck `k` in the shared arena."""
    lap = laps[k]
    total = max(1e-6, float(lap.total_length))
    rem_norm = float(np.clip((total - lap.progress) / total, 0.0, 1.0))
    lat_err = float(np.clip(lap.signed_lateral_error(positions[k]) / 0.5, -1.0, 1.0))
    yaw_err = float(np.clip(lap.heading_error(yaws[k]) / math.pi, -1.0, 1.0))
    in_bump = 1.0 if lap.segment == 3 else 0.0
    in_hill = 1.0 if lap.segment >= 5 else 0.0
    max_other = max(
        (laps[j].progress for j in range(len(laps)) if j != k),
        default=lap.progress,
    )
    lead_gap = float(np.clip((max_other - lap.progress) / 4.0, -1.0, 1.0))
    rel_fwd, rel_left, w_dist, on_wb, alive = _nearest_rival(k, laps, positions, yaws, statuses, roles=roles, prefer=prefer)
    td_norm = float(min(1.0, takedowns[k] / 2.0))
    return np.array(
        [
            rem_norm,
            lat_err,
            yaw_err,
            in_bump,
            in_hill,
            lead_gap,
            rel_fwd,
            rel_left,
            w_dist,
            on_wb,
            alive,
            td_norm,
        ],
        dtype=np.float32,
    )


def map_tactical_action(raw_action, role, own_lat, lat_err, obs=None, ambush_late=None):
    """Map raw action into (target_vx, lateral_shift, lateral_vel, strike_err).

    `ambush_late` marks the BAD duck that waits until mid-course (Duck 4). When it is
    None the lane decides, as before: the duck in the outermost lane waits.
    """
    u0 = float(np.tanh(raw_action[0]))
    u1 = float(np.tanh(raw_action[1]))
    if role == "clean":
        target_vx = 0.34 + 0.02 * u0  # [0.32, 0.36] steady clean baseline — finishes reliably, not too fast
        lat_shift = 0.03 * u1         # stays strictly inside +/-0.26 m lane
        return target_vx, lat_shift, 0.0, None
    # BAD actors: each BAD duck hunts Duck 1 for 1 clean knockdown, then sprints back to its lane to FINISH the race!
    # Duck 3 (own_lat ~ +0.26) attacks early; Duck 4 (own_lat ~ +0.78) ambushes mid-course (rem_norm < 0.74).
    rem_norm = float(obs[0]) if obs is not None else 1.0
    already_scored = obs is not None and float(obs[11]) >= 0.5
    is_duck4 = own_lat > 0.50 if ambush_late is None else bool(ambush_late)
    ambush_ready = (not is_duck4) or (rem_norm < 0.78)
    in_range = obs is not None and float(obs[10]) > 0.5
    safe_margin = abs(own_lat + lat_err) < 1.12  # track kerb is at +/-1.20 m; allow crossing all the way to Lane 0 (-0.78 m)!
    if ambush_ready and in_range and (not already_scored) and (rem_norm > 0.15) and safe_margin:
        rf_lead = float(obs[6]) * 2.5
        rl_tgt = float(obs[7]) * 2.5
        if rf_lead < -0.10:
            # Slightly ahead of Student: pace down & cut across into Student's path
            target_vx = 0.25
            strike_err = float(np.clip(0.85 * math.atan2(rl_tgt, max(0.25, abs(rf_lead))), -0.75, 0.75))
            return target_vx, 0.0, 0.0, strike_err
        target_vx = 0.50 + 0.04 * u0  # [0.46, 0.54] fast, rock-stable intercept speed
        bearing = float(math.atan2(rl_tgt, max(0.20, rf_lead)))
        strike_err = float(np.clip(0.95 * bearing, -0.80, 0.80))
        return target_vx, 0.0, 0.0, strike_err
    # Outside ambush or after scoring takedown: sprint cleanly in own lane to FINISH the race!
    target_vx = 0.46 + 0.04 * u0
    lat_shift = 0.0
    return target_vx, lat_shift, 0.0, None


class TacticalPolicySet:
    """Pure-NumPy inference wrapper for trained multi-agent PPO tactical policies."""

    def __init__(self, weights_path):
        data = np.load(weights_path, allow_pickle=False)
        self.roles = [str(r) for r in data["roles"]]
        self.n = len(self.roles)
        self.layers = []
        for k in range(self.n):
            self.layers.append(
                [
                    (data[f"d{k}_w0"], data[f"d{k}_b0"]),
                    (data[f"d{k}_w1"], data[f"d{k}_b1"]),
                    (data[f"d{k}_w2"], data[f"d{k}_b2"]),
                ]
            )

    def act(self, k, obs):
        x = np.asarray(obs, dtype=np.float32)
        for idx, (w, b) in enumerate(self.layers[k]):
            x = x @ w.T + b
            if idx < 2:
                x = np.tanh(x)
        return x
