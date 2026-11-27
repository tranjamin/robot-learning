"""Ordered polygon gates and a heading controller, in MuJoCo's XY plane.

The Vienna city has physical collision solids. A lap requires every gate in order and a
forward crossing of the finish; leaving the 0.8 m ribbon ends the attempt.
"""
import math
import numpy as np


def staggered_starts(race_distance_m=None):
    """Equal-distance starting poses (segment, Start) for all four lanes."""
    from .timeline import Start
    from .vienna_terrain import TRACK, POINTS, HEIGHTS, MITERS
    dist = float(TRACK.get("race_distance_m", 14.5) if race_distance_m is None else race_distance_m)
    starts = []
    for lat in TRACK["start_lateral_m"]:
        t = POINTS + MITERS * float(lat)
        v = np.roll(t, -1, axis=0) - t
        l2 = np.linalg.norm(v, axis=1)
        l3 = np.hypot(l2, np.roll(HEIGHTS, -1) - HEIGHTS)
        finish_s = (
            (0.0 - t[0, 0]) / v[0, 0] * l3[0]
            if t[0, 0] <= 0.0
            else -((1.0 - (0.0 - t[-1, 0]) / v[-1, 0]) * l3[-1])
        )
        s_along = float((l3.sum() + finish_s - dist) % l3.sum())
        cum = np.concatenate([[0.0], np.cumsum(l3)])
        seg = int(np.searchsorted(cum[1:], s_along, side="right")) % len(POINTS)
        frac = float((s_along - cum[seg]) / l3[seg])
        pos = t[seg] + frac * v[seg]
        yaw_deg = float(np.degrees(np.arctan2(v[seg, 1], v[seg, 0])))
        starts.append((seg, Start(x=float(pos[0]), y=float(pos[1]), yaw_deg=yaw_deg)))
    return starts


class PolygonLap:
    def __init__(self, course, position=(0.0, 0.0), lateral_offset=0., start_segment=0, race_distance_m=None):
        self.points = np.asarray(course.waypoints_m, dtype=float)
        self.ends = np.roll(self.points, -1, axis=0)
        self.vectors = self.ends - self.points
        self.lengths = np.linalg.norm(self.vectors, axis=1)
        self.units = self.vectors / self.lengths[:, None]
        from .vienna_terrain import TRACK, HEIGHTS, MITERS
        self.surface_lengths=np.hypot(self.lengths,np.roll(HEIGHTS,-1)-HEIGHTS)
        self.targets=self.points+MITERS*float(lateral_offset)
        self.target_ends=np.roll(self.targets,-1,axis=0)
        self.target_vectors=self.target_ends-self.targets
        self.target_lengths=np.linalg.norm(self.target_vectors,axis=1)
        self.target_units=self.target_vectors/self.target_lengths[:,None]
        self.target_surface_lengths=np.hypot(self.target_lengths,np.roll(HEIGHTS,-1)-HEIGHTS)
        self.width = course.width_m
        self.lateral_offset = float(lateral_offset)
        self.lane_half_width = float(TRACK.get("lane_half_width_m", 0.26))
        self.miters = MITERS
        self.total_length = float(course.length_m if race_distance_m is None else race_distance_m)
        self.segment = int(start_segment)
        self.previous = np.asarray(position[:2], dtype=float).copy()
        self.finished = False
        self.offtrack = False
        self.out_of_lane = False
        self.lane_deviation = 0.0
        along0 = float(np.clip(np.dot(self.previous - self.targets[self.segment], self.target_units[self.segment]), 0, self.target_lengths[self.segment]))
        self.start_route_m = float(sum(self.target_surface_lengths[:self.segment]) + along0 / self.target_lengths[self.segment] * self.target_surface_lengths[self.segment])
        self.progress = 0.0

    def update(self, position):
        p = np.asarray(position[:2], dtype=float)
        projections = np.clip(np.sum((p - self.points) * self.units, axis=1), 0, self.lengths)
        nearest = self.points + projections[:, None] * self.units
        self.offtrack = bool(np.min(np.linalg.norm(p - nearest, axis=1)) > self.width / 2)
        lane_proj = np.clip(np.sum((p - self.targets) * self.target_units, axis=1), 0, self.target_lengths)
        lane_nearest = self.targets + lane_proj[:, None] * self.target_units
        self.lane_deviation = float(np.min(np.linalg.norm(p - lane_nearest, axis=1)))
        self.out_of_lane = bool(self.lane_deviation > self.lane_half_width)
        if self.offtrack or self.finished:
            return self.progress
        i = self.segment
        end = self.ends[i]
        normal = (self.units[0].copy() if i == len(self.points) - 1
                  else self.units[i] + self.units[(i + 1) % len(self.points)])
        normal /= np.linalg.norm(normal)
        before, after = np.dot(self.previous - end, normal), np.dot(p - end, normal)
        if before < 0 <= after:
            crossing = self.previous + (p - self.previous) * (-before / (after - before))
            if np.linalg.norm(crossing - self.target_ends[i]) <= self.width / 2:
                self.segment += 1
                self.finished = self.segment == len(self.points)
        if self.finished:
            self.progress = self.total_length
        else:
            i = self.segment
            along = np.clip(np.dot(p - self.targets[i], self.target_units[i]), 0, self.target_lengths[i])
            route_s = float(sum(self.target_surface_lengths[:i]) + along / self.target_lengths[i] * self.target_surface_lengths[i])
            self.progress = max(0.0, route_s - self.start_route_m)
        self.previous = p.copy()
        return self.progress

    def signed_lateral_error(self, position):
        i = min(self.segment, len(self.points) - 1)
        p = np.asarray(position[:2], dtype=float)
        u = self.target_units[i]
        perp = np.array([-u[1], u[0]])
        return float(np.dot(p - self.targets[i], perp))

    def heading_error(self, yaw):
        i = min(self.segment, len(self.points) - 1)
        u = self.target_units[i]
        desired = math.atan2(u[1], u[0])
        return float(math.atan2(math.sin(desired - yaw), math.cos(desired - yaw)))

    def command(self, position, yaw, base, lateral_shift=0.0, lateral_vel=0.0, strike_err=None):
        """Pure pursuit steers the policy via its existing vx/vy/wz inputs."""
        if strike_err is not None:
            command = np.asarray(base, dtype=float).copy()
            command[0] *= max(0.35, math.cos(strike_err))
            command[1] = 0.0
            command[2] = float(np.clip(2.8 * strike_err, -1.2, 1.2))
            return command
        i = min(self.segment, len(self.points) - 1)
        p = np.asarray(position[:2])
        along = max(0.0, np.dot(p - self.targets[i], self.target_units[i])) + 0.24
        if abs(lateral_shift) < 1e-6:
            target = self.targets[i] + min(along, self.target_lengths[i]) * self.target_units[i]
            if along > self.target_lengths[i]:
                j = (i + 1) % len(self.points)
                target = self.targets[j] + min(along - self.target_lengths[i], self.target_lengths[j]) * self.target_units[j]
        else:
            shifted = self.points + self.miters * float(self.lateral_offset + lateral_shift)
            s_vecs = np.roll(shifted, -1, axis=0) - shifted
            s_lens = np.linalg.norm(s_vecs, axis=1)
            s_units = s_vecs / s_lens[:, None]
            s_along = max(0.0, np.dot(p - shifted[i], s_units[i])) + 0.24
            target = shifted[i] + min(s_along, s_lens[i]) * s_units[i]
            if s_along > s_lens[i]:
                j = (i + 1) % len(self.points)
                target = shifted[j] + min(s_along - s_lens[i], s_lens[j]) * s_units[j]
        delta = target - p
        desired = math.atan2(delta[1], delta[0])
        error = math.atan2(math.sin(desired - yaw), math.cos(desired - yaw))
        command = np.asarray(base, dtype=float).copy()
        command[0] *= max(0.15, math.cos(error))
        command[1] = float(np.clip(lateral_vel, -0.35, 0.35))
        command[2] = np.clip(2.5 * error, -1.2, 1.2)
        return command
