"""Hand-tuned lane follower for the high level (race action space).
obs[1] lat_err: + = left of lane centre (m/0.5, clipped at +-1);  obs[2] yaw_err: + = heading clockwise of track (/pi)
action a -> vx = 0.5 + a0, vy = 0.5 a1, wz = 2.5 a2 (ccw +)."""
import numpy as np

def make_controller(k_lat=1.2, k_yaw=2.0, vx=0.3, wz_max=1.0, psi_max=0.6, slow_turn=0.5):
    def pol(o):
        y = float(o[1]) * 0.5                    # m, left +
        psi = -float(o[2]) * np.pi               # heading vs track, ccw +
        psi_des = np.clip(-k_lat * y / 0.26, -psi_max, psi_max)   # head back toward the line
        wz = np.clip(k_yaw * (psi_des - psi), -wz_max, wz_max)
        v = vx * (1.0 - slow_turn * min(1.0, abs(psi_des - psi) / 1.0))   # slow down while turning hard
        return np.array([v - 0.5, 0.0, wz / 2.5], np.float32)
    return pol
