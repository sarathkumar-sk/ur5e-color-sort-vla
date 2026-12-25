"""Hand-written controller using exact positions. Proves the task is solvable; seeds RL."""
import numpy as np

from . import config as C

TRAVEL_Z, GRASP_Z, RELEASE_Z = 0.14, 0.019, 0.085


class ScriptedPolicy:
    def __init__(self, noise=0.0, seed=0):
        self.noise, self.rng = noise, np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.phase, self.wait = "hover", 0

    def act(self, env):
        if env.steps == 0:
            self.reset()
        tcp, cube, bin_ = env.tcp(), env.cube_pos(env.target), env.bin_pos(env.target)
        yaw_err = 0.0
        if self.phase in ("hover", "descend"):
            now = env.ctrl.yaw_actual()
            options = env.cube_yaw(env.target) + np.arange(-4, 5) * np.pi / 2
            options = options[np.abs(options) <= C.YAW_LIMIT]
            yaw_err = float(options[np.argmin(np.abs(options - now))] - now)
        if self.phase in ("lift", "carry", "lower") and not env.held:
            self.phase = "hover"

        grip, goal = -1.0, None
        xy_off = np.linalg.norm(tcp[:2] - cube[:2])
        if self.phase == "hover":
            goal = [*cube[:2], TRAVEL_Z]
            if xy_off < 0.008 and abs(yaw_err) < 0.06:
                self.phase = "descend"
        if self.phase == "descend":
            goal = [*cube[:2], GRASP_Z]
            if xy_off > 0.02:
                self.phase = "hover"
            elif tcp[2] < GRASP_Z + 0.004:
                self.phase, self.wait = "close", 0
        if self.phase == "close":
            goal, grip = tcp, 1.0
            self.wait += 1
            if self.wait > 4:
                self.phase = "lift" if env.held else "hover"
        if self.phase == "lift":
            goal, grip = [*tcp[:2], TRAVEL_Z], 1.0
            if tcp[2] > 0.10:
                self.phase = "carry"
        if self.phase == "carry":
            goal, grip = [*bin_[:2], TRAVEL_Z], 1.0
            if np.linalg.norm(tcp[:2] - bin_[:2]) < 0.012:
                self.phase = "lower"
        if self.phase == "lower":
            goal, grip = [*bin_[:2], RELEASE_Z], 1.0
            if tcp[2] < RELEASE_Z + 0.006:
                self.phase, self.wait = "release", 0
        if self.phase == "release":
            goal, grip = [*bin_[:2], RELEASE_Z], -1.0
            self.wait += 1
            if self.wait > 12:
                self.phase = "hover"
        a = np.array([*(np.asarray(goal) - tcp) / C.STEP_POS, yaw_err / C.STEP_YAW, grip])
        if self.noise:
            a[:4] += self.rng.normal(0, self.noise, 4)
        return np.clip(a, -1, 1).astype(np.float32)
