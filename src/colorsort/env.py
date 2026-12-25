"""One episode = one instruction: move the named cube into the bin of the same colour."""
import gymnasium as gym
import mujoco
import numpy as np

from . import config as C
from .control import CartesianController
from .scene import build_model

PADS = {side: [f"g_{side}_pad1", f"g_{side}_pad2"] for side in ("left", "right")}
PARKED = np.array([-1.5, 0.0, -0.75 + C.CUBE_HALF])  # unused cubes wait on the floor


class ColorSortEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, n_cubes=3, render_images=False, randomize_visuals=False):
        self.n_cubes, self.render_images = n_cubes, render_images
        self.randomize_visuals = randomize_visuals
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.ctrl = CartesianController(self.model, self.data)
        m = self.model
        self._cube_geom = {c: m.geom(f"cube_{c}").id for c in C.COLORS}
        self._cube_q = {c: m.joint(f"cube_{c}_joint").qposadr[0] for c in C.COLORS}
        self._cube_v = {c: m.joint(f"cube_{c}_joint").dofadr[0] for c in C.COLORS}
        self._bin_mocap = {c: m.body(f"bin_{c}").mocapid[0] for c in C.COLORS}
        self._pad = {s: {m.geom(g).id for g in gs} for s, gs in PADS.items()}
        self._all_pads = self._pad["left"] | self._pad["right"]
        self._finger_q = m.joint("g_right_driver_joint").qposadr[0]
        self._base_visuals = {k: getattr(m, k).copy() for k in
                              ("geom_rgba", "light_pos", "light_diffuse", "cam_pos", "cam_quat")}
        self._renderer = None
        self.on_substep = None  # optional hook, used by the live viewer
        self.action_space = gym.spaces.Box(-1, 1, (5,), np.float32)
        self.observation_space = gym.spaces.Box(-10, 10, (26,), np.float32)

    # ---------- state helpers (simulator-only information) ----------
    def cube_pos(self, c):
        a = self._cube_q[c]
        return self.data.qpos[a:a + 3].copy()

    def cube_yaw(self, c):
        a = self._cube_q[c]
        w, x, y, z = self.data.qpos[a + 3:a + 7]
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def bin_pos(self, c):
        return self.data.mocap_pos[self._bin_mocap[c]].copy()

    def tcp(self):
        return self.data.site_xpos[self.ctrl.site].copy()

    def place_cube(self, c, pos, yaw=0.0):
        a, v = self._cube_q[c], self._cube_v[c]
        self.data.qpos[a:a + 7] = [*pos, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qvel[v:v + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    def touching(self, c):
        """Which fingers touch cube c."""
        g, out = self._cube_geom[c], set()
        for a, b in self.data.contact.geom[: self.data.ncon]:
            other = b if a == g else a if b == g else None
            if other is not None:
                out |= {s for s, ids in self._pad.items() if other in ids}
        return out

    def in_bin(self, c, b):
        d = self.cube_pos(c) - self.bin_pos(b)
        return bool(np.abs(d[:2]).max() < C.BIN_INNER_HALF and -0.01 < d[2] < C.BIN_HEIGHT)

    def settled(self, c):
        v = self._cube_v[c]
        return bool(np.abs(self.data.qvel[v:v + 3]).max() < 0.03 and not self.touching(c))

    # ---------- episode ----------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng, opt = self.np_random, options or {}
        mujoco.mj_resetData(self.model, self.data)
        self.ctrl.reset()
        self.steps = 0
        target = str(rng.choice(C.COLORS))
        self.target = opt.get("target") or target
        others = [c for c in C.COLORS if c != self.target]
        rng.shuffle(others)
        self.active = [self.target] + others[: self.n_cubes - 1]
        slots = rng.permutation(3)
        for c, s in zip(C.COLORS, slots):
            self.data.mocap_pos[self._bin_mocap[c]] = [*C.BIN_SLOTS[s], 0]
        n_pre = int(rng.choice(3, p=[0.6, 0.25, 0.15]))
        pre = self.active[1:][:n_pre]
        if "prefilled" in opt:
            pre = list(opt["prefilled"])
        self.prefilled = [str(c) for c in pre]

        placed = []
        for c in C.COLORS:
            yaw = rng.uniform(-np.pi / 4, np.pi / 4)
            if c not in self.active:
                pos = PARKED + [0, 0.2 * C.COLORS.index(c), 0]
            elif c in self.prefilled:
                pos = self.bin_pos(c) + [*rng.uniform(-0.015, 0.015, 2), 0.004 + C.CUBE_HALF]
            else:
                while True:
                    xy = rng.uniform(C.CUBE_AREA[:, 0], C.CUBE_AREA[:, 1])
                    if all(np.linalg.norm(xy - p) >= C.CUBE_MIN_GAP for p in placed):
                        break
                placed.append(xy)
                pos = [*xy, C.CUBE_HALF]
            self.place_cube(c, pos, yaw)
        self._start = {c: self.cube_pos(c) for c in C.COLORS}
        for k, v in self._base_visuals.items():
            getattr(self.model, k)[:] = v
        if self.randomize_visuals:
            self._randomize_visuals(rng)
        mujoco.mj_forward(self.model, self.data)
        self._last_action = np.zeros(5)
        self._update_flags()
        self._phi = self._potential()
        return self._obs(), self._info()

    def _randomize_visuals(self, rng):
        m = self.model
        m.light_pos[0] += rng.uniform(-0.4, 0.4, 3) * [1, 1, 0.5]
        m.light_diffuse[0] *= rng.uniform(0.6, 1.35)
        g = m.geom("table").id
        m.geom_rgba[g, :3] = np.clip(rng.uniform(0.35, 0.9) + rng.uniform(-0.05, 0.05, 3), 0, 1)
        for c in C.COLORS:
            shade = rng.uniform(0.75, 1.15)
            for i in range(m.ngeom):
                if m.geom(i).name.startswith((f"cube_{c}", f"bin_{c}")):
                    m.geom_rgba[i, :3] = np.clip(np.array(C.RGB[c]) * shade, 0, 1)
        for cam in ("wrist", "overhead"):
            i = m.camera(cam).id
            m.cam_pos[i] += rng.uniform(-1, 1, 3) * (0.003 if cam == "wrist" else 0.015)
            q = np.array([1, *(rng.uniform(-1, 1, 3) * 0.01)])
            out = np.zeros(4)
            mujoco.mju_mulQuat(out, m.cam_quat[i], q / np.linalg.norm(q))
            m.cam_quat[i] = out

    def start_next(self, target):
        """Gives the next instruction on the same table, without resetting the scene."""
        self.prefilled = [c for c in self.active if c != target and self.in_bin(c, c)]
        self.target, self.steps = target, 0
        self.active = [target] + [c for c in self.active if c != target]
        self._last_action = np.zeros(5)
        self._update_flags()
        self._phi = self._potential()
        return self._obs()

    def step(self, action):
        action = np.clip(np.nan_to_num(np.asarray(action, float)), -1, 1)
        before = {c: self.cube_pos(c) for c in self.active}
        self.ctrl.apply(action)
        for i in range(C.SUBSTEPS):
            self.ctrl.interpolate((i + 1) / C.SUBSTEPS)
            mujoco.mj_step(self.model, self.data)
            if self.on_substep:
                self.on_substep(i)
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        self._update_flags()

        phi = self._potential()
        reward = 2.0 * (phi - self._phi) - 0.02
        self._phi = phi
        moved = sum(np.linalg.norm(self.cube_pos(c) - before[c]) for c in self.active[1:])
        reward -= 5.0 * min(moved, 0.1)
        reward -= 0.01 * float(np.square(action[:4] - self._last_action[:4]).sum())
        self._last_action = action
        lost = self.cube_pos(self.target)[2] < -0.03
        reward += 10.0 * self.success - 3.0 * (self.color_error or lost)
        terminated = bool(self.success or self.color_error or lost)
        return self._obs(), float(reward), terminated, self.steps >= C.MAX_STEPS, self._info()

    def _update_flags(self):
        t = self.target
        self.held = self.touching(t) == {"left", "right"}
        self.success = self.in_bin(t, t) and self.settled(t)
        wrong = any(self.in_bin(t, b) and self.settled(t) for b in C.COLORS if b != t)
        for c in self.active[1:]:
            if c not in self.prefilled:
                wrong |= any(self.in_bin(c, b) and self.settled(c) for b in C.COLORS)
        self.color_error = bool(wrong and not self.success)

    def _potential(self):
        t = self.target
        if self.in_bin(t, t):
            return 7.0
        cube = self.cube_pos(t)
        phi = 1 - np.tanh(6 * np.linalg.norm(self.tcp() - cube))
        phi += 0.3 * np.cos(4 * (self.cube_yaw(t) - self.ctrl.yaw_actual()))
        if self.held:
            lift = np.clip((cube[2] - C.CUBE_HALF) / 0.07, 0, 1)
            near = 1 - np.tanh(5 * np.linalg.norm(cube[:2] - self.bin_pos(t)[:2]))
            phi += 1 + lift + 2 * near * (0.3 + 0.7 * lift)
        return float(phi)

    # ---------- observations ----------
    def opening(self):
        return float(1 - np.clip(self.data.qpos[self._finger_q] / 0.8, 0, 1))

    def _obs(self):
        tcp, t = self.tcp(), self.target
        yaw = self.ctrl.yaw_actual()
        dy = 4 * (self.cube_yaw(t) - yaw)
        o = [*(tcp - C.HOME_TCP) * 5, np.sin(yaw), np.cos(yaw), self.opening(), self.ctrl.grip,
             float(self.held), *(self.cube_pos(t) - tcp) * 5, np.sin(dy), np.cos(dy),
             self.cube_pos(t)[2] * 10, *(self.bin_pos(t) - tcp) * 5, self.steps / C.MAX_STEPS]
        for i in (1, 2):
            if i < len(self.active):
                o += [1.0, *(self.cube_pos(self.active[i]) - tcp) * 5]
            else:
                o += [0.0] * 4
        return np.clip(np.nan_to_num(np.array(o, np.float32)), -10, 10)

    def _info(self):
        return dict(success=self.success, color_error=self.color_error, held=self.held,
                    target=self.target, is_success=self.success)

    def proprio(self):
        """The arm's own readings: 6 joint angles and gripper opening. Available on a real robot."""
        return np.array([*self.data.qpos[self.ctrl.qadr], self.opening()], np.float32)

    def render(self, camera="demo", size=C.IMAGE_SIZE):
        if self._renderer is None or self._renderer.height != size:
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, size, size)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def images(self):
        return {c: self.render(c).copy() for c in ("wrist", "overhead")}

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
