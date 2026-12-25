"""Turns a 5-number action into joint targets, keeping the gripper vertical and inside limits."""
import mujoco
import numpy as np

from . import config as C

ARM_JOINTS = ["ur_shoulder_pan_joint", "ur_shoulder_lift_joint", "ur_elbow_joint",
              "ur_wrist_1_joint", "ur_wrist_2_joint", "ur_wrist_3_joint"]
SEED_Q = np.array([2.76, -1.62, 1.83, -1.78, -1.57, -0.39])  # elbow-up starting guess
LAG = 0.2  # damping / stiffness of the UR5e joint servos in the Menagerie model
DOWN = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])  # tcp axes at zero yaw


def _target_rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ DOWN


class CartesianController:
    """apply() sets a new goal; call interpolate(f) for f in (0, 1] while stepping physics."""

    def __init__(self, model, data):
        self.m, self.d = model, data
        self.k = mujoco.MjData(model)  # separate copy, used only for kinematics
        self.site = model.site("tcp").id
        jid = [model.joint(j).id for j in ARM_JOINTS]
        self.qadr, self.dadr = model.jnt_qposadr[jid], model.jnt_dofadr[jid]
        self.act = np.arange(6)
        self.grip_act = 6
        self.home_q = None
        self.grip = 0.0

    def _solve(self, q, pos, yaw, iters=12, tol=1e-5):
        q, rot = q.copy(), _target_rot(yaw)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            self.k.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, self.k)
            mujoco.mj_comPos(self.m, self.k)
            r = self.k.site_xmat[self.site].reshape(3, 3)
            ep = pos - self.k.site_xpos[self.site]
            er = 0.5 * sum(np.cross(r[:, i], rot[:, i]) for i in range(3))
            e = np.concatenate([ep, er])
            if np.abs(e).max() < tol:
                break
            mujoco.mj_jacSite(self.m, self.k, jp, jr, self.site)
            j = np.vstack([jp[:, self.dadr], jr[:, self.dadr]])
            dq = j.T @ np.linalg.solve(j @ j.T + 1e-5 * np.eye(6), e)
            q += np.clip(dq, -0.3, 0.3)
        return q, float(np.abs(e).max())

    def reset(self):
        """Moves the arm instantly to its home pose with the gripper open."""
        self.pos, self.yaw, self.grip = C.HOME_TCP.copy(), 0.0, 0.0
        if self.home_q is None:
            self.home_q, err = self._solve(SEED_Q, self.pos, self.yaw, iters=300)
            assert err < 1e-3, f"home pose unreachable, error {err}"
        self.q = self.q_prev = self.home_q.copy()
        self.d.qpos[self.qadr] = self.q
        self.d.ctrl[self.act] = self.q
        self.d.ctrl[self.grip_act] = 0.0

    def apply(self, action):
        a = np.clip(np.nan_to_num(np.asarray(action, float)), -1, 1)
        self.pos = np.clip(self.pos + a[:3] * C.STEP_POS, C.WORKSPACE[:, 0], C.WORKSPACE[:, 1])
        self.yaw = float(np.clip(self.yaw + a[3] * C.STEP_YAW, -C.YAW_LIMIT, C.YAW_LIMIT))
        self.grip = (a[4] + 1) / 2
        q, err = self._solve(self.q, self.pos, self.yaw)
        self.q_prev = self.q
        if err < 5e-3:  # never follow a solution that did not converge
            self.q = q
        self.d.ctrl[self.grip_act] = 255 * self.grip
        self.interpolate(1.0)

    def interpolate(self, f):
        dq = self.q - self.q_prev
        # The arm's servos trail a moving goal by LAG seconds, so aim that far ahead.
        self.d.ctrl[self.act] = self.q_prev + f * dq + LAG * C.CONTROL_HZ * dq

    def yaw_actual(self):
        r = self.d.site_xmat[self.site].reshape(3, 3)
        return float(np.arctan2(r[1, 0], r[0, 0]))
