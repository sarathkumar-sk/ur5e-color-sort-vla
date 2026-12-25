import mujoco
import numpy as np
import pytest

from colorsort import config as C
from colorsort.control import CartesianController
from colorsort.scene import build_model

MODEL = build_model()


@pytest.fixture
def rig():
    d = mujoco.MjData(MODEL)
    c = CartesianController(MODEL, d)
    c.reset()
    mujoco.mj_forward(MODEL, d)

    def run(action, n):
        for _ in range(n):
            c.apply(np.array(action, float))
            for i in range(C.SUBSTEPS):
                c.interpolate((i + 1) / C.SUBSTEPS)
                mujoco.mj_step(MODEL, d)
        return d.site("tcp").xpos.copy()
    return d, c, run


def test_home_pose(rig):
    d, c, run = rig
    assert np.linalg.norm(run([0, 0, 0, 0, -1], 5) - C.HOME_TCP) < 0.005
    assert d.qpos[c.qadr[2]] > 0  # elbow stays above the table


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("sign", [-1, 1])
def test_moves_in_commanded_direction(rig, axis, sign):
    d, c, run = rig
    a = np.zeros(5)
    a[axis], a[4] = 0.3 * sign, -1
    before = d.site("tcp").xpos.copy()
    delta = run(a, 10) - before
    assert delta[axis] * sign > 0.02
    assert np.abs(np.delete(delta, axis)).max() < 0.01
    assert d.site("tcp").xmat[8] < -np.cos(np.deg2rad(3))


def test_yaw_and_gripper(rig):
    d, c, run = rig
    run([0, 0, 0, 0.5, -1], 5)
    run([0, 0, 0, 0, -1], 3)
    assert c.yaw_actual() == pytest.approx(0.5, abs=0.05)

    def gap():
        return np.linalg.norm(d.geom("g_left_pad1").xpos - d.geom("g_right_pad1").xpos)
    opened = gap()
    run([0, 0, 0, 0, 1], 10)
    assert opened > 0.08 and gap() < 0.02


@pytest.mark.parametrize("corner", [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
def test_limits_hold(rig, corner):
    d, c, run = rig
    d.mocap_pos[:, 2] = -5  # bins out of the way: this tests limits, not collisions
    for x in C.COLORS:
        d.joint(f'cube_{x}_joint').qpos[2] = -5
    p = run([*corner, 1, -1], 100)
    lo, hi = C.WORKSPACE.T
    want = np.where(np.array(corner) > 0, hi, lo)
    assert np.isfinite(d.qpos).all()
    assert np.abs(p - want).max() < 0.01
    assert d.site("tcp").xmat[8] < -np.cos(np.deg2rad(3))
