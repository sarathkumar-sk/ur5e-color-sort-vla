import numpy as np

from colorsort import config as C
from colorsort.aim import aim_check, planned_grasp


def test_planned_grasp_stops_when_the_gripper_closes():
    plan = np.array([[1, 0, 0, 0, -1], [0, -1, 0, 0, -1], [1, 1, 0, 0, 1]], float)
    assert np.allclose(planned_grasp(plan, np.zeros(3)), [C.STEP_POS, -C.STEP_POS])


class Perfect:
    """Plans straight to the cube, then closes."""
    def plan(self, env, text):
        color = next(c for c in C.COLORS if c in text)
        d = (env.cube_pos(color) - env.tcp())[:2] / C.STEP_POS / 20
        return np.array([[*d, 0, 0, -1]] * 20 + [[0, 0, 0, 0, 1]])


def test_perfect_aim_scores_zero():
    r = aim_check(Perfect(), 6)
    assert r["median_miss_cm"] < 0.1 and r["within_2cm"] == r["right_colour"] == 6
