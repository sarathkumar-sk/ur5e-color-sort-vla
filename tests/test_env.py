import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from colorsort import config as C
from colorsort.env import ColorSortEnv

OPEN, CLOSE = np.array([0, 0, 0, 0, -1.0]), np.array([0, 0, 0, 0, 1.0])


@pytest.fixture(scope="module")
def env():
    return ColorSortEnv()


def drop(env, cube, bin_):
    env.place_cube(cube, env.bin_pos(bin_) + [0, 0, 0.03])
    for _ in range(8):
        obs, r, term, trunc, info = env.step(OPEN)
        if term:
            break
    return obs, term, info


def test_gym_api(env):
    check_env(env, skip_render_check=True)


def test_same_seed_same_layout(env):
    a, _ = env.reset(seed=7)
    qa, ba = env.data.qpos.copy(), env.data.mocap_pos.copy()
    env.reset(seed=8)
    b, _ = env.reset(seed=7)
    assert np.array_equal(a, b) and np.array_equal(qa, env.data.qpos)
    assert np.array_equal(ba, env.data.mocap_pos)


def test_layout_gap_and_bin_shuffle(env):
    slots = set()
    for s in range(60):
        env.reset(seed=s, options={"prefilled": []})
        p = [env.cube_pos(c)[:2] for c in C.COLORS]
        assert min(np.linalg.norm(p[i] - p[j]) for i, j in ((0, 1), (0, 2), (1, 2))) >= C.CUBE_MIN_GAP
        slots.add(tuple(env.bin_pos("red")[:2]))
    assert len(slots) == 3


@pytest.mark.parametrize("t", C.COLORS)
def test_success_in_matching_bin(env, t):
    env.reset(seed=1, options={"target": t, "prefilled": []})
    _, term, info = drop(env, t, t)
    assert term and info["success"] and not info["color_error"]


def test_wrong_bin_is_color_error(env):
    env.reset(seed=1, options={"target": "red", "prefilled": []})
    _, term, info = drop(env, "red", "blue")
    assert term and info["color_error"] and not info["success"]


def test_wrong_cube_is_color_error(env):
    env.reset(seed=1, options={"target": "red", "prefilled": []})
    _, term, info = drop(env, "blue", "red")
    assert term and info["color_error"] and not info["success"]


def test_prefilled_cube_triggers_nothing(env):
    env.reset(seed=1, options={"target": "red", "prefilled": ["blue", "green"]})
    for _ in range(10):
        _, _, term, _, info = env.step(OPEN)
        assert not (term or info["success"] or info["color_error"])


def test_closing_on_air_is_not_held(env):
    env.reset(seed=1)
    for _ in range(10):
        *_, info = env.step(CLOSE)
        assert not info["held"] and not info["success"]


def test_dropped_off_table_fails(env):
    env.reset(seed=1, options={"target": "red"})
    env.place_cube("red", [1.2, 0, 0.0])
    for _ in range(10):
        obs, _, term, _, info = env.step(OPEN)
        assert np.isfinite(obs).all()
        if term:
            break
    assert term and not info["success"]


def test_time_limit(env):
    env.reset(seed=1)
    for i in range(C.MAX_STEPS):
        *_, term, trunc, _ = env.step(OPEN)
        assert not term and trunc == (i == C.MAX_STEPS - 1)
