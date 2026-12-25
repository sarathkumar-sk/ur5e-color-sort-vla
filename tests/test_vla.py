import numpy as np

from colorsort import config as C
from colorsort.env import ColorSortEnv
from colorsort.scripted import ScriptedPolicy
from colorsort.vla import build_batch, full_sort, go_home, sort_table, summarize_sorts


def test_vla_sees_only_images_readings_and_text():
    env = ColorSortEnv()
    env.reset(seed=1)
    b = build_batch(env, "put the red cube in the red bin")
    assert set(b) == {"observation.images.wrist", "observation.images.overhead", "observation.state", "task"}
    assert b["observation.images.wrist"].shape == (1, 3, 256, 256)
    assert 0 <= b["observation.images.wrist"].min() and b["observation.images.wrist"].max() <= 1
    # Moving a cube must not change the arm's readings.
    before = env.proprio()
    env.place_cube("red", [0.4, 0, C.CUBE_HALF])
    assert np.array_equal(before, env.proprio())


def test_full_sort_with_scripted_policy():
    env = ColorSortEnv()
    assert all(full_sort(ScriptedPolicy(), env, s) for s in range(3))


class LazyAfterRed(ScriptedPolicy):
    """Sorts the red cube, then stops working."""
    def act(self, env):
        return super().act(env) if env.target == "red" else np.zeros(5)


def test_sort_table_counts_cubes_and_saves_a_video(tmp_path):
    env = ColorSortEnv()
    good = sort_table(ScriptedPolicy(), env, 0, video=str(tmp_path / "a.mp4"))
    assert good == dict(seed=0, placed=3, color_error=False, success=True)
    assert (tmp_path / "a.mp4").stat().st_size > 0
    bad = sort_table(LazyAfterRed(), env, 0)
    assert bad["placed"] == 1 and not bad["success"]
    res = summarize_sorts([good, bad])
    assert (res["successes"], res["trials"], res["cubes_placed"], res["failed_seeds"]) == (1, 2, 4, [0])


def test_go_home_returns_the_arm_and_leaves_the_cubes():
    env = ColorSortEnv()
    policy = ScriptedPolicy()
    env.reset(seed=3, options={"target": "red", "prefilled": []})
    while not env.success:
        env.step(policy.act(env))
    before = {c: env.cube_pos(c) for c in C.COLORS}
    go_home(env)
    assert np.linalg.norm(env.tcp() - C.HOME_TCP) < 0.02 and abs(env.ctrl.yaw_actual()) < 0.1
    assert all(np.linalg.norm(env.cube_pos(c) - before[c]) < 0.002 for c in C.COLORS)
    assert env.opening() > 0.9
