import json

import numpy as np

from colorsort import config as C
from colorsort.language import HELD_OUT, TRAIN, instruction
from colorsort.record import FEATURES, REPO_ID, record
from colorsort.scripted import ScriptedPolicy

BOOKKEEPING = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def test_wordings():
    assert len(TRAIN) == 8 and len(HELD_OUT) == 4 and not set(TRAIN) & set(HELD_OUT)
    for c in C.COLORS:
        for held in (False, True):
            assert all(c in instruction(c, i, held) for i in range(8))


def test_record_resume_and_no_leak(tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = tmp_path / "ds"
    record(ScriptedPolicy(), 2, root)
    record(ScriptedPolicy(), 4, root)
    info = json.loads((root / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 4 and info["fps"] == 10
    # Leak check: only camera images, arm readings and actions may be stored.
    assert set(info["features"]) - BOOKKEEPING == set(FEATURES)
    ds = LeRobotDataset(REPO_ID, root=root)
    x = ds[0]
    assert x["observation.images.wrist"].shape == (3, 256, 256)
    assert x["observation.state"].shape == (7,) and x["action"].shape == (5,)
    assert "red" in x["task"]
    assert np.isfinite(x["action"].numpy()).all()


def test_too_short_demo_is_retried(tmp_path, monkeypatch):
    import colorsort.record as R
    calls = []

    def almost_done(policy, env, rng):
        calls.append(1)
        if len(calls) == 1:  # the cube is already in its bin, so this demo would last one frame
            env.place_cube(env.target, [*env.bin_pos(env.target)[:2], 0.004 + C.CUBE_HALF], 0.0)
        env.start_next(env.target)
        return True

    monkeypatch.setattr(R, "go_wrong", almost_done)
    ds = R.record(ScriptedPolicy(), 1, tmp_path / "ds", start=3, recover=True)
    assert len(calls) == 2 and ds.num_episodes == 1 and ds.num_frames >= R.MIN_FRAMES
