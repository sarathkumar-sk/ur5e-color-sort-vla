import torch

from colorsort.join import join
from colorsort.record import record
from colorsort.scripted import ScriptedPolicy


def test_joined_parts_keep_pictures_with_their_moves(tmp_path):
    a = record(ScriptedPolicy(), 2, tmp_path / "a")
    record(ScriptedPolicy(), 2, tmp_path / "b", start=3, recover=True)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    parts = [LeRobotDataset(a.repo_id, root=tmp_path / k) for k in "ab"]
    m = join(tmp_path / "m", [tmp_path / "a", tmp_path / "b"])
    n = len(parts[0])
    for i, src in ((0, parts[0][0]), (n - 1, parts[0][n - 1]), (n, parts[1][0]), (n + 5, parts[1][5])):
        x = m[i]
        assert x["task"] == src["task"] and torch.equal(x["action"], src["action"])
        for k in ("observation.images.wrist", "observation.images.overhead"):
            assert (x[k] - src[k]).abs().mean() < 0.01
