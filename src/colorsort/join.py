"""Joins separately recorded demo folders into one dataset: python -m colorsort.join OUT PART PART ..."""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from . import config as C
from .record import REPO_ID


def join(out, parts):
    ds = [LeRobotDataset(REPO_ID, root=p) for p in parts]
    merged = merge_datasets(ds, REPO_ID, output_dir=out, concatenate_videos=False)  # stitching videos can fail
    assert merged.num_episodes == sum(d.num_episodes for d in ds)
    assert merged.num_frames == sum(d.num_frames for d in ds)
    return merged


if __name__ == "__main__":
    m = join(C.RUNS / sys.argv[1], [C.RUNS / p for p in sys.argv[2:]])
    print("joined", m.num_episodes, "episodes,", m.num_frames, "frames")
