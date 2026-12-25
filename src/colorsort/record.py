"""Records successful teacher episodes as a LeRobot dataset for the VLA."""
import argparse
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # recording never talks to Hugging Face

import numpy as np
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from . import config as C
from .env import ColorSortEnv
from .language import instruction

REPO_ID = "local/ur5e_color_sort"
DEMO_SEED = 600_000
MIN_FRAMES = 4  # shorter demos teach nothing, and LeRobot has no image statistics for one frame
IMG = {"dtype": "video", "shape": (C.IMAGE_SIZE, C.IMAGE_SIZE, 3), "names": ["height", "width", "channels"]}
FEATURES = {
    "observation.images.wrist": IMG,
    "observation.images.overhead": IMG,
    "observation.state": {"dtype": "float32", "shape": (7,), "names": [
        "shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3", "gripper_opening"]},
    "action": {"dtype": "float32", "shape": (5,), "names": ["dx", "dy", "dz", "dyaw", "gripper"]},
}


def open_dataset(root):
    kw = dict(streaming_encoding=True, encoder_queue_maxsize=C.MAX_STEPS + 10, encoder_threads=2,
              rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=20))
    if (root / "meta" / "info.json").exists():
        return LeRobotDataset.resume(REPO_ID, root=root, **kw)
    return LeRobotDataset.create(REPO_ID, fps=C.CONTROL_HZ, features=FEATURES, root=root,
                                 robot_type="ur5e_2f85", metadata_buffer_size=1, **kw)


def go_wrong(policy, env, rng):
    """Takes the arm off target without recording it, so the demo that follows shows a recovery."""
    for _ in range(rng.integers(0, 15)):
        *_, term, trunc, _ = env.step(policy.act(env))
        if term or trunc:
            return False
    drift = np.array([*rng.uniform(-1, 1, 4), rng.choice([-1.0, 1.0])])
    for _ in range(rng.integers(2, 8)):
        *_, term, trunc, _ = env.step(drift)
        if term or trunc:
            return False
    env.start_next(env.target)
    return True


def record(policy, episodes, root, log=print, start=0, recover=False):
    """Resumes from whatever is already saved. Failed attempts are discarded.
    With recover, two of every three demos begin with the arm off target."""
    ds = open_dataset(root)
    env = ColorSortEnv(randomize_visuals=True)
    try:
        while ds.num_episodes < episodes:
            i, attempt = start + ds.num_episodes, 0
            color = C.COLORS[i % 3]
            while True:
                seed = DEMO_SEED + i * 20 + attempt
                env.reset(seed=seed, options={"target": color})
                if recover and i // 3 % 3 and not go_wrong(policy, env, np.random.default_rng(seed)):
                    attempt += 1
                    assert attempt < 20
                    continue
                frames, done = [], False
                while not done:
                    images = env.images()
                    action = policy.act(env)
                    frames.append({
                        "observation.images.wrist": images["wrist"],
                        "observation.images.overhead": images["overhead"],
                        "observation.state": env.proprio(),
                        "action": action.astype("float32"),
                        "task": instruction(color, i // 3),
                    })
                    *_, term, trunc, info = env.step(action)
                    done = term or trunc
                if info["success"] and len(frames) >= MIN_FRAMES:
                    break
                attempt += 1
                assert attempt < 20, "the policy keeps failing; do not record demonstrations with it"
            for f in frames:
                ds.add_frame(f)
            ds.save_episode()
            if ds.num_episodes % 10 == 0:
                log(f"{ds.num_episodes}/{episodes} episodes", flush=True)
    finally:
        ds.finalize()
        env.close()
    return ds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default=str(C.RUNS / "teacher" / "best.zip"))
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--out", default="dataset")
    p.add_argument("--start", type=int, default=0, help="number of the first demo, so parts do not repeat")
    p.add_argument("--recover", action="store_true", help="include demos that start off target")
    a = p.parse_args()
    from .train_rl import TeacherPolicy
    record(TeacherPolicy(a.teacher), a.episodes, C.RUNS / a.out, start=a.start, recover=a.recover)


if __name__ == "__main__":
    main()
