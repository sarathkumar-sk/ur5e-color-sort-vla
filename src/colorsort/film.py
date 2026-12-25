"""Films every training snapshot on the same table layout and keeps a live web page up to date."""
import argparse
import json
import shutil
import time
from pathlib import Path

import imageio.v2 as iio

from . import config as C
from .env import ColorSortEnv
from .evaluate import VAL_SEED
from .view import two_views

FILM_SEED = VAL_SEED + 3  # one fixed validation layout, so clips can be compared


def film(policy, env, path, steps):
    env.reset(seed=FILM_SEED)
    frames, done, grasped, info = [], False, False, None
    while True:
        frames.append(two_views(env, f"{steps:,} training steps   task: {env.target} cube"))
        if done:
            break
        *_, term, trunc, info = env.step(policy.act(env))
        done, grasped = term or trunc, grasped or info["held"]
    tmp = path.with_suffix(".part.mp4")
    iio.mimsave(tmp, frames + frames[-1:] * 10, fps=2 * C.CONTROL_HZ, macro_block_size=8)
    tmp.replace(path)
    result = ("placed correctly" if info["success"] else "colour error" if info["color_error"]
              else "grasped, not placed" if grasped else "no grasp")
    return dict(steps=steps, file=path.name, result=result)


def keep_best(run):
    """Copies best.zip into snapshots each time it improves, for runs that save no snapshots."""
    best, prog = run / "best.zip", run / "progress.json"
    if not (best.exists() and prog.exists()) or time.time() - best.stat().st_mtime < 3:
        return
    rows = json.loads(prog.read_text())
    top = max(rows, key=lambda r: r["success"] - 1e-4 * r["median_steps"])  # same score as training
    dest = run / "snapshots" / f"{top['steps']:07d}.zip"
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True)
        shutil.copy(best, dest)


def write_page_data(run, live, total, finished, clips):
    prog = run / "progress.json"
    try:
        rows = json.loads(prog.read_text()) if prog.exists() else []
        (live / "data.json").write_text(json.dumps(dict(
            total=total, finished=finished, rows=rows, clips=list(clips.values()))))
    except (json.JSONDecodeError, OSError):
        pass  # the trainer was mid-write; the next pass picks it up


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="teacher")
    p.add_argument("--total", type=int, default=400_000)
    a = p.parse_args()
    from .train_rl import TeacherPolicy  # here, not at the top: it loads TensorFlow on Kaggle
    run, live = C.RUNS / a.run, C.RUNS / a.run / "live"
    live.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).with_name("live.html"), live / "index.html")
    env, clips = ColorSortEnv(), {}
    while True:
        finished = (run / "last.zip").exists()  # read first, so the last snapshot is never missed
        try:
            keep_best(run)
        except (json.JSONDecodeError, OSError):
            pass
        for z in sorted((run / "snapshots").glob("*.zip")):
            if z.stem in clips or time.time() - z.stat().st_mtime < 3:
                continue
            clips[z.stem] = film(TeacherPolicy(z), env, live / f"{z.stem}.mp4", int(z.stem))
            print(clips[z.stem], flush=True)
            write_page_data(run, live, a.total, finished, clips)
        write_page_data(run, live, a.total, finished, clips)
        if finished and len(clips) == len(list((run / "snapshots").glob("*.zip"))):
            break
        time.sleep(5)


if __name__ == "__main__":
    main()
