"""Records a VLA training: compact snapshots, a loss chart, and one video of the arm improving."""
import argparse
import json
import re
import shutil
from pathlib import Path

import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config as C


def save_small(src, dest):
    """Copies a model folder with 16-bit weights: half the size, loads the same way."""
    import torch
    from safetensors.torch import load_file, save_file
    src, dest = Path(src), Path(dest)
    part = dest.with_name(dest.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    shutil.copytree(src, part, ignore=shutil.ignore_patterns("model.safetensors"))
    w = {k: v.half() if v.dtype == torch.float32 else v for k, v in load_file(src / "model.safetensors").items()}
    save_file(w, part / "model.safetensors", metadata={"format": "pt"})
    part.rename(dest)


def read_log(text, offset=0, every=100):
    """(step, loss) pairs from LeRobot's training output. It rounds steps to 1K, 2K, so lines are counted."""
    losses = re.findall(r"\bstep:\S+ .*?\bloss:([\d.]+|nan)", text)
    return [(offset + every * (i + 1), float(v)) for i, v in enumerate(losses)]


def loss_chart(rows, path):
    """A plain line chart: loss against training step."""
    W, H, L, B, T = 960, 480, 80, 60, 50
    img = Image.new("RGB", (W, H), "white")
    d, f = ImageDraw.Draw(img), ImageFont.load_default(16)
    d.text((L, 14), "Training loss (lower is better)", font=ImageFont.load_default(20), fill="#222")
    xs, ys = np.array([r[0] for r in rows], float), np.array([r[1] for r in rows])
    top, right = float(np.nanmax(ys)) * 1.05, float(xs.max())
    X = lambda x: L + (W - L - 30) * x / right
    Y = lambda y: H - B - (H - B - T) * y / top
    for i in range(5):
        y, x = top * i / 4, right * i / 4
        d.line([(L, Y(y)), (W - 30, Y(y))], fill="#e4e4e4")
        d.text((L - 10, Y(y)), f"{y:.2f}", font=f, fill="#555", anchor="rm")
        d.text((X(x), H - B + 10), f"{x:,.0f}", font=f, fill="#555", anchor="mt")
    d.text(((W + L) / 2, H - 22), "training steps", font=f, fill="#555", anchor="mm")
    d.line([(X(x), Y(y)) for x, y in zip(xs, ys) if np.isfinite(y)], fill="#2a78d6", width=2)
    img.save(path)


def join_clips(clips, path, fps=2 * C.CONTROL_HZ):
    """One video, clips in order."""
    with iio.get_writer(path, fps=fps, macro_block_size=8) as w:
        for c in clips:
            for frame in iio.get_reader(c):
                w.append_data(frame)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", help="STEPS=FOLDER, oldest first")
    p.add_argument("--log", action="append", default=[], help="OFFSET=FILE")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from .aim import aim_check
    from .env import ColorSortEnv
    from .film import film
    from .vla import VLAPolicy
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in a.log:
        offset, name = spec.split("=", 1)
        rows += read_log(Path(name).read_text(errors="ignore"), int(offset))
    if rows:
        loss_chart(rows, out / "loss.png")
    clips, results, env = [], [], ColorSortEnv()
    for spec in a.models:
        steps, folder = spec.split("=", 1)
        policy = VLAPolicy(folder)
        clip = out / f"after_{int(steps):06d}.mp4"
        results.append({**film(policy, env, clip, int(steps)), "aim": aim_check(policy)})
        clips.append(clip)
        print("PROGRESS", results[-1], flush=True)
        (out / "progress.json").write_text(json.dumps(dict(loss=rows, snapshots=results), indent=1))
        del policy
    env.close()
    join_clips(clips, out / "training_progress.mp4")
    print("saved", out / "training_progress.mp4")


if __name__ == "__main__":
    main()
