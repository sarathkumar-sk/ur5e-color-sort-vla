"""Runs any policy on fixed layouts and reports success with confidence intervals."""
import argparse
import json

import imageio.v2 as iio
import numpy as np

from . import config as C
from .env import ColorSortEnv
from .view import two_views

VAL_SEED, TEST_SEED = 500_000, 1_000_000  # training seeds stay below these


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(mid - half), float(mid + half))


def run_episode(policy, env, seed, options=None, video=None):
    env.reset(seed=seed, options=options)
    frames, done, grasped = [], False, False
    title = f"task: {env.target} cube"
    while not done:
        if video:
            frames.append(two_views(env, title))
        _, _, term, trunc, info = env.step(policy.act(env))
        done = term or trunc
        grasped |= info["held"]
    if video:
        frames += [two_views(env, title)] * 8
        iio.mimsave(video, frames, fps=C.CONTROL_HZ, macro_block_size=8)
    return dict(seed=seed, target=info["target"], success=bool(info["success"]),
                color_error=bool(info["color_error"]), grasped=bool(grasped), steps=env.steps)


def summarize(eps):
    def rate(rows):
        k, n = sum(e["success"] for e in rows), len(rows)
        return dict(successes=k, trials=n, rate=k / max(n, 1), ci95=wilson(k, n))
    return dict(**rate(eps), color_errors=sum(e["color_error"] for e in eps),
                grasps=sum(e["grasped"] for e in eps),
                median_steps=float(np.median([e["steps"] for e in eps])),
                per_color={c: rate([e for e in eps if e["target"] == c]) for c in C.COLORS},
                failed_seeds=[e["seed"] for e in eps if not e["success"]])


def evaluate(policy, n=200, seed0=TEST_SEED, **env_kwargs):
    env = ColorSortEnv(**env_kwargs)
    eps = [run_episode(policy, env, seed0 + i) for i in range(n)]
    env.close()
    return summarize(eps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("policy", help="'scripted' or a path to a teacher .zip")
    p.add_argument("-n", type=int, default=200)
    p.add_argument("--seed0", type=int, default=TEST_SEED)
    p.add_argument("--cubes", type=int, default=3)
    p.add_argument("--videos", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if a.policy == "scripted":
        from .scripted import ScriptedPolicy
        policy = ScriptedPolicy()
    else:
        from .train_rl import TeacherPolicy
        policy = TeacherPolicy(a.policy)
    res = evaluate(policy, a.n, a.seed0, n_cubes=a.cubes)
    print(json.dumps(res, indent=1))
    out = C.RUNS / (a.out or "eval")
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    env = ColorSortEnv(n_cubes=a.cubes)
    picks = res["failed_seeds"][: a.videos] + [a.seed0 + i for i in range(a.videos)]
    for s in picks if a.videos else []:
        r = run_episode(policy, env, s, video=str(out / f"seed{s}.mp4"))
        print("video", s, "success" if r["success"] else "FAILED")


if __name__ == "__main__":
    main()
