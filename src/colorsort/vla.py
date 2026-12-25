"""Runs a fine-tuned SmolVLA. It sees two images, the arm's own readings and a sentence. Nothing else."""
import argparse
import json

import imageio.v2 as iio
import numpy as np
import torch

from . import config as C
from .env import ColorSortEnv
from .evaluate import TEST_SEED, run_episode, summarize, wilson
from .language import instruction
from .view import two_views


def build_batch(env, text):
    def img(x):
        return torch.from_numpy(x).permute(2, 0, 1).float()[None] / 255
    images = env.images()
    return {"observation.images.wrist": img(images["wrist"]),
            "observation.images.overhead": img(images["overhead"]),
            "observation.state": torch.from_numpy(env.proprio())[None],
            "task": [text]}


class VLAPolicy:
    def __init__(self, path, n_action_steps=10, held_out=False, device=None):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.device, cfg.n_action_steps = self.device, n_action_steps
        self.policy = SmolVLAPolicy.from_pretrained(path, config=cfg).to(self.device).float().eval()  # 32-bit: bfloat16 is slow without support
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": self.device}})
        self.held_out, self.episode, self.n_action_steps = held_out, 0, n_action_steps

    def plan(self, env, text):
        """The next 50 moves, from one look at the table."""
        with torch.inference_mode():
            plan = self.post(self.policy.predict_action_chunk(self.pre(build_batch(env, text))))
        return np.clip(plan[0].float().cpu().numpy(), -1, 1)

    def act(self, env, text=None):
        if env.steps == 0:
            self.policy.reset()
            self.text = text or instruction(env.target, self.episode, self.held_out)
            self.episode += 1
            self.queue = []
        if not self.queue:  # look and plan only when the last plan is used up
            self.queue = list(self.plan(env, self.text)[: self.n_action_steps])
        return self.queue.pop(0)


def go_home(env, on_step=None):
    """A fixed move back to the starting pose: straight up, then across. Uses only the arm's own position."""
    for _ in range(40):
        gap = C.HOME_TCP - env.tcp()
        if np.linalg.norm(gap) < 0.01 and abs(env.ctrl.yaw_actual()) < 0.05:
            return
        if gap[2] > 0.03:
            gap[:2] = 0
        if on_step:
            on_step()
        env.step(np.clip([*gap / C.STEP_POS, -env.ctrl.yaw_actual() / C.STEP_YAW, -1], -1, 1))


def sort_table(policy, env, seed, video=None, home=True):
    """Three instructions in a row on one table. Stops at the first cube that goes wrong.
    home: return to the starting pose between cubes, where the VLA's training episodes begin."""
    env.reset(seed=seed, options={"target": C.COLORS[0], "prefilled": []})
    frames, placed, info = [], 0, {}
    for c in C.COLORS:
        if home and placed:
            go_home(env, (lambda: frames.append(two_views(env, "returning to start"))) if video else None)
        env.start_next(c)
        done = False
        while not done:
            if video:
                frames.append(two_views(env, f"full sort, now: {c} cube"))
            *_, term, trunc, info = env.step(policy.act(env))
            done = term or trunc
        if not info["success"]:
            break
        placed += 1
    if video:
        frames += [two_views(env, f"{placed} of 3 cubes sorted")] * 8
        iio.mimsave(video, frames, fps=C.CONTROL_HZ, macro_block_size=8)
    return dict(seed=seed, placed=placed, color_error=bool(info["color_error"]),
                success=placed == 3 and all(env.in_bin(c, c) for c in C.COLORS))


def full_sort(policy, env, seed):
    """True only if every cube ends in its bin."""
    return sort_table(policy, env, seed)["success"]


def summarize_sorts(eps):
    k, n = sum(e["success"] for e in eps), len(eps)
    return dict(successes=k, trials=n, rate=k / max(n, 1), ci95=wilson(k, n),
                cubes_placed=sum(e["placed"] for e in eps), color_errors=sum(e["color_error"] for e in eps),
                failed_seeds=[e["seed"] for e in eps if not e["success"]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", help="fine-tuned model folder")
    p.add_argument("-n", type=int, default=100)
    p.add_argument("--seed0", type=int, default=TEST_SEED, help="first layout")
    p.add_argument("--held-out", action="store_true", help="use wordings never seen in training")
    p.add_argument("--visuals", action="store_true", help="random lighting and shades")
    p.add_argument("--sort", action="store_true", help="sort all three cubes on every table")
    p.add_argument("--no-home", action="store_true", help="with --sort: go straight from one cube to the next")
    p.add_argument("--videos", type=int, default=0)
    p.add_argument("--every", type=int, default=10, help="moves made before looking again")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = C.RUNS / a.out
    out.mkdir(parents=True, exist_ok=True)
    policy = VLAPolicy(a.path, n_action_steps=a.every, held_out=a.held_out)
    env, eps = ColorSortEnv(randomize_visuals=a.visuals), []
    run, summary = (sort_table, summarize_sorts) if a.sort else (run_episode, summarize)
    for i in range(a.n):
        video = str(out / f"seed{a.seed0 + i}.mp4") if i < a.videos else None
        eps.append(run(policy, env, a.seed0 + i, video=video, **(dict(home=not a.no_home) if a.sort else {})))
        res = summary(eps)
        (out / "eval.json").write_text(json.dumps(res, indent=1))
        (out / "episodes.json").write_text(json.dumps(eps, indent=1))
        print(i + 1, eps[-1], f"running rate {res['rate']:.2f}", flush=True)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
