"""Opens MuJoCo's own window, plays the newest policy in real time and records every attempt."""
import argparse
import time

import imageio.v2 as iio
import mujoco.viewer

from . import config as C
from .env import ColorSortEnv
from .evaluate import TEST_SEED, VAL_SEED
from .view import two_views


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="teacher")
    p.add_argument("--policy", help="'scripted' or a .zip; default is the newest best.zip of the run")
    p.add_argument("--vla", help="folder of a fine-tuned SmolVLA; plays it instead of the teacher")
    p.add_argument("--every", type=int, default=10, help="with --vla: moves made before looking again")
    p.add_argument("--seed0", type=int, default=None, help="first layout to play")
    p.add_argument("--episodes", type=int, default=0, help="0 = until the window is closed")
    a = p.parse_args()
    out = C.RUNS / ("vla_live" if a.vla else f"{a.run}/viewer")
    seed0 = a.seed0 if a.seed0 is not None else TEST_SEED if a.vla else VAL_SEED + 100
    out.mkdir(parents=True, exist_ok=True)
    env, best = ColorSortEnv(), C.RUNS / a.run / "best.zip"
    env.reset(seed=VAL_SEED)
    policy, loaded, n = None, None, 0

    def load():
        nonlocal policy, loaded
        if a.vla:
            from .vla import VLAPolicy
            policy = policy or VLAPolicy(a.vla, n_action_steps=a.every)
            return
        if a.policy == "scripted":
            from .scripted import ScriptedPolicy
            policy = policy or ScriptedPolicy()
            return
        from .train_rl import TeacherPolicy
        path = a.policy or best
        stamp = None if a.policy else best.stat().st_mtime
        if policy is None or (stamp != loaded and time.time() - stamp > 3):
            policy, loaded = TeacherPolicy(path), stamp
            print(f"loaded {path}, trained for {policy.model.num_timesteps:,} steps", flush=True)

    load()
    with mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = [0.42, 0.03, 0.12], 1.5, 145, -28
        clock = [0.0]

        def sync(i):
            if i % 8 == 0 and v.is_running():
                v.sync()
                time.sleep(max(0.0, clock[0] + (i + 1) * C.TIMESTEP - time.perf_counter()))
        env.on_substep = sync
        while v.is_running() and (a.episodes == 0 or n < a.episodes):
            load()
            with v.lock():
                env.reset(seed=seed0 + n)
            v.sync()
            frames, done, info = [], False, {}
            print(f"attempt {n + 1}: put the {env.target} cube in the {env.target} bin", flush=True)
            while not done and v.is_running():
                frames.append(two_views(env, f"task: {env.target} cube"))
                action = policy.act(env)  # the VLA pauses here to think on a PC without a GPU
                if a.vla and env.steps == 0:
                    print(f'  instruction: "{policy.text}"', flush=True)
                clock[0] = time.perf_counter()
                *_, term, trunc, info = env.step(action)
                done = term or trunc
            if not done:
                break
            result = "success" if info["success"] else "failed"
            steps = getattr(getattr(policy, "model", None), "num_timesteps", 0)
            f = out / f"{'seed' + str(seed0 + n) if a.vla else f'{steps:07d}_attempt{n + 1:03d}'}_{result}.mp4"
            iio.mimsave(f, frames, fps=C.CONTROL_HZ, macro_block_size=8)
            print(f"  {result}, saved {f.name}", flush=True)
            n += 1
            for _ in range(20):  # hold the final pose for a moment
                if v.is_running():
                    v.sync()
                    time.sleep(0.05)
    env.close()


if __name__ == "__main__":
    main()
