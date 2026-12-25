"""Trains the RL teacher: SAC where half of every batch comes from scripted example runs."""
import argparse
import json
import time

import numpy as np
import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
from stable_baselines3.sac.policies import SACPolicy

from . import config as C
from .env import ColorSortEnv
from .evaluate import VAL_SEED, evaluate
from .scripted import ScriptedPolicy


class MixedReplayBuffer(ReplayBuffer):
    """sample(n) returns n // 2 scripted transitions and the rest from the agent's own experience."""
    demos = None

    def sample(self, batch_size, env=None):
        if self.demos is None:
            return super().sample(batch_size, env)
        half = batch_size // 2
        a = self.demos.sample(half, env)
        b = super().sample(batch_size - half, env)
        return ReplayBufferSamples(*(th.cat(x) if x[0] is not None else None for x in zip(a, b)))


class LayerNormSACPolicy(SACPolicy):
    """LayerNorm in the critics keeps value estimates sane when learning from mixed data."""

    def make_critic(self, features_extractor=None):
        critic = super().make_critic(features_extractor)
        for i, q in enumerate(critic.q_networks):
            layers = []
            for layer in q:
                layers.append(layer)
                if isinstance(layer, th.nn.Linear) and layer.out_features != 1:
                    layers.append(th.nn.LayerNorm(layer.out_features))
            critic.q_networks[i] = th.nn.Sequential(*layers)
            critic.add_module(f"qf{i}", critic.q_networks[i])
        return critic.to(self.device)


def collect_demos(episodes, seed=0, noise=0.3):
    env = ColorSortEnv()
    buf = ReplayBuffer(episodes * 80, env.observation_space, env.action_space, device="cpu")
    policy, n = ScriptedPolicy(noise=noise, seed=seed), 0
    for ep in range(episodes):
        env.n_cubes = 1 if ep % 3 == 0 else 3
        obs, _ = env.reset(seed=400_000 + seed * 1000 + ep)
        rows, done = [], False
        while not done:
            a = policy.act(env)
            nxt, r, term, trunc, info = env.step(a)
            rows.append((obs, nxt, a, r, term))
            obs, done = nxt, term or trunc
        if info["success"] and n + len(rows) < buf.buffer_size:
            n += len(rows)
            for o, o2, a, r, t in rows:
                buf.add(o[None], o2[None], a[None], np.array([r]), np.array([t]), [{}])
    env.close()
    return buf


class TeacherPolicy:
    def __init__(self, path):
        self.model = SAC.load(path, device="cpu", custom_objects={"replay_buffer_class": ReplayBuffer})

    def act(self, env):
        return self.model.predict(env._obs(), deterministic=True)[0]


class _Model:
    def __init__(self, model):
        self.model = model

    act = TeacherPolicy.act


class Progress(BaseCallback):
    """Validates regularly, widens the task from one cube to three, keeps the best model."""

    def __init__(self, out, every, episodes, curriculum):
        super().__init__()
        self.out, self.every, self.episodes = out, every, episodes
        self.stage_until = curriculum
        self.best, self.next_eval, self.log_rows = -1.0, every, []

    def _on_training_start(self):
        self.t0 = time.time()
        self.widened = self.stage_until <= 0
        self.training_env.set_attr("n_cubes", 3 if self.widened else 1)
        (self.out / "snapshots").mkdir(exist_ok=True)
        self.model.save(self.out / "snapshots" / "0000000.zip")

    def _on_step(self):
        t = self.num_timesteps
        if not self.widened and t >= self.stage_until:
            self.widened = True
            self.training_env.set_attr("n_cubes", 3)
            print(f"[{t}] now training with three cubes", flush=True)
        if t >= self.next_eval:
            self.next_eval += self.every
            self.model.save(self.out / "snapshots" / f"{t:07d}.zip")
            r = evaluate(_Model(self.model), self.episodes, VAL_SEED)
            row = dict(steps=t, minutes=round((time.time() - self.t0) / 60, 1), success=r["rate"],
                       trials=r["trials"], grasped=r["grasps"] / r["trials"], color_errors=r["color_errors"], median_steps=r["median_steps"])
            self.log_rows.append(row)
            print(json.dumps(row), flush=True)
            (self.out / "progress.json").write_text(json.dumps(self.log_rows, indent=1))
            score = r["rate"] - 1e-4 * r["median_steps"]
            if score > self.best:
                self.best = score
                self.model.save(self.out / "best.zip")
        return True


def make_model(venv, demos, seed=0, **kw):
    cfg = dict(learning_rate=3e-4, batch_size=256, gamma=0.97, tau=0.005, buffer_size=400_000,
               learning_starts=2000, train_freq=1, gradient_steps=2, ent_coef="auto_0.05",
               policy_kwargs=dict(net_arch=[256, 256]))
    cfg.update(kw)
    model = SAC(LayerNormSACPolicy, venv, replay_buffer_class=MixedReplayBuffer, seed=seed,
                device="cpu", **cfg)
    model.replay_buffer.demos = demos
    return model


def train(steps, out, n_envs=4, demo_episodes=200, seed=0, eval_every=25_000, eval_episodes=50,
          curriculum=50_000, **kw):
    out.mkdir(parents=True, exist_ok=True)
    demos = collect_demos(demo_episodes, seed) if demo_episodes else None
    print("scripted transitions:", demos.pos if demos else 0, flush=True)
    venv = VecMonitor((SubprocVecEnv if n_envs > 1 else DummyVecEnv)([ColorSortEnv] * n_envs))
    model = make_model(venv, demos, seed, **kw)
    cb = Progress(out, eval_every, eval_episodes, curriculum)
    t0 = time.time()
    model.learn(steps, callback=cb)
    print(f"{steps / (time.time() - t0):.0f} steps per second overall", flush=True)
    model.save(out / "last.zip")
    venv.close()
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=400_000)
    p.add_argument("--out", default="teacher")
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=25_000)
    a = p.parse_args()
    th.set_num_threads(2)
    train(a.steps, C.RUNS / a.out, n_envs=a.envs, seed=a.seed, eval_every=a.eval_every)


if __name__ == "__main__":
    main()
