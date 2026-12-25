import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer

from colorsort.env import ColorSortEnv
from colorsort.train_rl import MixedReplayBuffer, TeacherPolicy, train


def _fill(buf, reward, n=50):
    o = np.zeros((1, 26), np.float32)
    for _ in range(n):
        buf.add(o, o, np.zeros((1, 5), np.float32), np.array([reward]), np.array([False]), [{}])


def test_batches_are_half_scripted():
    e = ColorSortEnv()
    own = MixedReplayBuffer(100, e.observation_space, e.action_space, device="cpu")
    demos = ReplayBuffer(100, e.observation_space, e.action_space, device="cpu")
    _fill(own, 1.0), _fill(demos, -1.0)
    own.demos = demos
    r = own.sample(64).rewards.numpy().ravel()
    assert (r == -1).sum() == 32 and (r == 1).sum() == 32


def test_short_training_saves_and_reloads(tmp_path):
    model = train(500, tmp_path, n_envs=1, demo_episodes=3, eval_every=10_000, learning_starts=100)
    env = ColorSortEnv()
    obs, _ = env.reset(seed=3)
    want = model.predict(obs, deterministic=True)[0]
    assert np.allclose(TeacherPolicy(tmp_path / "last.zip").act(env), want, atol=1e-6)
    assert "LayerNorm" in str(model.critic) and "LayerNorm" in str(model.critic_target)
    opt = {id(p) for g in model.critic.optimizer.param_groups for p in g["params"]}
    assert all(id(p) in opt for p in model.critic.parameters())
