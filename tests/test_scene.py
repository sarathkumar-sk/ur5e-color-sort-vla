import mujoco
import numpy as np
import pytest

from colorsort import config as C
from colorsort.control import CartesianController
from colorsort.scene import build_model


@pytest.fixture(scope="module")
def model():
    return build_model()


def test_names_exist(model):
    model.site("tcp")
    for c in C.COLORS:
        assert model.joint(f"cube_{c}_joint").type[0] == mujoco.mjtJoint.mjJNT_FREE
        assert model.body(f"bin_{c}").mocapid[0] >= 0
    model.camera("wrist"), model.camera("overhead")
    assert model.nu == 7


def test_scene_is_stable_at_rest(model):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    start = {c: d.body(f"cube_{c}").xpos.copy() for c in C.COLORS}
    for _ in range(500):
        mujoco.mj_step(model, d)
    assert np.isfinite(d.qpos).all()
    for c in C.COLORS:
        assert np.linalg.norm(d.body(f"cube_{c}").xpos - start[c]) < 0.005


def test_cameras_render_and_overhead_sees_every_object(model):
    d = mujoco.MjData(model)
    CartesianController(model, d).reset()
    mujoco.mj_forward(model, d)
    with mujoco.Renderer(model, C.IMAGE_SIZE, C.IMAGE_SIZE) as r:
        for cam in ("wrist", "overhead"):
            r.update_scene(d, camera=cam)
            img = r.render()
            assert img.shape == (256, 256, 3) and img.std() > 3
        r.enable_segmentation_rendering()
        r.update_scene(d, camera="overhead")
        ids = r.render()[..., 0]
    for c in C.COLORS:
        assert (ids == model.geom(f"cube_{c}").id).sum() > 40
        assert sum((ids == model.geom(f"bin_{c}_{j}").id).sum() for j in range(5)) > 100
