import imageio.v2 as iio
import numpy as np
import torch
from safetensors.torch import load_file, save_file

from colorsort.progress import join_clips, loss_chart, read_log, save_small

LOG = ("INFO x ot_train.py:887 step:100 smpl:2K ep:7 epch:0.02 loss:1.847 grdn:12.1 lr:9.0e-05 losses_after_forward:1.5\r"
       "INFO x ot_train.py:887 step:1K smpl:16K ep:70 epch:0.2 loss:0.150 grdn:1.1 lr:9.0e-05\n")


def test_log_and_chart(tmp_path):
    assert read_log(LOG.replace("\r", "\n"), 3000) == [(3100, 1.847), (3200, 0.15)]
    loss_chart(read_log(LOG.replace("\r", "\n")), tmp_path / "l.png")
    assert (tmp_path / "l.png").stat().st_size > 1000


def test_small_copy_keeps_values(tmp_path):
    src = tmp_path / "m"
    src.mkdir()
    save_file({"a": torch.linspace(-1, 1, 50)}, src / "model.safetensors")
    (src / "config.json").write_text("{}")
    save_small(src, tmp_path / "s")
    w = load_file(tmp_path / "s/model.safetensors")["a"]
    assert w.dtype == torch.float16 and (w.float() - torch.linspace(-1, 1, 50)).abs().max() < 1e-3
    assert (tmp_path / "s/config.json").exists() and not (tmp_path / "s.part").exists()


def test_join_clips(tmp_path):
    for n in "ab":
        iio.mimsave(tmp_path / f"{n}.mp4", [np.full((64, 64, 3), 90, np.uint8)] * 10, fps=20, macro_block_size=8)
    join_clips([tmp_path / "a.mp4", tmp_path / "b.mp4"], tmp_path / "j.mp4")
    assert len(iio.mimread(tmp_path / "j.mp4")) == 20
