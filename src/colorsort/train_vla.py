"""lerobot-train for GPUs without bfloat16, such as Colab's free T4.

SmolVLA loads partly in bfloat16, which a T4 only emulates and which fp16 training rejects.
This keeps the weights in 32-bit, so --accelerator.mixed_precision=fp16 works. Same options.
"""
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts.lerobot_train import main

_init = SmolVLAPolicy.__init__


def _init_32bit(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    self.float()


SmolVLAPolicy.__init__ = _init_32bit

if __name__ == "__main__":
    main()
