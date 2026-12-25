"""Quick check of a VLA: from the first look at a new table, how far from the cube would it close?

Adds up the planned moves until the gripper closes. The teacher scores about 1 cm on this measure.
"""
import argparse

import numpy as np
import torch

from . import config as C
from .env import ColorSortEnv
from .evaluate import VAL_SEED
from .language import instruction


def planned_grasp(plan, tcp):
    """Where on the table (x, y) the gripper closes if the plan is followed."""
    plan = np.clip(plan, -1, 1)
    closing = np.flatnonzero(plan[:, 4] > 0)
    k = int(closing[0]) if len(closing) else len(plan)
    return tcp[:2] + plan[:k, :2].sum(0) * C.STEP_POS


def aim_check(policy, n=30, seed0=VAL_SEED + 20_000):
    env, miss, right = ColorSortEnv(randomize_visuals=True), [], 0
    torch.manual_seed(0)
    for i in range(n):
        color = C.COLORS[i % 3]
        env.reset(seed=seed0 + i, options={"target": color, "prefilled": []})
        spot = planned_grasp(policy.plan(env, instruction(color, i)), env.tcp())
        d = {c: float(np.linalg.norm(spot - env.cube_pos(c)[:2])) for c in C.COLORS}
        miss.append(d[color] * 100)
        right += min(d, key=d.get) == color
    env.close()
    return dict(n=n, median_miss_cm=round(float(np.median(miss)), 1),
                within_2cm=int(sum(m < 2 for m in miss)), right_colour=right)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("-n", type=int, default=30)
    a = p.parse_args()
    from .vla import VLAPolicy
    print("AIM", aim_check(VLAPolicy(a.path), a.n), flush=True)


if __name__ == "__main__":
    main()
