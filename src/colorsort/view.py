"""Video frames for people: the scene beside the RealSense wrist view, with every visible cube labelled.

The boxes come from the simulator's exact pixel map. The VLA never sees them: it gets plain images.
"""
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config as C

BRIGHT = {"red": (255, 90, 90), "green": (90, 235, 110), "blue": (110, 160, 255)}


def cube_boxes(env, camera="wrist", size=480, min_pixels=30):
    """{colour: (left, top, right, bottom)} for each cube the camera can see."""
    env.render(camera, size)  # makes sure the renderer has this size
    r = env._renderer
    r.enable_segmentation_rendering()
    try:
        r.update_scene(env.data, camera=camera)
        seg = r.render()
    finally:
        r.disable_segmentation_rendering()
    boxes = {}
    for c in C.COLORS:
        ys, xs = np.nonzero((seg[..., 0] == env._cube_geom[c]) & (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM))
        if len(xs) >= min_pixels:
            boxes[c] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    return boxes


def two_views(env, title, size=480):
    """Scene on the left, labelled RealSense wrist view on the right."""
    img = Image.new("RGB", (2 * size, size + 40), (20, 20, 20))
    img.paste(Image.fromarray(env.render("demo", size)), (0, 40))
    wrist = Image.fromarray(env.render("wrist", size))
    d, f = ImageDraw.Draw(wrist), ImageFont.load_default(18)
    for c, (x0, y0, x1, y1) in cube_boxes(env, size=size).items():
        target = c == env.target
        d.rectangle([x0 - 3, y0 - 3, x1 + 3, y1 + 3], outline=BRIGHT[c], width=5 if target else 2)
        text = f"{c} (target)" if target else c
        w = d.textlength(text, font=f) + 8
        x, y = min(max(x0 - 3, 0), size - w), y0 - 28 if y0 >= 28 else min(y1 + 5, size - 24)
        d.rectangle([x, y, x + w, y + 23], fill=(0, 0, 0))
        d.text((x + 4, y + 1), text, font=f, fill=BRIGHT[c])
    img.paste(wrist, (size, 40))
    d = ImageDraw.Draw(img)
    d.text((10, 9), title, font=f, fill="white")
    d.text((2 * size - 10, 9), "RealSense wrist camera", font=f, fill="white", anchor="ra")
    return np.asarray(img)
