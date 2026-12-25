from colorsort.env import ColorSortEnv
from colorsort.view import cube_boxes, two_views


def test_boxes_sit_on_cubes_of_that_colour():
    env = ColorSortEnv()
    env.reset(seed=3, options={"prefilled": []})
    img, boxes = env.render("overhead", 480).copy(), cube_boxes(env, "overhead")
    assert set(boxes) == {"red", "green", "blue"}
    for i, c in enumerate(("red", "green", "blue")):
        x0, y0, x1, y1 = boxes[c]
        assert img[(y0 + y1) // 2, (x0 + x1) // 2].argmax() == i
    before = env.images()["wrist"]
    assert two_views(env, "test").shape == (520, 960, 3)
    assert (env.images()["wrist"] == before).all()  # drawing never changes what the VLA sees
