"""Instruction wordings. HELD_OUT wordings are never used in training, only in testing."""
TRAIN = (
    "put the {c} cube in the {c} bin",
    "pick up the {c} cube and place it in the {c} bin",
    "move the {c} cube to the {c} bin",
    "place the {c} cube into the {c} bin",
    "grab the {c} cube and drop it in the {c} bin",
    "take the {c} cube and put it in the matching bin",
    "sort the {c} cube into its bin",
    "the {c} cube goes in the {c} bin",
)
HELD_OUT = (
    "please drop the {c} block in the bin of the same color",
    "could you put away the {c} cube",
    "find the {c} cube and set it inside the {c} container",
    "{c} cube, {c} bin",
)


def instruction(color, index, held_out=False):
    options = HELD_OUT if held_out else TRAIN
    return options[index % len(options)].format(c=color)
