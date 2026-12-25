"""Every dimension, limit and timing used by the project. Metres, seconds, radians."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MENAGERIE = ROOT / "assets" / "menagerie"
RUNS = ROOT / "runs"

COLORS = ("red", "green", "blue")
RGB = {"red": (0.85, 0.08, 0.08), "green": (0.08, 0.65, 0.15), "blue": (0.08, 0.20, 0.85)}

# Table surface is z = 0; the robot base stands on it at the origin.
CUBE_HALF = 0.02
CUBE_MASS = 0.05
CUBE_AREA = np.array([[0.38, 0.58], [-0.24, 0.06]])  # x range, y range
CUBE_MIN_GAP = 0.10  # centre to centre, so the open fingers fit between cubes

BIN_INNER_HALF = 0.05
BIN_WALL = 0.005
BIN_HEIGHT = 0.04
BIN_SLOTS = np.array([[0.35, 0.28], [0.49, 0.28], [0.63, 0.28]])

# Gripper-centre (tcp) limits. The lowest z keeps the finger tips off the table.
WORKSPACE = np.array([[0.30, 0.70], [-0.30, 0.34], [0.018, 0.35]])
YAW_LIMIT = np.pi / 2
HOME_TCP = np.array([0.48, -0.05, 0.25])

TIMESTEP = 0.002
CONTROL_HZ = 10
SUBSTEPS = int(round(1 / (CONTROL_HZ * TIMESTEP)))
MAX_STEPS = 200
STEP_POS = 0.03  # largest move per action
STEP_YAW = 0.20

IMAGE_SIZE = 256
WRIST_FOVY = 42.0  # D435i colour camera, vertical field of view
