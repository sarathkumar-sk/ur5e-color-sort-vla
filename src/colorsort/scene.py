"""Builds the robot cell: UR5e + Robotiq 2F-85 + RealSense D435i, table, cubes and bins."""
import mujoco
import numpy as np

from . import config as C

GEOM = mujoco.mjtGeom

def _load(folder, xml):
    return mujoco.MjSpec.from_file(str(C.MENAGERIE / folder / xml))


def _look_at(pos, target, up=(0, 0, 1)):
    """Quaternion for a MuJoCo camera (looks along its -z axis)."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, np.cross(x, f), -f]).ravel())
    return q


def build_spec():
    s = mujoco.MjSpec()
    s.modelname = "color_sort"
    s.option.timestep = C.TIMESTEP
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10
    s.visual.global_.offwidth = 1280
    s.visual.global_.offheight = 960
    s.visual.headlight.ambient = [0.35] * 3
    s.visual.headlight.diffuse = [0.35] * 3
    s.visual.headlight.specular = [0.0] * 3
    w = s.worldbody
    w.add_light(name="key", pos=[0.9, -0.6, 1.6], dir=[-0.35, 0.4, -1],
                diffuse=[0.55] * 3, specular=[0.1] * 3)
    w.add_geom(name="table", type=GEOM.mjGEOM_BOX, size=[0.55, 0.6, 0.02],
               pos=[0.35, 0, -0.02], rgba=[0.72, 0.70, 0.66, 1])
    w.add_geom(name="floor", type=GEOM.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, -0.75],
               rgba=[0.35, 0.37, 0.40, 1])

    arm = _load("universal_robots_ur5e", "ur5e.xml")
    for k in list(arm.keys):
        arm.delete(k)
    # The robot faces +x, towards the cubes.
    s.attach(arm, prefix="ur_", frame=w.add_frame(quat=[1, 0, 0, 0]))

    grip = _load("robotiq_2f85", "2f85.xml")
    # Only fingers need to collide; the housing never reaches anything inside the workspace.
    for g in grip.geoms:
        if g.type == GEOM.mjGEOM_MESH and "follower" not in g.meshname:
            g.contype = g.conaffinity = 0
    s.attach(grip, prefix="g_", site=s.site("ur_attachment_site"))
    s.body("g_base").add_site(name="tcp", pos=[0, 0, 0.145], group=5)

    cam = _load("realsense_d435i", "d435i.xml")
    for g in cam.geoms:
        g.contype = g.conaffinity = 0
    mount = s.body("g_base_mount")
    # Beside the gripper, clear of the fingers (which open along x), tilted towards the tcp.
    tilt = np.deg2rad(14)
    f = mount.add_frame(pos=[0, -0.075, 0.035], quat=[np.cos(-tilt / 2), np.sin(-tilt / 2), 0, 0])
    s.attach(cam, prefix="rs_", frame=f)
    tcp = np.array([0, 0, 0.145])
    cam_pos = np.array([0, -0.075, 0.050])
    mount.add_camera(name="wrist", pos=cam_pos, fovy=C.WRIST_FOVY,
                     quat=_look_at(cam_pos, tcp + [0, 0, 0.06], up=(0, 1, 0)))

    # The real UR controller cancels gravity, so the simulated arm does too.
    for b in s.bodies:
        if b.name != "world":
            b.gravcomp = 1.0

    eye, at = [1.00, 0.05, 0.72], [0.50, 0.05, 0.0]
    w.add_camera(name="overhead", pos=eye, fovy=48, quat=_look_at(eye, at))
    eye, at = [1.35, -0.85, 0.75], [0.35, 0.05, 0.15]
    w.add_camera(name="demo", pos=eye, fovy=45, quat=_look_at(eye, at))

    for i, c in enumerate(C.COLORS):
        rgba = [*C.RGB[c], 1]
        b = w.add_body(name=f"cube_{c}", pos=[0.45, -0.18 + 0.11 * i, C.CUBE_HALF])
        b.add_freejoint(name=f"cube_{c}_joint")
        b.add_geom(name=f"cube_{c}", type=GEOM.mjGEOM_BOX, size=[C.CUBE_HALF] * 3, mass=C.CUBE_MASS,
                   rgba=rgba, friction=[1.0, 0.01, 0.0001], condim=4)
        bin_ = w.add_body(name=f"bin_{c}", mocap=True, pos=[*C.BIN_SLOTS[i], 0])
        t, r, h = C.BIN_WALL / 2, C.BIN_INNER_HALF, C.BIN_HEIGHT / 2
        parts = [([r, r, 0.002], [0, 0, 0.002])]
        parts += [([t, r + 2 * t, h], [sx * (r + t), 0, h]) for sx in (-1, 1)]
        parts += [([r, t, h], [0, sy * (r + t), h]) for sy in (-1, 1)]
        for j, (size, pos) in enumerate(parts):
            bin_.add_geom(name=f"bin_{c}_{j}", type=GEOM.mjGEOM_BOX, size=size, pos=pos, rgba=rgba)
    return s


def build_model():
    return build_spec().compile()
