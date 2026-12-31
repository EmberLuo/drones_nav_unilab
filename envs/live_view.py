"""Display the first evaluation environment without stepping a second simulation."""

import time

import mujoco as mj
import mujoco.viewer
import numpy as np

from .scenario.terrain import BALL, BOX, cone_mesh


def _values(array):
    return " ".join(map(str, array.flatten()))


def _terrain_xml(geometry):
    assets, geoms = [], []
    for i, (k, c, s) in enumerate(zip(*geometry)):
        if k == BOX:
            shape = f'type="box" size="{_values(s / 2)}" rgba=".42 .65 .8 1"'
        elif k == BALL:
            shape = f'type="sphere" size="{s[0] / 2}" rgba=".95 .62 .18 1"'
        else:
            mesh = cone_mesh(s)
            assets.append(
                f'<mesh name="cone{i}" vertex="{_values(mesh.vertices)}" face="{_values(mesh.faces)}"/>'
            )
            shape = f'type="mesh" mesh="cone{i}" rgba=".75 .42 .85 1"'
        geoms.append(f'<geom {shape} pos="{_values(c)}" contype="0" conaffinity="0"/>')
    return "".join(assets), "".join(geoms)


class LiveView:
    def __init__(self, env):
        assets, geoms = _terrain_xml(env.terrain.geometry)
        self.model = mj.MjModel.from_xml_string(f"""<mujoco>
        <statistic extent="8"/><visual><map znear="0.003"/></visual>
        <asset><texture name="grid" type="2d" builtin="checker" rgb1=".14 .19 .24" rgb2=".21 .27 .33" width="128" height="128"/>
        <material name="floor" texture="grid" texrepeat="26 26"/>
{assets}</asset><worldbody>
        <geom type="plane" size="26 26 .1" material="floor"/>{geoms}
        <body><freejoint/><geom type="box" size=".085 .08 .03" rgba="1 .3 .03 1"/>
        {"".join(f'<geom type="cylinder" pos="{x} {y} .04" size=".067 .009" rgba="{color}"/>' for x, color in [(0.08, "1 .85 .1 1"), (-0.08, ".05 .9 1 1")] for y in [-0.08, 0.08])}
        </body></worldbody></mujoco>""")
        self.data = mj.MjData(self.model)
        self.window = mj.viewer.launch_passive(
            self.model, self.data, show_left_ui=False, show_right_ui=False
        )
        self.window.cam.azimuth = 18
        self.window.cam.elevation = -24
        self.window.cam.distance = 3.6

    def reset(self, env):
        scene = self.window.user_scn
        with self.window.lock():
            scene.ngeom = 0
            mj.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mj.mjtGeom.mjGEOM_SPHERE,
                np.full(3, 0.5),
                env.commands[0].cpu().numpy().astype(float),
                np.eye(3).flatten(),
                np.array([0.1, 1, 0.4, 0.65], np.float32),
            )
            scene.ngeom += 1
        self.display(env)
        print("MuJoCo viewer active", flush=True)

    def display(self, env):
        with self.window.lock():
            self.data.qpos[:3] = env.base_pos[0].cpu().numpy()
            self.data.qpos[3:] = env.base_quat[0].cpu().numpy()
            mj.mj_forward(self.model, self.data)
            self.window.cam.lookat[:] = self.data.qpos[:3] + [0.65, 0, 0]
        self.window.sync()
        time.sleep(env.policy_dt)
