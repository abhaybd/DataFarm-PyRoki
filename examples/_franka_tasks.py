"""Small randomized tabletop tasks for the DROID Franka comparison."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco
import numpy as np
from _franka_assets import objects
from _franka_objects import (
    BRANCH,
    MUG_HEIGHT,
    TREE_OFFSET,
    cabinet,
    microwave,
    tree,
    vector,
    vessel,
)
from _ocbench import NOMINAL, Pose, pose
from _pick_place_scene import robot_scene
from scipy.spatial.transform import Rotation

TASKS = ("block", "bowl", "open_drawer", "close_drawer", "open_microwave", "close_microwave", "mug")


@dataclass
class Task:
    name: str
    start: np.ndarray
    goal: np.ndarray
    yaw: float
    block_half_height: float = 0.02

    @classmethod
    def sample(cls, name, seed):
        rng = np.random.default_rng([TASKS.index(name), seed])

        def point(x, y, z, dx=0.045, dy=0.06):
            return np.array([x + rng.uniform(-dx, dx), y + rng.uniform(-dy, dy), z])

        if "drawer" in name:
            origin = point(0.485, 0.08, 0.1984, 0.035, 0.04)
            return cls(name, origin, origin, 0)
        if "microwave" in name:
            origin = point(0.60, 0.127, 0.096, 0.025, 0.06)
            return cls(name, origin, origin, 0)
        if name == "mug":
            return cls(name, point(0.44, -0.17, 0.047), point(0.49, 0.13, MUG_HEIGHT), 0)
        z = 0.043 if name == "block" else 0.108
        return cls(
            name, point(0.465, -0.175, 0.022), point(0.47, 0.18, z), rng.uniform(-0.25, 0.25)
        )

    @property
    def hinge(self):
        return "microwave" in self.name

    @property
    def articulated(self):
        return self.hinge or "drawer" in self.name

    @property
    def travel(self):
        return 1.0 if self.hinge else 0.14

    def joint(self, fraction):
        return self.travel * (fraction if self.name.startswith("open") else 1 - fraction)

    def handle(self, fraction):
        q = self.joint(fraction)
        if self.hinge:
            turn = Rotation.from_euler("z", -q)
            offset = turn.apply([-0.057, -0.2375, 0.045])
            return Pose(
                self.start + offset,
                turn * Rotation.from_euler("y", -0.32) * pose([0, 0, 0], 0).rotation,
            )
        return Pose(self.start - [0, q + 0.006, 0], Rotation.from_euler("x", -np.pi / 2 - 0.18))

    def source(self, data):
        obj = data.body("object")
        yaw = np.arctan2(obj.xmat[3], obj.xmat[0])
        return pose(obj.xpos + [0, 0, 0.012 if self.name == "mug" else 0.003], NOMINAL + yaw)

    @property
    def target(self):
        return pose(self.goal + [0, 0, 0.012 if self.name == "mug" else 0], NOMINAL + self.yaw)

    @property
    def insert(self):
        return self.target.xyz - [0.085, 0, -0.033] if self.name == "mug" else None

    def scene(self, assets, *, droid_mount=False):
        scene = robot_scene(assets)
        if droid_mount:
            # DROID's 2F-85 adapter rotates the mount 90 degrees about link7.
            # Leave the flange frame unrotated for the hand-eye calibration.
            scene.find(".//body[@name='attachment']").set("quat", "1 0 0 0")
            mount = scene.find(".//body[@name='rq_base_mount']")
            mount.set("quat", "1 0 0 1")
            mount.set("pos", "0 0 0.004")
        scene.set("model", self.name)
        world = scene.find("worldbody")
        if self.name != "block":
            root = objects(assets.parent)
        if self.articulated:
            (microwave if self.hinge else cabinet)(scene, root, self.start)
        else:
            obj = ET.SubElement(
                world, "body", name="object", pos=vector(self.start), euler=vector([0, 0, self.yaw])
            )
            ET.SubElement(obj, "freejoint")
            if self.name == "mug":
                vessel(scene, obj, root, "mug")
                tree(scene, root, self.goal)
            else:
                block = self.name == "block"
                ET.SubElement(
                    obj,
                    "geom",
                    type="box",
                    size=vector([0.02, 0.02 if block else 0.029, self.block_half_height]),
                    rgba="0.94 0.19 0.19 1",
                    mass="0.04",
                    friction="1.2 0.02 0.002",
                    condim="4",
                )
                if block:
                    ET.SubElement(
                        world,
                        "geom",
                        type="cylinder",
                        size="0.075 0.008",
                        pos=vector([*self.goal[:2], 0.008]),
                        rgba="0.12 0.65 0.61 1",
                    )
                else:
                    bowl = ET.SubElement(
                        world, "body", name="bowl", pos=vector([*self.goal[:2], 0.038])
                    )
                    vessel(scene, bowl, root, "bowl")
        return scene

    def model(self, assets, *, droid_mount=False):
        scene = self.scene(assets, droid_mount=droid_mount)
        return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))

    def outcome(self, model, data, *, recent_support=False):
        if self.articulated:
            value = float(data.joint("travel").qpos[0])
            return abs(value - self.joint(1)) < self.travel * 0.1, {"travel": value}
        obj = data.body("object")
        xy = np.linalg.norm(obj.xpos[:2] - self.goal[:2])
        z = obj.xpos[2]
        details = {"xyz": obj.xpos.tolist()}
        if self.name == "mug":
            peg = model.geom("peg").id
            supported = recent_support or any(
                peg in c.geom and obj.id in model.geom_bodyid[c.geom] for c in data.contact
            )
            details["supported"] = supported
            # Intersect the finite peg axis with the handle plane in mug coordinates.
            axes = obj.xmat.reshape(3, 3)
            a, b = (self.goal + TREE_OFFSET + BRANCH - obj.xpos) @ axes
            direction = b - a
            threaded = False
            if abs(direction[0]) > 1e-6:
                u = (0.003 - a[0]) / direction[0]
                _, y, h = a + u * direction
                threaded = 0 < u < 1 and 0.034 < y < 0.068 and -0.027 < h < 0.032
            details["threaded"] = bool(threaded)
            return supported and threaded and z > 0.07, details
        if self.name == "block":
            return xy < 0.047 and abs(z - 0.036) < 0.008, details
        inside = any(
            set(model.geom_bodyid[c.geom]) == {obj.id, model.body("bowl").id} for c in data.contact
        )
        return inside and xy < 0.055 and 0.02 < z < 0.055 + self.block_half_height, details
