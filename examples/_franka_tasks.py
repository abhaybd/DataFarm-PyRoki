"""Small randomized tabletop tasks for the DROID Franka comparison."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco
import numpy as np
from _ocbench import NOMINAL, pose
from _pick_place_scene import robot_scene
from scipy.spatial.transform import Rotation

TASKS = ("block", "bowl", "open_drawer", "close_drawer", "open_microwave", "close_microwave", "mug")
WHITE = "0.83 0.88 0.88 1"
TEAL = "0.12 0.65 0.61 1"
DARK = "0.09 0.16 0.22 1"
WOOD = "0.80 0.49 0.24 1"
GOLD = "1 0.62 0.08 1"
RED = "0.94 0.19 0.19 1"


def vector(a):
    return " ".join(map(str, a))


def geom(parent, pos, size, color, kind="box", **options):
    ET.SubElement(
        parent, "geom", type=kind, pos=vector(pos), size=vector(size), rgba=color, **options
    )


def ring(parent, center, radius, half_height, color, **options):
    """Segmented walls leave an open interior, including for collision detection."""
    for angle in np.linspace(0, 2 * np.pi, 20, endpoint=False):
        offset = np.array([np.cos(angle), np.sin(angle), 0]) * radius
        geom(
            parent,
            center + offset,
            [0.004, radius * 0.16, half_height],
            color,
            euler=vector([0, 0, angle]),
            **options,
        )


@dataclass
class Task:
    name: str
    start: np.ndarray
    goal: np.ndarray
    yaw: float

    @classmethod
    def sample(cls, name, seed):
        rng = np.random.default_rng([TASKS.index(name), seed])

        def point(x, y, z, dx=0.045, dy=0.06):
            return np.array([x + rng.uniform(-dx, dx), y + rng.uniform(-dy, dy), z])

        if "drawer" in name:
            origin = point(0.515, 0, 0.12, 0.025, 0.10)
            return cls(name, origin, origin, 0)
        if "microwave" in name:
            origin = point(0.565, -0.105, 0.145, 0.025, 0.06)
            return cls(name, origin, origin, 0)
        if name == "mug":
            return cls(name, point(0.44, -0.17, 0.042), point(0.49, 0.13, 0.14), 0)
        z = 0.043 if name == "block" else 0.083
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
            offset = Rotation.from_euler("z", q).apply([-0.08, 0.19, 0])
            return pose(self.start + offset, NOMINAL + q)
        return pose(self.start - [q, 0, 0])

    def source(self, data):
        obj = data.body("object")
        yaw = np.arctan2(obj.xmat[3], obj.xmat[0])
        return pose(obj.xpos + [0, 0, 0.012 if self.name == "mug" else 0.003], NOMINAL + yaw)

    @property
    def target(self):
        return pose(self.goal + [0, 0, 0.012 if self.name == "mug" else 0], NOMINAL + self.yaw)

    @property
    def insert(self):
        return self.target.xyz - [0.105, 0, 0] if self.name == "mug" else None

    def model(self, assets):
        scene = robot_scene(assets)
        scene.set("model", self.name)
        world = scene.find("worldbody")
        if self.articulated:
            self.cabinet(world)
        else:
            obj = ET.SubElement(
                world, "body", name="object", pos=vector(self.start), euler=vector([0, 0, self.yaw])
            )
            ET.SubElement(obj, "freejoint")
            if self.name == "mug":
                self.mug(world, obj)
            else:
                block = self.name == "block"
                geom(
                    obj,
                    [0, 0, 0],
                    [0.02, 0.02 if block else 0.029, 0.02],
                    RED,
                    mass="0.04",
                    friction="1.2 0.02 0.002",
                    condim="4",
                )
                xy = self.goal[:2]
                if block:
                    geom(world, [*xy, 0.008], [0.075, 0.008], TEAL, "cylinder")
                else:
                    geom(world, [*xy, 0.005], [0.096, 0.005], TEAL, "cylinder")
                    ring(world, np.r_[xy, 0.03], 0.092, 0.025, TEAL)
        return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))

    def mug(self, world, obj):
        opts = dict(friction="1.2 0.02 0.002", condim="4")
        geom(obj, [0, 0, -0.037], [0.032, 0.003], GOLD, "cylinder", mass="0.018", **opts)
        ring(obj, np.zeros(3), 0.028, 0.037, GOLD, mass="0.002", **opts)
        for z in (-0.031, 0.031):
            geom(obj, [0, 0.056, z], [0.007, 0.027, 0.005], GOLD, mass="0.004")
        geom(obj, [0, 0.082, 0], [0.007, 0.005, 0.031], GOLD, mass="0.004")
        peg = self.goal + [0, 0.055, 0]
        geom(world, peg + [0.103, 0, -0.046], [0.018, 0.018, 0.094], WOOD)
        geom(world, peg + [0.103, 0, -0.131], [0.062, 0.009], WOOD, "cylinder")
        geom(
            world,
            peg + [0.018, 0, 0],
            [0.006, 0.08],
            TEAL,
            "capsule",
            name="peg",
            euler=vector([0, np.pi / 2, 0]),
        )

    def cabinet(self, world):
        obj = ET.SubElement(world, "body", name="object", pos=vector(self.start))
        ET.SubElement(
            obj,
            "joint",
            type="hinge" if self.hinge else "slide",
            name="travel",
            range=vector([0, self.travel]),
            axis="0 0 1" if self.hinge else "-1 0 0",
            damping="0.25" if self.hinge else "5",
            frictionloss="0.025" if self.hinge else "0.4",
        )
        if self.hinge:
            center = self.start + [0.132, 0.115, -0.045]
            for z in (-0.09, 0.09):
                geom(world, center + [0, 0, z], [0.11, 0.115, 0.01], WHITE)
            for y in (-0.105, 0.105):
                geom(world, center + [0, y, 0], [0.11, 0.01, 0.08], WHITE)
            geom(world, center + [0.10, 0, 0], [0.01, 0.10, 0.08], DARK)
            geom(world, center + [0, 0, -0.076], [0.082, 0.004], TEAL, "cylinder")
            geom(obj, [0, 0.115, -0.045], [0.012, 0.115, 0.098], DARK, mass="0.25")
            geom(obj, [-0.013, 0.102, -0.045], [0.002, 0.084, 0.073], "0.21 0.32 0.38 1")
            handle = np.array([-0.08, 0.19, 0])
            geom(obj, handle + [0.034, 0, -0.035], [0.034, 0.01, 0.009], WHITE)
        else:
            center = self.start + [0.195, 0, -0.025]
            for y in (-0.13, 0.13):
                geom(world, center + [0, y, 0], [0.11, 0.009, 0.095], WOOD)
            geom(world, center + [0, 0, 0.088], [0.11, 0.125, 0.009], WOOD)
            geom(world, center + [0, 0, -0.08], [0.11, 0.125, 0.015], WOOD)
            geom(obj, [0.078, 0, -0.02], [0.008, 0.115, 0.06], TEAL, mass="0.15")
            geom(obj, [0.18, 0, -0.075], [0.10, 0.11, 0.005], WHITE, mass="0.1")
            for y in (-0.10, 0.10):
                geom(obj, [0.18, y, -0.025], [0.10, 0.005, 0.05], WHITE, mass="0.05")
            handle = np.zeros(3)
            for y in (-0.045, 0.045):
                geom(obj, [0.04, y, 0], [0.04, 0.007, 0.009], DARK)
        geom(
            obj,
            handle,
            [0.014, 0.035 if self.hinge else 0.052, 0.017],
            GOLD,
            name="handle",
            mass="0.045",
        )

    def outcome(self, model, data):
        if self.articulated:
            value = float(data.joint("travel").qpos[0])
            return abs(value - self.joint(1)) < self.travel * 0.1, {"travel": value}
        obj = data.body("object")
        xy = np.linalg.norm(obj.xpos[:2] - self.goal[:2])
        z = obj.xpos[2]
        details = {"xyz": obj.xpos.tolist()}
        if self.name == "mug":
            peg = model.geom("peg").id
            supported = any(
                peg in c.geom and obj.id in model.geom_bodyid[c.geom] for c in data.contact
            )
            details["supported"] = supported
            # Intersect the finite peg axis with the handle plane in mug coordinates.
            axes = obj.xmat.reshape(3, 3)
            center = (data.geom("peg").xpos - obj.xpos) @ axes
            direction = axes[0]  # world +X in mug coordinates
            threaded = False
            if abs(direction[0]) > 1e-6:
                distance = -center[0] / direction[0]
                _, y, h = center + distance * direction
                threaded = abs(distance) < 0.08 and 0.032 < y < 0.077 and abs(h) < 0.026
            details["threaded"] = bool(threaded)
            return supported and threaded and z > 0.07, details
        if self.name == "block":
            return xy < 0.047 and abs(z - 0.036) < 0.008, details
        return xy < 0.06 and 0.02 < z < 0.05, details
