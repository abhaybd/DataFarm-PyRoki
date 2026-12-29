"""DROID RGB observations and control for the independent retention experiment."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from _franka_rollout import DT
from franka_fast.study import HZ
from PIL import Image
from scipy.spatial.transform import Rotation

RESET = np.pi * np.array([0, -0.2, 0, -0.8, 0, 0.6, 0])
WIDTH, HEIGHT = 320, 180
CHUNK = 8


@dataclass(frozen=True)
class Lens:
    # Rectified left RGB pinhole at 320 x 180. OpenCV camera to parent frame.
    k: tuple[float, float, float, float]
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]

    def pose(self, parent, orientation):
        return parent + orientation @ self.xyz, orientation @ Rotation.from_euler(
            "xyz", self.rpy
        ).as_matrix()

    def render(self, renderer, parent, orientation):
        xyz, rotation = self.pose(parent, orientation)
        fx, fy, cx, cy = self.k
        # MuJoCo derives the frustum width from the viewport aspect ratio.
        if fx != fy or (renderer.width, renderer.height) != (WIDTH, HEIGHT):
            raise ValueError("Expected square pixels and a 320 x 180 viewport")
        for eye in renderer.scene.camera:
            eye.pos[:] = xyz
            eye.forward[:] = rotation[:, 2]
            eye.up[:] = -rotation[:, 1]
            scale = eye.frustum_near / fy
            eye.frustum_top = cy * scale
            eye.frustum_bottom = (cy - HEIGHT) * scale
            eye.frustum_center = (WIDTH / 2 - cx) * scale
        return renderer.render()


@dataclass(frozen=True)
class Rig:
    episode: str
    zed2: Lens
    mini: Lens

    def views(self, renderer, data):
        renderer.update_scene(data)
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        exterior = self.zed2.render(renderer, np.zeros(3), np.eye(3))
        flange = data.site("attachment_site")
        wrist = self.mini.render(renderer, flange.xpos, flange.xmat.reshape(3, 3))
        return exterior, wrist


# One measured ZED 2 / ZED Mini pair per side, selected before running policies.
# See docs/franka_retention.md for the serial numbers, sources and frames.
RIGS = {
    "right": Rig(
        "IPRL+2fe9715d+2023-08-22-23h-00m-37s",
        Lens(
            (130.986740, 130.986740, 161.329102, 91.370033),
            (0.179615, -0.514257, 0.481616),
            (-2.084593, 0.028507, -0.609780),
        ),
        Lens(
            (182.867722, 182.867722, 161.566589, 88.999199),
            (-0.069839, 0.030142, 0.019737),
            (-0.347049, 0.012583, -1.570582),
        ),
    ),
    "left": Rig(
        "AUTOLab+44bb9c36+2023-11-24-18h-26m-04s",
        Lens(
            (131.092484, 131.092484, 159.943939, 92.569405),
            (0.289701, 0.522814, 0.514006),
            (-2.161711, -0.011340, -2.626283),
        ),
        Lens(
            (183.050522, 183.050522, 160.011032, 91.447014),
            (-0.072932, 0.029934, 0.020255),
            (-0.339200, 0.010059, -1.575771),
        ),
    ),
}


def pad(image):
    """OpenPI's resize_with_pad for a rectified 16:9 frame."""
    return np.pad(
        np.asarray(Image.fromarray(image).resize((224, 126), Image.Resampling.BILINEAR)),
        ((49, 49), (0, 0), (0, 0)),
    )


def track(ep, actions, start):
    """DROID joint_velocity is a fraction of 0.2 rad per update, relative to measured q."""
    lo, hi = ep.model.jnt_range[:7].T
    for i, action in enumerate(actions, start):
        target = ep.data.qpos[:7] + 0.2 * np.clip(action[:7], -1, 1)
        ctrl = np.r_[np.clip(target, lo, hi), 255.0 * (action[7] > 0.5)]
        for _ in range(round(i / (HZ * DT)), round((i + 1) / (HZ * DT))):
            ep.step(ctrl)
