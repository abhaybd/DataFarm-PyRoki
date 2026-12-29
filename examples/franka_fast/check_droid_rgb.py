"""Verify both native-resolution renderers against DROID calibration files and OpenPI."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from droid_filament import Filament
from droid_sim import RIGS, Lens, Rig, pad
from openpi_client.image_tools import resize_with_pad

SERIALS = {"right": ("27432424", "12391924"), "left": ("22008760", "18026681")}


def verify_files(root):
    def read(name):
        return json.loads((root / f"{name}.json").read_text())

    raw, serials, poses, wrist = map(
        read, ("intrinsics", "camera_serials", "cam2base_extrinsics", "droid_wrist_extrinsics")
    )
    for side, rig in RIGS.items():
        ext, mini = SERIALS[side]
        key = rig.episode
        lab, _, date = key.split("+")
        assert mini == serials[key]["wrist_cam_serial"] and ext in serials[key].values()
        for serial, lens, pose in (
            (ext, rig.zed2, poses[key][ext]),
            (mini, rig.mini, wrist[lab + "|" + date]),
        ):
            camera = raw[key][serial]
            assert (camera["width"], camera["height"]) == (1280, 720)
            assert not any(camera["distCoeffs"])
            np.testing.assert_allclose(
                np.array(camera["cameraMatrix"])[[0, 2, 1, 3]],
                np.array(lens.k) * 4,
                atol=2e-6,
                rtol=0,
            )
            np.testing.assert_allclose(pose, lens.xyz + lens.rpy, atol=1e-6, rtol=0)
            print(
                side,
                serial,
                "horizontal and vertical FoV",
                np.degrees(2 * np.arctan(np.array([160, 90]) / lens.k[:2])),
            )


def verify_images():
    # A flat target gives a known centroid even off-axis, unlike a sphere.
    points = np.array([[x, y] for x in [-0.7, 0, 0.7] for y in [-0.38, 0, 0.38]])
    markers = "".join(
        f'<geom type="box" size=".026 .026 .0001" pos="{x} {y} 1.0001" rgba="1 0 0 1"/>'
        for x, y in points
    )
    xml = f"""<mujoco><visual><global offwidth="1280" offheight="720"/></visual>
    <worldbody><site name="attachment_site" rgba="0 0 0 0"/>
    <light type="directional" pos="0 0 0" dir="0 0 1"/>{markers}</worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    engine = Filament(4)
    scene = engine.scene(model)
    with mj.Renderer(model, height=720, width=1280) as classic:
        for side, rig in RIGS.items():

            def centered(lens):
                return Lens(lens.k, (0, 0, 0), (0, 0, 0))

            target = Rig(side, centered(rig.zed2), centered(rig.mini))
            for name, pair in (
                ("classic", target.views(classic, data)),
                ("filament", engine.views(scene, data, target)),
            ):
                for lens, image in zip((target.zed2, target.mini), pair, strict=True):
                    assert image.shape == (720, 1280, 3)
                    np.testing.assert_array_equal(pad(image), resize_with_pad(image, 224, 224))
                    coords = np.argwhere(image[:, :, 0] > 60)[:, ::-1] + 0.5
                    expected = 4 * (points * lens.k[:2] + lens.k[2:])
                    detected = np.array(
                        [
                            coords[np.linalg.norm(coords - p, axis=1) < 32].mean(axis=0)
                            for p in expected
                        ]
                    )
                    error = np.linalg.norm(detected - expected, axis=1).max()
                    print(side, name, lens.k[0], "worst pixel error", error)
                    assert error < 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    if args.calibration:
        verify_files(args.calibration)
    verify_images()
