"""An additional upright-block pick-and-place probe with a textured work surface."""

import hashlib
import xml.etree.ElementTree as ET
from functools import lru_cache

from _franka_assets import download
from _franka_tasks import Task

WOOD = "wood_table_001_diff_1k.png"


@lru_cache
def texture(cache):
    path = cache / WOOD
    source = "https://dl.polyhaven.org/file/ph-assets/Textures/png/1k/wood_table_001/"
    data = path.read_bytes() if path.exists() else download(source + WOOD)
    if (
        hashlib.sha256(data).hexdigest()
        != "aef45ab36d9f258b80edf278d417920b7326ad77c341d6618498d4598c59fd2c"
    ):
        raise ValueError("Poly Haven Wood Table 001 checksum mismatch")
    if not path.exists():
        path.write_bytes(data)
    return str(path.resolve())


def tabletop(seed, assets):
    task = Task.sample("bowl", seed)
    task.start[1] += 0.055
    task.block_half_height = 0.035
    task.start[2] = task.block_half_height + 0.002
    task.goal[1] -= 0.025
    xml = task.scene(assets, droid_mount=True)
    obj = xml.find(".//body[@name='object']/geom")
    obj.attrib.update(
        size=f".0225 .0225 {task.block_half_height}", mass="0.055", rgba="0.95 0.07 0.035 1"
    )
    asset = xml.find("asset")
    ET.SubElement(asset, "texture", name="oak", type="2d", file=texture(assets.parent))
    asset.find("material[@name='table_material']").attrib.update(
        texture="oak", rgba="1 1 1 1", texrepeat="2 2", roughness=".62", specular=".12"
    )
    asset.find("texture[@name='sky']").attrib.update(rgb1=".83 .85 .87", rgb2=".48 .46 .44")
    world = xml.find("worldbody")
    world.find("geom[@name='floor']").set("rgba", ".47 .44 .41 1")
    light = world.find("light")
    light.attrib.update(type="directional", dir="-.5 .2 -1", diffuse="1 1 1")
    return task, xml
