"""Import the source meshes, collision decompositions and articulated subtrees."""

import xml.etree.ElementTree as ET

import numpy as np

CABINET_SCALE = 1.65
DRAWER_PULL = np.array([0.10191, 0.04801, 0]) * CABINET_SCALE
TREE_SCALE = 0.85
# Endpoints of the upper left branch (collision mesh 5), in the upright tree frame.
BRANCH = TREE_SCALE * np.array([[-0.045, 0, 0.119], [-0.106, 0, 0.143]])
LOOP = np.array([0.003, 0.047, 0.0])
TREE_OFFSET = LOOP - BRANCH.mean(axis=0)
MUG_HEIGHT = TREE_SCALE * 0.1518 - TREE_OFFSET[2]


def vector(a):
    return " ".join(map(str, a))


def import_model(scene, path, scale=1.0):
    source = ET.parse(path)
    for asset in source.findall("asset/*"):
        # ABC includes an unused absolute path to an author's ceramic texture.
        if asset.get("name") in ("tex-bowl_7", "bowl_7"):
            continue
        if "file" in asset.attrib:
            asset.set("file", str((path.parent / asset.get("file")).resolve()))
        if asset.tag == "mesh" and scale != 1:
            asset.set("scale", vector(np.fromstring(asset.get("scale"), sep=" ") * scale))
        scene.find("asset").append(asset)
    return source.find(".//body[@name='object']")


def vessel(scene, parent, root, kind):
    """Use only the model's visual and convex collision meshes, omitting task markers."""
    mug = kind == "mug"
    source = import_model(scene, root / kind / "model.xml", 1 if mug else 1.35)
    for g in source.findall("geom[@mesh]"):
        if mug:
            # Center on the cup, turn the handle toward +Y.
            g.set("quat", "0 0 0 1")
            g.set("pos", "0 0.0173 0")
        if g.get("contype") == "0":
            g.set("mass", "0")
        else:
            g.attrib.update(
                rgba="0 0 0 0",
                group="3",
                solref="0.006 1",
                friction="1.2 0.02 0.002",
                condim="4",
                density="350",
            )
        parent.append(g)


def tree(scene, root, goal):
    assets = scene.find("asset")
    ET.SubElement(
        assets,
        "texture",
        name="rack",
        type="2d",
        file=str((root / "mug_tree/texture.png").resolve()),
    )
    ET.SubElement(assets, "material", name="rack", texture="rack")
    body = ET.SubElement(
        scene.find("worldbody"),
        "body",
        name="tree",
        pos=vector(goal + TREE_OFFSET),
        euler=vector([np.pi / 2, 0, 0]),
    )
    for i in range(-1, 11):
        name = "model" if i == -1 else f"model_collision_{i}"
        path = root / "mug_tree" / f"{name}.obj"
        ET.SubElement(
            assets,
            "mesh",
            name=name,
            file=str(path.resolve()),
            scale=vector([0.15 * TREE_SCALE] * 3),
        )
        geom = ET.SubElement(body, "geom", type="mesh", mesh=name)
        if i == -1:
            geom.attrib.update(contype="0", conaffinity="0", material="rack")
        else:
            geom.attrib.update(group="3", rgba="0 0 0 0")
        if i == 5:
            geom.set("name", "peg")


def cabinet(scene, root, start):
    """Keep LIBERO's top slide and lock the lower two drawers."""
    base = import_model(scene, root / "short_cabinet.xml", CABINET_SCALE).find("body")
    # Source local axes point out of the front, up and to the left.
    base.set("pos", vector(start + [0, DRAWER_PULL[0], -DRAWER_PULL[1]]))
    for body in base.findall("body"):
        body.remove(body.find("inertial"))
        joint = body.find("joint")
        if body.get("name") == "drawer_top":
            body.set("name", "object")
            joint.attrib.update(name="travel", range="0 0.14", damping="5", frictionloss="0.4")
        else:
            body.remove(joint)
        for site in body.findall("site"):
            body.remove(site)
    for g in base.iter("geom"):
        if g.get("mesh"):
            g.set("mass", "0")
            continue
        pos = np.fromstring(g.get("pos"), sep=" ")
        if pos[0] > 0.094 and pos[1] > 0.04:
            g.set("name", "handle" if pos[0] > 0.101 else f"support_{pos[2]}")
        g.attrib.update(
            pos=vector(pos * CABINET_SCALE),
            size=vector(np.fromstring(g.get("size"), sep=" ") * CABINET_SCALE),
            rgba="0 0 0 0",
            solref="0.006 1",
            friction="1 0.01 0.001",
            group="3",
        )
    scene.find("worldbody").append(base)


def microwave(scene, root, pivot):
    """LIBERO uses a negative hinge angle. Reverse the axis for positive opening."""
    base = import_model(scene, root / "microwave.xml")
    door = base.find("body")
    mount = np.fromstring(door.get("pos"), sep=" ")
    base.attrib.update(
        name="oven",
        pos=vector(pivot - [mount[1], -mount[0], mount[2]]),
        euler=vector([0, 0, -np.pi / 2]),
    )
    door.set("name", "object")
    door.find("joint").attrib.update(
        name="travel", axis="0 0 -1", range="0 1", damping="0.25", frictionloss="0.025"
    )
    for site in base.findall("site"):
        base.remove(site)
    for body in (base, door):
        for g in body.findall("geom"):
            cls = g.attrib.pop("class")
            if cls == "microwave":
                if not g.get("mesh"):
                    body.remove(g)
                    continue
                g.attrib.update(
                    type="mesh",
                    material=g.get("material", "micro_black"),
                    contype="0",
                    conaffinity="0",
                    mass="0",
                )
            else:
                g.attrib.update(group="3", rgba="0 0 0 0")
                if g.get("type") == "capsule":
                    g.set(
                        "name",
                        "handle" if not g.get("euler") else "support_" + g.get("pos").split()[-1],
                    )
    # Render the supplied steel pull STL in place of the optional capsule visuals.
    ET.SubElement(
        door,
        "geom",
        type="mesh",
        mesh="microhandle",
        pos=vector(-mount),
        material="micro_metal",
        contype="0",
        conaffinity="0",
        mass="0",
    )
    scene.find("worldbody").append(base)
