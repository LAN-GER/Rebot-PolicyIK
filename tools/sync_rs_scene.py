"""Update the training scene from the packaged Seeed URDF and rebuild SDK collision data.

Use --step-dir with the upstream RS directory to refresh the inline Link2,
Link5 and gripper hulls. Normal rebuilds use the packaged data without a checkout.
"""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from build_sdk_collision import MODELS, build


def import_contacts(root, directory):
    step = ET.parse(directory / "mjcf/rs_arm.xml")
    hulls = {}
    for group in ("arm", "gripper"):
        parts = ET.parse(directory / f"meshes/collision/{group}.xml")
        hulls.update((m.get("name"), m) for m in parts.findall("mesh"))
    assets = root.find("asset")
    names = set()
    for name, count in (("link2", 110), ("link5", 25), ("gripper_end", 27),
                        ("gripper_left", 43), ("gripper_right", 43)):
        key = f".//body[@name='{name}']"
        body = root.find(key)
        for g in body.findall("geom[@contype='1']"):
            body.remove(g)
        parts = step.findall(key + "/geom[@contype='1']")
        if len(parts) != count:
            raise ValueError(f"Expected {count} STEP hulls on {name}")
        for g in parts:
            mesh = g.get("mesh")
            if mesh not in hulls or mesh in names or g.get("name") != mesh:
                raise ValueError(f"Missing or duplicate STEP part on {name}: {mesh}")
            # Keep the 0.15 mm extra skin on the original gripper surfaces only.
            if name.startswith("gripper_") and any(token in mesh for token in ("_front_", "_rear_", "_heel_")):
                g.set("margin", "0.00015")
            body.append(g)
            names.add(mesh)
    for mesh in assets.findall("mesh"):
        if mesh.get("name") in names:
            assets.remove(mesh)
    assets.extend(mesh for name, mesh in hulls.items() if name in names)


def sync(step_dir=None):
    robot = ET.parse(MODELS / "b601_rs.urdf").getroot()
    scene = MODELS / "rs_arm.xml"
    root = ET.parse(scene).getroot()
    if step_dir:
        import_contacts(root, step_dir)
    assets = root.find("asset")
    keep = {g.get("mesh") for g in root.iter("geom") if g.get("contype") != "0"}
    for asset in list(assets):
        if asset.tag == "mesh" and asset.get("name") not in keep:
            assets.remove(asset)
    for material in robot.findall("material"):
        name = material.get("name") + "_mat"
        target = assets.find(f"material[@name='{name}']")
        if target is None:
            target = ET.SubElement(assets, "material", name=name)
        target.set("rgba", material.find("color").get("rgba"))

    bodies = {b.get("name"): b for b in root.iter("body")}
    if "gripper_pinion" not in bodies:
        gear = ET.SubElement(bodies["gripper_end"], "body", name="gripper_pinion")
        bodies["gripper_pinion"] = gear
        ET.SubElement(gear, "joint", name="pinion_joint", type="hinge", limited="true")
        # Gear mass is included in the identified palm. Use only numerical inertia.
        ET.SubElement(gear, "inertial", pos="0 0 0", mass="1e-8", diaginertia="2e-8 2e-8 2e-8")
        ET.SubElement(root.find("equality"), "joint", name="rack_pinion", joint1="pinion_joint",
                      joint2="joint_left", solref=".007 1", solimp=".99 .99 .001")
    elif step_dir:
        # Keep the same child order on the first and subsequent STEP imports.
        palm = bodies["gripper_end"]
        palm.remove(bodies["gripper_pinion"])
        palm.append(bodies["gripper_pinion"])
    # Distribute the 11 N s/m gripper damping by reflected inertia. Applying
    # the entire velocity gain to the light coupler destabilizes implicitfast.
    root.find("actuator/position[@name='joint7_servo']").set("kv", "0")
    slides = ("gripper_coupler", "gripper_left", "gripper_right", "gripper_pinion")
    for name, damping in zip(slides, (".09728", "5.4378", "5.4378", "1.9456e-6")):
        bodies[name].find("joint").set("damping", damping)
    for equality in root.findall("equality/joint"):
        if equality.get("joint1") in ("joint7", "pinion_joint"):
            equality.set("solimp", ".9999 .9999 .001")
    joints = {j.find("child").get("link"): j for j in robot.findall("joint")}
    for body in bodies.values():
        for visual in body.findall("geom[@contype='0']"):
            body.remove(visual)
    for link in robot.findall("link"):
        name = link.get("name")
        joint = joints.get(name)
        body = bodies[name]
        if joint is not None:
            origin = joint.find("origin")
            quat = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_quat()
            body.set("pos", origin.get("xyz"))
            body.set("quat", " ".join(f"{v:.16g}" for v in quat[[3, 0, 1, 2]]))
            if joint.get("type") == "revolute":
                hinge = body.find("joint")
                limit = joint.find("limit")
                hinge.set("axis", joint.find("axis").get("xyz"))
                hinge.set("range", limit.get("lower") + " " + limit.get("upper"))
        if name == "gripper_pinion":
            ratio = joint.find("mimic").get("multiplier")
            root.find("equality/joint[@name='rack_pinion']").set("polycoef", f"0 {ratio} 0 0 0")
        else:
            inertia = link.find("inertial")
            if np.any(np.fromstring(inertia.find("origin").get("rpy", "0 0 0"), sep=" ")):
                raise ValueError(f"Unexpected rotated inertia on {name}")
            inertial = body.find("inertial")
            inertial.set("mass", inertia.find("mass").get("value"))
            inertial.set("pos", inertia.find("origin").get("xyz"))
            inertial.set("fullinertia", " ".join(inertia.find("inertia").get(k)
                                                 for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        for visual in link.findall("visual"):
            if visual.find("origin") is not None and visual.find("origin").get("rpy", "0 0 0") != "0 0 0":
                raise ValueError(f"Expected a link-local STEP visual for {name}")
            mesh = Path(visual.find("geometry/mesh").get("filename")).relative_to("meshes")
            if not (MODELS / "meshes" / mesh).is_file():
                raise FileNotFoundError(mesh)
            ET.SubElement(assets, "mesh", name=mesh.stem, file=mesh.as_posix())
            geom = ET.SubElement(body, "geom", type="mesh", mesh=mesh.stem, group="1",
                                 material=visual.find("material").get("name") + "_mat",
                                 contype="0", conaffinity="0", mass="0")
            if visual.find("origin") is not None:
                geom.set("pos", visual.find("origin").get("xyz"))
    # The existing link1 contact hull uses the earlier J1 origin.
    bodies["link1"].find("geom[@contype='1']").set("pos", "-0.00034283 -0.00098683 0")
    ET.indent(root)
    scene.write_bytes(ET.tostring(root, encoding="utf-8") + b"\n")
    build()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-dir", type=Path)
    sync(parser.parse_args().step_dir)
