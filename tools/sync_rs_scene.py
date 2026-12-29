"""Update the training scene from the packaged Seeed URDF and rebuild SDK collision data.

The empty gripper training rig retains its coupled slides, servos, contact
exclusions and convex collision proxies. The pinion at closed travel is
purely visual. It must never introduce an extra control coordinate.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from build_sdk_collision import MODELS, build


def sync():
    robot = ET.parse(MODELS / "b601_rs.urdf").getroot()
    scene = MODELS / "rs_arm.xml"
    root = ET.parse(scene).getroot()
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
    joints = {j.find("child").get("link"): j for j in robot.findall("joint")}
    for body in bodies.values():
        for visual in body.findall("geom[@contype='0']"):
            body.remove(visual)
    for link in robot.findall("link"):
        name = link.get("name")
        joint = joints.get(name)
        # Attach the display gear to the palm without a new moving body.
        parent = "gripper_end" if name == "gripper_pinion" else name
        body = bodies[parent]
        if name in bodies:
            if joint is not None:
                origin = joint.find("origin")
                quat = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_quat()
                body.set("pos", origin.get("xyz"))
                body.set("quat", " ".join(f"{v:.16g}" for v in quat[[3, 0, 1, 2]]))
                if joint.get("type") == "revolute":
                    hinge = body.find("joint")
                    limit = joint.find("limit")
                    hinge.set("axis", joint.find("axis").get("xyz"))
                    hinge.set("range", limit.get("lower") + " " + limit.get("upper"))
            inertia = link.find("inertial")
            if np.any(np.fromstring(inertia.find("origin").get("rpy", "0 0 0"), sep=" ")):
                raise ValueError(f"Unexpected rotated inertia on {name}")
            inertial = body.find("inertial")
            inertial.set("mass", inertia.find("mass").get("value"))
            inertial.set("pos", inertia.find("origin").get("xyz"))
            inertial.set("fullinertia", " ".join(inertia.find("inertia").get(k)
                                                 for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        for visual in link.findall("visual"):
            if visual.find("origin") is not None:
                raise ValueError(f"Expected a link-local STEP visual for {name}")
            mesh = Path(visual.find("geometry/mesh").get("filename")).relative_to("meshes")
            if not (MODELS / "meshes" / mesh).is_file():
                raise FileNotFoundError(mesh)
            ET.SubElement(assets, "mesh", name=mesh.stem, file=mesh.as_posix())
            geom = ET.SubElement(body, "geom", type="mesh", mesh=mesh.stem, group="1",
                                 material=visual.find("material").get("name") + "_mat",
                                 contype="0", conaffinity="0", mass="0")
            if parent != name:
                geom.set("pos", joint.find("origin").get("xyz"))
    # The existing link1 contact hull uses the earlier J1 origin.
    bodies["link1"].find("geom[@contype='1']").set("pos", "-0.00034283 -0.00098683 0")
    ET.indent(root)
    scene.write_bytes(ET.tostring(root, encoding="utf-8") + b"\n")
    build()


if __name__ == "__main__":
    sync()
