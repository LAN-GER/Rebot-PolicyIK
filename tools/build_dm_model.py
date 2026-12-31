"""Build DM dynamic and full-travel planning scenes from the same URDF."""
import argparse
import struct
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from build_sdk_collision import ROOT, hull_vertices


SLIDE_DAMPING = 8
PINION_INERTIA = 2e-8


def collision_parts(path, depth):
    if depth == 0:
        return [hull_vertices(path)]
    facets = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("attr", "<u2")])
    parts = [np.fromfile(path, dtype=facets, offset=84)["points"]]
    # A hull bridging the recessed mounting face and the rim fills free
    # space at high J5. Keep each triangle intact on one side of the split.
    if path.name in ("link4.STL", "link6.STL"):
        triangles = parts[0]
        if path.name == "link4.STL":
            mask = triangles[:, :, 1].max(axis=1) <= np.float32(-.0375)
        else:
            mask = triangles[:, :, 2].min(axis=1) < 0
        parts = [triangles[mask], triangles[~mask]]
        if path.name == "link4.STL":
            shoulder = parts.pop()
            lip = shoulder[:, :, 1].max(axis=1) <= -.035
            parts.extend([shoulder[lip], shoulder[~lip]])
        depth -= 1
    for _ in range(depth):
        groups = []
        for triangles in parts:
            centers = triangles.mean(axis=1)
            axis = np.ptp(centers, axis=0).argmax()
            order = centers[:, axis].argsort()
            groups.extend(triangles[indices] for indices in np.array_split(order, 2))
        parts = groups
    hulls = []
    for triangles in parts:
        points = np.unique(triangles.reshape(-1, 3), axis=0)
        hulls.append(points[ConvexHull(points).vertices])
    return hulls


def finger_parts(link, *, write_stl):
    """Use actual rigid membership, including the crossed rack, in URDF and MJCF."""
    model_dir = ROOT / "models/dm"
    files = [model_dir / m.get("filename") for m in link.findall("visual/geometry/mesh")]
    if len(files) != 4 or any(v.get("xyz") != "0 0 0" for v in link.findall("visual/origin")):
        raise ValueError(f"Expected four link-local parts for {link.get('name')}")
    if write_stl:
        # The optional input directory is read-only. Only regenerate packaged STL files.
        target = model_dir / link.find("collision/geometry/mesh").get("filename")
        records = b"".join(f.read_bytes()[84:] for f in files)
        if len(records) % 50:
            raise ValueError(f"Invalid finger components for {target}")
        header = b"PolicyIK DM finger from four link-local components".ljust(80, b"\0")
        target.write_bytes(header + struct.pack("<I", len(records) // 50) + records)
    return [hull_vertices(f) for f in files]


def build(mesh_dir, *, dynamic=False):
    config_dir = ROOT / "config"
    profile = yaml.safe_load((config_dir / "rebotarm_dm.yaml").read_text())
    gains = {motor["name"]: motor for motor in profile["joints"]}
    robot = ET.parse(config_dir / profile["urdf"]).getroot()
    model = ET.Element("mujoco", model="B601-DM")
    ET.SubElement(model, "compiler", angle="radian")
    ET.SubElement(model, "option", timestep=str(1 / 300), integrator="implicitfast")
    left = robot.find("joint[@name='finger_left']/limit")
    right = robot.find("joint[@name='finger_right']/limit")
    if any(float(left.get(k)) != float(right.get(k)) for k in ("effort", "velocity")):
        raise ValueError("The coupled DM fingers must have matching force and speed limits")
    custom = ET.SubElement(model, "custom")
    ET.SubElement(custom, "numeric", name="finger_force_limit", data=left.get("effort"))
    ET.SubElement(custom, "numeric", name="finger_speed_limit", data=left.get("velocity"))
    assets = ET.SubElement(model, "asset")
    for material in robot.findall("material"):
        ET.SubElement(assets, "material", name=material.get("name"), rgba=material.find("color").get("rgba"))
    world = ET.SubElement(model, "worldbody")
    ET.SubElement(world, "geom", name="floor", type="plane", size="1 1 .02", rgba=".35 .37 .39 1")
    ET.SubElement(world, "light", pos="0.2 -0.4 1.5", dir="0 0 -1")
    marker = ET.SubElement(world, "body", name="goal", mocap="true")
    ET.SubElement(marker, "site", name="target", size=".012", rgba="0 .8 .3 .7")
    actuators = ET.SubElement(model, "actuator")
    bodies = {}
    links = {link.get("name"): link for link in robot.findall("link")}
    parents = {j.find("child").get("link"): j for j in robot.findall("joint")}
    for name, link in links.items():
        joint = parents.get(name)
        parent = world if joint is None else bodies[joint.find("parent").get("link")]
        body = bodies[name] = ET.SubElement(parent, "body", name=name)
        if joint is not None:
            origin = joint.find("origin")
            body.set("pos", origin.get("xyz"))
            angles = [float(v) for v in origin.get("rpy").split()]
            quat = Rotation.from_euler("xyz", angles).as_quat()[[3, 0, 1, 2]]
            body.set("quat", " ".join(map(str, quat)))
            if name == "gripper_pinion":
                if link.find("collision") is not None or link.find("inertial") is not None:
                    raise ValueError("The enclosed pinion is already included in the palm")
                if dynamic:
                    # Match the slide's damping/mass ratio. Otherwise implicitfast
                    # damps the rack and wheel at different rates on reversals.
                    limit = joint.find("limit")
                    mass = float(links["finger_left_link"].find("inertial/mass").get("value"))
                    damping = PINION_INERTIA * SLIDE_DAMPING / mass
                    ET.SubElement(body, "joint", name=joint.get("name"), type="hinge",
                                  axis=joint.find("axis").get("xyz"), damping=str(damping),
                                  range=f"{limit.get('lower')} {limit.get('upper')}")
                    ET.SubElement(body, "inertial", pos="0 0 0", mass="1e-8",
                                  diaginertia=" ".join([str(PINION_INERTIA)] * 3))
            elif joint.get("type") == "revolute":
                axis, limit = joint.find("axis"), joint.find("limit")
                j = joint.get("name")
                ET.SubElement(body, "joint", name=j, axis=axis.get("xyz"), damping=".5",
                              range=f"{limit.get('lower')} {limit.get('upper')}")
                kp, kd = gains[j]["kp"], gains[j]["kd"]
                effort = limit.get("effort")
                ET.SubElement(actuators, "position", name=j+"_servo", joint=j, kp=str(kp), kv=str(kd),
                              forcerange=f"-{effort} {effort}")
        inertial = link.find("inertial")
        if inertial is not None:
            if inertial.find("origin").get("rpy") != "0 0 0":
                raise ValueError(f"Expected link-frame inertia for {name}")
            inertia = inertial.find("inertia")
            ET.SubElement(body, "inertial", pos=inertial.find("origin").get("xyz"),
                          mass=inertial.find("mass").get("value"),
                          fullinertia=" ".join(inertia.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        for visual in link.findall("visual"):
            mesh_file = visual.find("geometry/mesh").get("filename")
            mesh_name = Path(mesh_file).stem
            ET.SubElement(assets, "mesh", name=mesh_name, file=mesh_file)
            origin = visual.find("origin")
            if origin.get("rpy") != "0 0 0":
                raise ValueError(f"Expected link-frame visual mesh for {name}")
            ET.SubElement(body, "geom", type="mesh", mesh=mesh_name, pos=origin.get("xyz"),
                          material=visual.find("material").get("name"), group="1",
                          contype="0", conaffinity="0", mass="0")
        if name == "gripper_pinion":
            continue
        collision = link.find("collision")
        origin = collision.find("origin")
        if origin.get("rpy") != "0 0 0":
            raise ValueError(f"Expected link-frame collision mesh for {name}")
        mesh = Path(collision.find("geometry/mesh").get("filename")).name
        depth = 4 if name.startswith("link") else 0
        slide = joint is not None and joint.get("type") == "prismatic"
        parts = finger_parts(link, write_stl=not dynamic) if slide else collision_parts(mesh_dir / mesh, depth)
        if slide and dynamic:
            limits = joint.find("limit")
            ET.SubElement(body, "joint", name=joint.get("name"), type="slide", damping=str(SLIDE_DAMPING),
                          axis=joint.find("axis").get("xyz"),
                          range=f"{limits.get('lower')} {limits.get('upper')}")
        for index, points in enumerate(parts):
            if slide and not dynamic:
                # Sweep each passive finger through its entire allowed travel.
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                limits = joint.find("limit")
                points = np.vstack([points + float(limits.get(bound)) * axis for bound in ("lower", "upper")])
                points = points[ConvexHull(points).vertices]
            part = f"{name}_{index}"
            ET.SubElement(assets, "mesh", name=part, vertex=" ".join(format(x, ".9g") for x in points.ravel()))
            geom = ET.SubElement(body, "geom", name=part, type="mesh", mesh=part,
                                 pos=origin.get("xyz"), mass="0", group="3", rgba="0 0 0 0")
            if dynamic and slide:
                # Upstream DM grip contact parameters, without changing margins.
                geom.attrib.update(condim="6", friction="1.5 0.04 0.01",
                                   solref=".002 1", solimp=".98 .995 .0005")
    contact = ET.SubElement(model, "contact")
    ET.SubElement(contact, "exclude", body1="base_link", body2="link1")
    if dynamic:
        # Internal seams are part of the same assembly. Keep external contacts.
        ET.SubElement(contact, "exclude", body1="finger_left_link", body2="finger_right_link")
        equality = ET.SubElement(model, "equality")
        for child in ("finger_right_link", "gripper_pinion"):
            joint = parents[child]
            mimic = joint.find("mimic")
            constraint = ET.SubElement(equality, "joint", joint1=joint.get("name"), joint2=mimic.get("joint"),
                                       polycoef=f"{mimic.get('offset')} {mimic.get('multiplier')} 0 0 0",
                                       solref=".007 1", solimp=".9999 .9999 .001")
            if child == "gripper_pinion":
                constraint.set("name", "rack_pinion")
        # Both opposed racks travel 1:1, so their forces add at the driven slide.
        force = 2 * float(left.get("effort"))
        ET.SubElement(actuators, "position", name="finger_servo", joint="finger_left",
                      kp="300", kv="0", inheritrange="1", forcerange=f"-{force:g} {force:g}")
    ET.SubElement(bodies["end_link"], "site", name="tcp", size=".003", rgba="1 0 0 1")
    ET.indent(model)
    filename = "dm_reach.xml" if dynamic else "dm_arm.xml"
    (ROOT / "models/dm" / filename).write_bytes(ET.tostring(model, encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh_dir", type=Path, nargs="?", default=ROOT / "models/dm/meshes/collision",
                        help="Input for base, arm and palm meshes. Fingers use the packaged URDF visuals.")
    folder = parser.parse_args().mesh_dir
    build(folder)
    build(folder, dynamic=True)
