"""Import the two pinions from the pinned Seeed Rebot_Arm_description directory."""

import argparse
import hashlib
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from build_sdk_collision import ROOT


FACET = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("attr", "<u2")])


def read(path, digest):
    raw = path.read_bytes()
    # The solid boundaries below are specific to the original binary STL export.
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Expected the unmodified Seeed 12bd0fb mesh at {path}")
    return np.frombuffer(raw, dtype=FACET, offset=84)["points"].astype(float)


def write(path, triangles):
    facets = np.zeros(len(triangles), dtype=FACET)
    facets["points"] = triangles
    a, b, c = facets["points"].astype(float).transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    if not np.all(lengths > 0):
        raise ValueError(f"Degenerate triangle in {path}")
    facets["normal"] = normals / lengths[:, None]
    header = b"PolicyIK B601 gripper visual".ljust(80, b"\0")
    path.write_bytes(header + struct.pack("<I", len(facets)) + facets.tobytes())


def relieve_flanks(gear):
    """Clear the rack corners without changing the tip, bore or root diameters."""
    points = gear.reshape(-1, 3).copy()
    _, y, z = points.T
    radius = np.hypot(y, z)
    angle = np.arctan2(y, z)
    # Fold all 16 tips onto one tooth to locate the two flanks in either STL.
    phase = np.angle(np.mean(np.exp(16j * angle[radius > .00899]))) / 16
    side = np.sign((angle - phase + np.pi / 16) % (np.pi / 8) - np.pi / 16)
    # The two CAD exports intersect the racks between successive pitch points.
    # Taper the 40 micrometre tangential relief to zero at the root and tip.
    relief = np.interp(radius * 1000, [6.75, 7.15, 8.1, 8.75], [0, 1, 1, 0]) * .00004
    shift = side * relief / radius
    points[:, 1], points[:, 2] = (y * np.cos(shift) - z * np.sin(shift),
                                  y * np.sin(shift) + z * np.cos(shift))
    return points.reshape(gear.shape)


def sync(source):
    dm = source / "DM/meshes/visual"
    rs = source / "RS/meshes/visual"
    base = "colored_gripper_base_seeed_yellow.stl"
    steel = "step_gripper_pinion_fastener_steel.stl"
    yellow = read(dm / base, "5632650c7506d5ea9699fd7fee674c937ec764f98ce2123d80a5094d94c2e6f1")
    gear, rail, rotor = np.split(yellow, [2338, 4550])
    screws = read(dm / "colored_gripper_base_hardware_black.stl",
                  "9e89b784b7db552d5fea7c5f57a8317f4d23ace19e594bb59e18ada37471569e")
    rs_gear = read(rs / steel, "7155583089eeea7fd6b7333b9588d489b11ef15b8ede4c89a83c11cf0e6bf365")

    folder = ROOT / "models/dm"
    joint = ET.parse(folder / "b601_dm.urdf").find("joint[@name='pinion_joint']")
    center = np.fromstring(joint.find("origin").get("xyz"), sep=" ")
    # At closure the nearest upper rack tip (Y = 0.380595 mm) faces a valley.
    # Measure the tooth angle from +Z towards +Y, i.e. about the joint's -X.
    ratio = float(joint.find("mimic").get("multiplier"))
    phase = .000380595 * ratio - np.pi / 16 - np.deg2rad(1.021176)
    rotation = Rotation.from_rotvec([-phase, 0, 0]).as_matrix()
    out = folder / "meshes/visual"
    write(out / base, rail)
    write(out / "colored_gripper_pinion_seeed_yellow.stl", (relieve_flanks(gear) - center) @ rotation.T)
    write(out / "colored_gripper_rotor_seeed_yellow.stl", (rotor - center) @ rotation.T)
    write(out / "colored_gripper_pinion_hardware_black.stl", (screws - center) @ rotation.T)
    write(ROOT / "models/rs/meshes/visual" / steel, relieve_flanks(rs_gear))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Seeed Rebot_Arm_description at 12bd0fb")
    sync(parser.parse_args().source)
