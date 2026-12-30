"""Synthetic two-stage calibration for offline tests. Never used on hardware."""

from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import yaml

from rebot_policyik_sdk.dynamics import identification_digest
from rebot_policyik_sdk.hardware_config import JOINTS, config_path, load_config


WEIGHTS = np.array([.11, -.04, .12, .03, .025, -.015, .005, .006, .001, -.002])
BIAS = np.array([.01, -.02, .03, .04, -.05, .06])


def fitted_model(urdf):
    model = pin.buildModelFromUrdf(str(urdf))
    # Include a low-inertia wrist for which the gain search must abstain.
    for i, moment in enumerate((.03, .06, .04, .035, .0002, .00015), 1):
        mass = .025 if i >= 5 else .9
        model.inertias[i] = pin.Inertia(mass, np.array([.01, -.02, .03]), moment * np.eye(3))
    return model


def synthetic_profile(test):
    directory = TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    folder = Path(directory.name)
    base = config_path("rebotarm_rs.yaml")
    source = load_config(base).gravity_urdf
    model = fitted_model(source)
    tree = ET.parse(source)
    root = tree.getroot()
    ext = ET.SubElement(root, "rebot_identification", version="1", model="rs", kind="fused",
                        joints=" ".join(JOINTS), static_has_offset="true", sha256="")
    fields = {
        "static_idx_g": [5, 6, 9, 10, 13, 14, 17, 18, 21, 22],
        "static_pi_g": WEIGHTS, "static_offset": BIAS,
        "pi_phys": np.concatenate([model.inertias[i].toDynamicParameters() for i in range(1, 7)]),
        "fc": model.friction, "fv": model.damping,
    }
    for name, values in fields.items():
        ET.SubElement(ext, name).text = " ".join(map(str, values))
    ext.set("sha256", identification_digest(root, ext))
    tree.write(folder / "synthetic.urdf", encoding="utf-8")
    profile = folder / "profile.yaml"
    profile.write_text(yaml.safe_dump(dict(hardware_yaml=str(base.resolve()), calibration_dir=".")))
    return str(profile)
