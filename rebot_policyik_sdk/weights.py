"""Load a TorchScript policy paired with its training model metadata."""

import json

import torch


def load_actor(path, arm):
    key = f"{arm}.json"
    metadata = {key: ""}
    actor = torch.jit.load(str(path), map_location="cpu", _extra_files=metadata).eval()
    if not metadata[key]:
        raise ValueError(f"Actor is missing the {arm.upper()} training metadata")
    setup = json.loads(metadata[key])
    if setup.get("arm", "rs") != arm:
        raise ValueError("Actor and hardware profile select different arms")
    return actor, setup
