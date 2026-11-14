"""Input sources per setting: one dataset per input setting, each fold from its chosen track.

gt: the 3D ground truth projected by the dataset camera, used as the 2D track: per frame the
projected bottom of the ball (centre lowered by its radius, the point every method reads), NaN
where the ball is behind the camera or outside the image, the projected true diameter
f * D / depth as the box size (which therefore gives the exact depth), no player-foot step, and
anchors at the true contact heights recomputed from this track.
real (published heads) and heads (fine-tuned heads, det,cal):
each fold takes the contact-free track chosen on that fold's validation (Config.TRACK_SOURCE:
Track-Phys in folds 1-3, Track-CV in fold 4). The GT contact heights z_start / z_end are kept for
training labels and the test draws only.
Output: outputs/eval/data/<setting>_src/fold_<k>/ and flights.csv.
Run in the snv3d env (torch): scripts/py --env snv3d scripts/input_sources.py
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as Config
from arcprior.contacts import contact_anchors
from arcprior.rays import project

SOURCES = {
    "gt": {f: "gt" for f in Config.FOLDS},
    "real": {f: f"real_{track}" for f, track in Config.TRACK_SOURCE.items()},
    "heads": {f: f"heads_{track}" for f, track in Config.TRACK_SOURCE.items()},
}


def projected_inputs(arrays: dict) -> dict:
    """GT inputs of one fold file: the projected 3D ground truth as track, size and anchors."""
    xyz = torch.as_tensor(arrays["xyz"]).double()
    rot, trans, intr = (torch.as_tensor(arrays[k]).double() for k in ("rot", "trans", "intr"))
    bottom = xyz - torch.tensor([0.0, 0.0, Config.BALL_RADIUS_M], dtype=xyz.dtype)
    uv, _ = project(bottom, rot, trans, intr)
    _, depth = project(xyz, rot, trans, intr)
    n = torch.as_tensor(arrays["n"]).long()
    frames = torch.arange(xyz.shape[1])[None]
    height = torch.as_tensor(arrays["image_h"]).double()
    inside = (uv[..., 0] >= 0) & (uv[..., 0] < Config.IMAGE_WIDTH_PX) & (uv[..., 1] >= 0) & \
        (uv[..., 1] < height[:, None])
    present = (frames < n[:, None]) & torch.isfinite(xyz).all(-1) & (depth > 1e-3) & inside
    uv = torch.where(present[..., None], uv, torch.full_like(uv, float("nan")))
    size = intr[..., 0] * Config.BALL_DIAMETER_M / depth.clamp(min=1e-3)
    size = torch.where(present, size, torch.full_like(size, float("nan")))
    contact = {"h_start": torch.as_tensor(arrays["z_start"]).float(),
               "h_end": torch.as_tensor(arrays["z_end"]).float(),
               "start_given": torch.isfinite(torch.as_tensor(arrays["z_start"])),
               "end_given": torch.isfinite(torch.as_tensor(arrays["z_end"]))}
    anchors = contact_anchors(uv.float(), rot.float(), trans.float(), intr.float(), present, n,
                              contact)
    pitch = np.full(arrays["pitch_xy"].shape, np.nan, dtype=np.float32)
    rows = np.arange(len(arrays["n"]))
    pitch[rows, 0] = anchors["start_xy"].numpy()
    pitch[rows, arrays["n"] - 1] = anchors["end_xy"].numpy()
    out = dict(arrays)
    out.update(uv_det=uv.numpy().astype(np.float32), size_det=size.numpy().astype(np.float32),
               score_det=np.where(present.numpy(), 1.0, np.nan).astype(np.float32),
               foot_corrected=np.zeros(present.shape, bool), pitch_xy=pitch)
    return out


def copy_fold(source: Path, target: Path, project_gt: bool) -> None:
    """One fold folder; with project_gt every split file gets the projected GT inputs."""
    if not project_gt:
        shutil.copytree(source, target)
        return
    target.mkdir(parents=True)
    for path in sorted(source.iterdir()):
        if path.suffix != ".npz":
            shutil.copy(path, target / path.name)
            continue
        with np.load(path) as archive:
            arrays = {k: archive[k] for k in archive.files}
        np.savez_compressed(target / path.name, **projected_inputs(arrays))


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    for name, folds in SOURCES.items():
        out = Config.EVAL_DATA / f"{name}_src"
        if (out / "build.json").exists():
            print(f"{out} exists")
            continue
        for fold, source in folds.items():
            copy_fold(Config.FOLDS_DIR / source / f"fold_{fold}", out / f"fold_{fold}",
                      project_gt=name == "gt")
        shutil.copy(Config.FOLDS_DIR / folds["1"] / "flights.csv", out / "flights.csv")
        (out / "build.json").write_text(json.dumps({"folds": folds}, indent=1))
        print(name, folds)


if __name__ == "__main__":
    main()
