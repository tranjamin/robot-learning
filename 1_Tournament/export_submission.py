"""Export your two policies to the tournament submission format: high.onnx + low.onnx + team.json.

384.195 Robot Learning, Tournament 1.

    python export_submission.py --high high.onnx --low low.onnx \
        --group G07 --team "Quackers" --members "Ada Lovelace" "Alan Turing" --out submission

--high   your high-level .onnx (16 -> 3)
--low    your low-level .onnx (61 -> 14), or a low_policy.pt of the WalkerMLP network
         (default: the shipped gait checkpoints/base_walker.onnx)

Networks of your own design, inside Python:
    from export_submission import export_policy, write_team
    export_policy(my_high_net, "submission/high.onnx", obs_dim=16, act_dim=3)
    export_policy(my_low_net,  "submission/low.onnx",  obs_dim=61, act_dim=14)
    write_team("submission", group="G07", team="Quackers", members=[...], algorithm="...")

Each network must map the RAW observation to the DETERMINISTIC action (e.g. tanh(mean)
for a squashed Gaussian policy). Put any observation normalisation inside the network. Then run check_submission.py.
"""
import argparse
import json
import logging
from pathlib import Path
import shutil
import warnings

import numpy as np
import torch
import torch.nn as nn

from submission import (HIGH_ACT, HIGH_LIMIT, HIGH_OBS, LOW_ACT, LOW_LIMIT, LOW_OBS, load_onnx_policy,
                        sha256_file)


def _strip_metadata(path):
    """Drop the exporter's stack traces and doc strings (they hold file paths and line numbers),
    so the file, and its SHA-256, depend only on the network."""
    import onnx

    model = onnx.load(str(path))
    del model.metadata_props[:]
    model.doc_string = ""
    model.graph.doc_string = ""
    for nodes in [model.graph.node] + [f.node for f in model.functions]:
        for node in nodes:
            del node.metadata_props[:]
            node.doc_string = ""
    for value in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        del value.metadata_props[:]
        value.doc_string = ""
    onnx.save(model, str(path))


def export_policy(module, out_path, obs_dim=HIGH_OBS, act_dim=HIGH_ACT, atol=1e-4):
    """Export `module` (obs (1, obs_dim) -> action (1, act_dim)) to ONNX and verify it matches PyTorch."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    module = module.to("cpu").eval()
    limit = HIGH_LIMIT if (obs_dim, act_dim) == (HIGH_OBS, HIGH_ACT) else LOW_LIMIT
    example = torch.zeros(1, obs_dim, dtype=torch.float32)
    logging.getLogger("torch.onnx").setLevel(logging.ERROR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(module, (example,), str(out_path), input_names=["obs"], output_names=["action"],
                          dynamo=True, external_data=False, verbose=False)
    _strip_metadata(out_path)

    policy = load_onnx_policy(out_path, obs_dim, act_dim, limit)
    rng = np.random.default_rng(0)
    probe = rng.uniform(-1.0, 1.0, size=(256, obs_dim)).astype(np.float32)
    with torch.no_grad():
        ref = module(torch.as_tensor(probe)).numpy().reshape(len(probe), -1)
    if ref.shape[1] != act_dim:
        raise ValueError(f"network outputs {ref.shape[1]} numbers, expected {act_dim}")
    if np.abs(ref).max() > limit + 1e-6:
        print(f"[warning] the network outputs values outside [-{limit:g}, {limit:g}]; the referee clips them.")
    got = np.stack([policy(o) for o in probe])
    err = float(np.abs(got - np.clip(ref, -limit, limit)).max())
    if err > atol * max(1.0, float(np.abs(ref).max())):
        raise RuntimeError(f"ONNX output differs from PyTorch by {err:.2e}")
    print(f"Exported {out_path} ({out_path.stat().st_size} bytes), ONNX vs PyTorch max error {err:.1e}")
    return out_path


def export_low(low, out_path):
    """--low: an .onnx file (copied) or a low_policy.pt with a WalkerMLP state dict (exported)."""
    low, out_path = Path(low), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if low.suffix == ".onnx":
        load_onnx_policy(low, LOW_OBS, LOW_ACT, LOW_LIMIT)          # validate before copying
        shutil.copyfile(low, out_path)
        print(f"Copied low-level policy {low} -> {out_path}")
        return out_path
    from walker_net import WalkerMLP

    net = WalkerMLP()
    net.load_state_dict(torch.load(low, map_location="cpu", weights_only=True)["walker"])
    return export_policy(net, out_path, obs_dim=LOW_OBS, act_dim=LOW_ACT)


def export_high(high, out_path):
    """--high: a high-level .onnx (checked, then copied)."""
    high, out_path = Path(high), Path(out_path)
    if high.suffix != ".onnx":
        raise SystemExit(f"--high must be an .onnx file; export your network first with export_policy(...)")
    load_onnx_policy(high, HIGH_OBS, HIGH_ACT, HIGH_LIMIT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(high, out_path)
    print(f"Copied high-level policy {high} -> {out_path}")
    return out_path


def write_team(folder, group, team, members, algorithm, notes=""):
    """Write team.json next to high.onnx and low.onnx, with both SHA-256 fingerprints."""
    folder = Path(folder)
    info = {
        "group": group,
        "team": team,
        "members": list(members),
        "algorithm": algorithm,
        "notes": notes,
        "high_sha256": sha256_file(folder / "high.onnx"),
        "low_sha256": sha256_file(folder / "low.onnx"),
    }
    (folder / "team.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {folder / 'team.json'} (high {info['high_sha256'][:12]}..., low {info['low_sha256'][:12]}...)")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--high", default="high.onnx", help="high-level .onnx")
    parser.add_argument("--low", default="checkpoints/base_walker.onnx", help="low-level low_policy.pt or .onnx")
    parser.add_argument("--group", required=True, help="TUWEL group id, e.g. G07")
    parser.add_argument("--team", required=True, help="display name, max 24 characters")
    parser.add_argument("--members", nargs="+", required=True)
    parser.add_argument("--algorithm", default="", help="what you trained with, e.g. PPO")
    parser.add_argument("--notes", default="")
    parser.add_argument("--out", default="submission")
    args = parser.parse_args()

    out = Path(args.out)
    export_high(args.high, out / "high.onnx")
    export_low(args.low, out / "low.onnx")
    write_team(out, args.group, args.team, args.members, args.algorithm, args.notes)
    print(f"\nNext: python check_submission.py {args.out}")


if __name__ == "__main__":
    main()
