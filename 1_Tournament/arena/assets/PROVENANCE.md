# Vendored assets

Do not edit these by hand: they define the physics of every race (the referee fingerprints them).

| field | value |
| --- | --- |
| source | https://huggingface.co/spaces/pollen-robotics/microduck-simulator |
| commit | `10c600e54ea52f239887308387cb8fc458ecb3e4` |
| vendored | 2026-09-09T14:37:11Z |

## Why this is pinned

The MJCF is the physics every recorded time was measured against. Re-vendoring can change
what a policy scores, which invalidates the leaderboard. When it happens, bump
`RUNNER_VERSION` in `arena/constants.py` in the same commit so old and new runs are never
compared.

Only the legged rig (`robot/legs/`) is used in Tournament 1. The 3D viewer's
`visualizer/robot/kinematics.json` and `microduck.glb` come from the same commit; mesh
names match the kinematics' `geom.mesh` values.

## Policies in `checkpoints/`

| file | what | source |
|---|---|---|
| `base_walker.onnx` | the shipped low-level policy (warm start): walks on command, cannot get up after a fall | trained for this course on the Vienna marathon task (rsl_rl, mjlab) |
| `opponent_*.onnx`, `opponents_tactics.npz` | the scripted practice ducks (CLEAN, BAD) | trained for this course |
