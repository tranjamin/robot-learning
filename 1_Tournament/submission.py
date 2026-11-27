"""Load and fingerprint a Tournament 1 submission: high.onnx + low.onnx + team.json.

384.195 Robot Learning, Tournament 1.

The referee loads every submission through this file, so what passes here on
your machine passes at the referee. A submission is a folder:

    submission/
        high.onnx   high-level policy: race observation (float32, 16) -> command action (3), 5 Hz
        low.onnx    low-level policy: robot observation (float32, 61) -> joint action (14), 50 Hz
        team.json   {"group": "G07", "team": "Quackers", "members": [...], "algorithm": "...",
                     "high_sha256": "<sha256 of high.onnx>", "low_sha256": "<sha256 of low.onnx>"}

Both networks are stateless (same observation -> same action) and self-contained.
Create the folder with export_submission.py and check it with check_submission.py.
"""
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort

HIGH_OBS, HIGH_ACT, HIGH_LIMIT = 16, 3, 1.0     # high-level action in [-1, 1]^3
LOW_OBS, LOW_ACT, LOW_LIMIT = 61, 14, 12.0      # low-level action: joint offsets, clipped to +-12 rad
MAX_POLICY_BYTES = 10 * 1024 * 1024
TEAM_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,23}$")
GROUP_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,16}$")
REQUIRED_TEAM_KEYS = ("group", "team", "members", "algorithm", "high_sha256", "low_sha256")


class SubmissionError(Exception):
    """A submission cannot be raced, with a reason fit to show the group."""


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _width(shape):
    """Last axis size, or None when symbolic/unknown."""
    if not shape:
        return None
    return shape[-1] if isinstance(shape[-1], int) else None


@dataclass
class OnnxPolicy:
    """A loaded policy network; call it with one observation to get one action (clipped, NaN -> 0)."""

    name: str
    path: str
    sha256: str
    obs_dim: int
    act_dim: int
    limit: float
    session: ort.InferenceSession = field(repr=False)
    input_name: str = field(repr=False)
    output_name: str = field(repr=False)
    input_shape: tuple = field(repr=False)
    nonfinite_actions: int = 0

    def __call__(self, obs):
        x = np.asarray(obs, dtype=np.float32).reshape(self.input_shape)
        out = self.session.run([self.output_name], {self.input_name: x})[0]
        act = np.asarray(out, dtype=np.float32).reshape(-1)
        if act.size != self.act_dim:
            raise SubmissionError(f"{Path(self.path).name} returned {act.size} numbers, expected {self.act_dim}")
        if not np.all(np.isfinite(act)):
            # Counted and reported; NaN/inf components are replaced by 0.
            self.nonfinite_actions += 1
            act = np.where(np.isfinite(act), act, 0.0).astype(np.float32)
        return np.clip(act, -self.limit, self.limit)

    act = __call__


def load_onnx_policy(path, obs_dim, act_dim, limit, name=None):
    """Load one policy network, or raise SubmissionError saying exactly why not."""
    path = Path(path)
    try:
        blob = path.read_bytes()
    except OSError as exc:
        raise SubmissionError(f"cannot read {path}: {exc}") from exc
    if len(blob) > MAX_POLICY_BYTES:
        raise SubmissionError(f"{path.name} is {len(blob)} bytes; the limit is {MAX_POLICY_BYTES}")

    # One thread, sequential, loaded from bytes: deterministic, and external weight files cannot be used.
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    try:
        session = ort.InferenceSession(blob, options, providers=["CPUExecutionProvider"])
    except Exception as exc:  # onnxruntime raises several types here
        raise SubmissionError(f"{path.name} is not a loadable, self-contained ONNX model: {exc}") from exc

    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise SubmissionError(f"{path.name} must have exactly 1 input and 1 output, has {len(inputs)} and {len(outputs)}")
    inp, out = inputs[0], outputs[0]
    if inp.type != "tensor(float)":
        raise SubmissionError(f"{path.name}: input must be float32, is {inp.type}")
    if len(inp.shape) not in (1, 2):
        raise SubmissionError(f"{path.name}: input must have shape [{obs_dim}] or [1, {obs_dim}], has {inp.shape}")
    if len(inp.shape) == 2 and isinstance(inp.shape[0], int) and inp.shape[0] != 1:
        raise SubmissionError(f"{path.name}: input batch size must be 1 or symbolic, is {inp.shape[0]}")
    if _width(inp.shape) not in (None, obs_dim):
        raise SubmissionError(f"{path.name}: observation width is {_width(inp.shape)}, expected {obs_dim}")
    if _width(out.shape) not in (None, act_dim):
        raise SubmissionError(f"{path.name}: action width is {_width(out.shape)}, expected {act_dim}")

    policy = OnnxPolicy(
        name=name or path.stem,
        path=str(path),
        sha256=hashlib.sha256(blob).hexdigest(),
        obs_dim=obs_dim,
        act_dim=act_dim,
        limit=limit,
        session=session,
        input_name=inp.name,
        output_name=out.name,
        input_shape=(obs_dim,) if len(inp.shape) == 1 else (1, obs_dim),
    )
    try:
        policy(np.zeros(obs_dim, dtype=np.float32))
    except SubmissionError:
        raise
    except Exception as exc:
        raise SubmissionError(f"{path.name} fails on a {obs_dim}-number observation: {exc}") from exc
    return policy


def load_high_policy(path, name=None):
    """A high-level policy.onnx: 16 race observations -> 3 command actions in [-1, 1]."""
    return load_onnx_policy(path, HIGH_OBS, HIGH_ACT, HIGH_LIMIT, name=name)


def load_low_policy(path, name=None):
    """A low-level policy.onnx: 61 robot observations -> 14 joint offsets (rad), clipped to +-12."""
    return load_onnx_policy(path, LOW_OBS, LOW_ACT, LOW_LIMIT, name=name)


def read_team(folder):
    """Parse and validate team.json in a submission folder."""
    path = Path(folder) / "team.json"
    try:
        team = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SubmissionError(f"{path} is missing") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise SubmissionError(f"{path} is not valid JSON: {exc}") from exc
    missing = [k for k in REQUIRED_TEAM_KEYS if k not in team]
    if missing:
        raise SubmissionError(f"team.json lacks {', '.join(missing)}")
    if not GROUP_ID_RE.match(str(team["group"])):
        raise SubmissionError("group must be 1-16 characters of letters, digits, '-' or '_'")
    if not TEAM_NAME_RE.match(str(team["team"])):
        raise SubmissionError("team must be 1-24 characters of letters, digits, space, '.', '-' or '_'")
    if not isinstance(team["members"], list) or not team["members"]:
        raise SubmissionError("members must be a non-empty list")
    return team


def load_submission(folder):
    """Load one submission folder -> (high OnnxPolicy, low OnnxPolicy, team dict). Raises SubmissionError."""
    folder = Path(folder)
    team = read_team(folder)
    high = load_high_policy(folder / "high.onnx", name=str(team["team"]))
    low = load_low_policy(folder / "low.onnx", name=str(team["team"]))
    for key, pol in (("high_sha256", high), ("low_sha256", low)):
        if str(team[key]).lower() != pol.sha256:
            raise SubmissionError(f"{key} in team.json does not match {Path(pol.path).name} "
                                  f"({team[key]} vs {pol.sha256}); re-run export_submission.py")
    return high, low, team


def submission_sha256(high, low):
    """One fingerprint for the pair (used for receipts and seeds)."""
    return hashlib.sha256(f"{high.sha256}:{low.sha256}".encode()).hexdigest()
