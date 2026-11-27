"""The shipped low-level policies as PyTorch modules (to fine-tune them with RL).

384.195 Robot Learning, Tournament 1.

base_walker.onnx (and the MicroDuck walkers in general) use one architecture: an observation
normaliser followed by an MLP 61 -> 512 -> 256 -> 128 -> 14 with ELU activations.
`WalkerMLP.from_onnx` copies their weights exactly, so you can start PPO (or any
algorithm) from a gait that already walks, instead of from scratch.

    net = WalkerMLP.from_onnx("checkpoints/base_walker.onnx")
    action = net(torch.as_tensor(obs61).unsqueeze(0))        # (1, 14) joint offsets
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class WalkerMLP(nn.Module):
    """obs (B, 61) -> action (B, 14): (obs - mean) / std, then 512-256-128 ELU MLP."""

    def __init__(self, obs_dim=61, act_dim=14, hidden=(512, 256, 128)):
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(1, obs_dim))
        self.register_buffer("obs_std", torch.ones(1, obs_dim))
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        layers.append(nn.Linear(d, act_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, obs):
        return self.mlp((obs - self.obs_mean) / self.obs_std)

    @classmethod
    def from_onnx(cls, path):
        """Exact copy of a shipped low-level ONNX policy (normaliser + 4 Gemm layers)."""
        import onnx
        from onnx import numpy_helper

        model = onnx.load(str(path))
        init = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
        nodes = list(model.graph.node)
        ops = [n.op_type for n in nodes]
        if ops[:2] != ["Sub", "Div"] or ops.count("Gemm") != 4:
            raise ValueError(f"{path}: not a normaliser + 4-layer MLP walker ({ops})")
        net = cls(obs_dim=init[nodes[0].input[1]].shape[-1])
        with torch.no_grad():
            net.obs_mean.copy_(torch.as_tensor(np.array(init[nodes[0].input[1]])))
            net.obs_std.copy_(torch.as_tensor(np.array(init[nodes[1].input[1]])))
            linears = [m for m in net.mlp if isinstance(m, nn.Linear)]
            for lin, node in zip(linears, (n for n in nodes if n.op_type == "Gemm")):
                attrs = {a.name: a.i for a in node.attribute}
                w = init[node.input[1]]
                lin.weight.copy_(torch.as_tensor(np.array(w if attrs.get("transB", 0) else w.T)))
                lin.bias.copy_(torch.as_tensor(np.array(init[node.input[2]])))
        return net


def check_copy(onnx_path, n=256, atol=1e-4):
    """Max |ONNX - PyTorch| over random observations (should be ~1e-6)."""
    import onnxruntime as ort

    net = WalkerMLP.from_onnx(onnx_path).eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    obs = np.random.default_rng(0).normal(size=(n, 61)).astype(np.float32)
    ref = np.concatenate([sess.run(None, {name: o[None]})[0] for o in obs])
    with torch.no_grad():
        got = net(torch.as_tensor(obs)).numpy()
    err = float(np.abs(ref - got).max())
    if err > atol:
        raise AssertionError(f"PyTorch copy of {Path(onnx_path).name} differs by {err:.2e}")
    return err
