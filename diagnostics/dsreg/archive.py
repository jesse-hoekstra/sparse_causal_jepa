"""Read the frozen GELU Experiment 1 artifacts, verifying the original manifest."""

import hashlib
import io
import json
import shlex
import subprocess
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from diagnostics.masked_mlp_learned import run
from scjepa.data.datasets import canonical_fingerprint
from scjepa.models.encoders import FramewiseEncoder

TEST = Path("diagnostics/masked-mlp-gelu-350k-20261102/test-confirmation-20261102")
PROTOCOL_SHA256 = "a2cd49f0307fd393675b47fc6a47843efeeaf728ef8cdbb249b07bb384161062"


def _relative(path: str) -> Path:
    return Path(path.split("/outputs/", 1)[1])


def _check(data: bytes, expected: str, path: Path) -> None:
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Archived digest mismatch for {path}")


class Archive:
    """Use local JSON metadata and local or streamed, read-only tensor artifacts."""

    def __init__(
        self, root: Path, ssh: str | None, socket: Path | None, *, test_dir: Path | None = None
    ) -> None:
        """Validate the protocol and both parent links for each seed."""
        self.root = root
        self.ssh = ssh
        self.socket = socket
        if test_dir is not None and ssh:
            raise ValueError("Use --test-dir with locally accessible experiment files")
        self.archived = test_dir is None
        self.reports = root / TEST if test_dir is None else test_dir
        path = self.reports / "protocol.json"
        raw = path.read_bytes()
        if self.archived:
            _check(raw, PROTOCOL_SHA256, path)
        self.protocol = json.loads(raw)
        fingerprint = canonical_fingerprint(
            {k: v for k, v in self.protocol.items() if k != "identity"}
        )
        if self.protocol["split"] != "test" or fingerprint != self.protocol["identity"]:
            raise ValueError("Expected an unmodified frozen test protocol")
        self.data = self._path(self.protocol["data_dir"])
        self.remote_root = Path(self.protocol["data_dir"]).parents[1]
        path = root / self.data / "completion.json"
        raw = path.read_bytes()
        _check(raw, self.protocol["cache_completion_sha256"], path)
        self.hashes = json.loads(raw)["hashes"]
        self.sources = {(r["seed"], r["arm"]): r for r in self.protocol["runs"]}
        for seed in range(5):
            dense = self.sources[seed, "dense"]["checkpoint_sha256"]
            for arm in ("baseline", "full"):
                directory = self._path(self.sources[seed, arm]["directory"])
                config = json.loads((root / directory / "config.json").read_bytes())
                if config["dense_endpoint"]["checkpoint_sha256"] != dense:
                    raise ValueError(f"Different initialization for {seed}/{arm}")

    def _path(self, path: str) -> Path:
        # Public frozen_test protocols already store absolute checkpoint and data paths.
        return _relative(path) if self.archived else Path(path)

    def _load(self, path: Path, expected: str, *, weights_only: bool = True) -> dict[str, Any]:
        if self.ssh:
            command = ["ssh", "-o", "BatchMode=yes"]
            if self.socket:
                command.extend(["-S", str(self.socket)])
            remote = shlex.join(["cat", "--", str(self.remote_root / path)])
            data = subprocess.check_output([*command, "--", self.ssh, remote])
        else:
            data = (self.root / path).read_bytes()
        _check(data, expected, path)
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=weights_only)

    def _cache(self, name: str) -> dict[str, Any]:
        return self._load(self.data / name, self.hashes[name])

    def observations(self, split: str) -> Tensor:
        """Use only raw x from the existing data generator's frozen cache."""
        return self._cache(f"{split}.pt")["tensors"]["observations"]

    def references(self, split: str, x: Tensor) -> dict[str, Tensor]:
        """Construct both references for evaluation and verify the row convention."""
        z = self._cache(f"{split}_states.pt")["states"].double()
        w = self._cache("observation_map.pt")["matrix"].double()
        mixed = z @ w.T
        torch.testing.assert_close((mixed + 0.1 * mixed**3).float(), x)
        return {"z": z.reshape(-1, 6), "Wz": mixed.reshape(-1, 6)}

    def encoder(self, seed: int, arm: run.Condition) -> FramewiseEncoder:
        """Load the exact saved endpoint via the original control model factory."""
        source = self.sources[seed, arm]
        path = self._path(source["directory"]) / "last.pt"
        payload = self._load(path, source["checkpoint_sha256"], weights_only=False)
        model = run.build_control(arm, seed, predictor_activation=run.endpoint_activation(source))
        model.load_state_dict(payload["model"], strict=True)
        return model.online_encoder.eval().requires_grad_(False)

    def check_scores(self, seed: int, arm: str, mcc: float, r2: float) -> None:
        """Check the CPU inference path against the original per-seed evaluation."""
        report = self.reports / f"seed{seed}" / arm / "report.json"
        saved = json.loads(report.read_bytes())
        if saved["split"] != "test" or saved["protocol_identity"] != self.protocol["identity"]:
            raise ValueError(f"Report does not match the test protocol: {report}")
        metrics = saved["metrics"]
        for key, score in (("state_mcc", mcc), ("online_state_probe/r2", r2)):
            if abs(score - metrics[key]) > 1e-5:
                raise ValueError(
                    f"{seed}/{arm} {key} differs from archive: {score} vs {metrics[key]}"
                )
