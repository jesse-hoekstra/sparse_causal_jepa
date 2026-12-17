"""In-memory analysis using existing frozen encoder caches on an SSH training host."""

import argparse
import hashlib
import io
import json
import shlex
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from diagnostics.dsreg import vision
from diagnostics.dsreg.fit import DEFAULT, Transform, fit
from diagnostics.vision_dimer import analysis, data, train

RGB = Path("data/vision-dimer-rgb-v1")
RUNS = Path("diagnostics/vision-dimer-rgb-v1-s05all")


class Stream:
    """Stream hash-checked tensors without storing checkpoints on disk."""

    def __init__(self, args: argparse.Namespace) -> None:
        """Read the frozen metadata from the local mirror."""
        self.ssh = ["ssh", "-o", "BatchMode=yes", "-S", str(args.socket), "--", args.host]
        self.root = args.artifacts
        self.cache = args.cache
        self.cache_wait: int = args.cache_wait
        self.local = Path("outputs") / RUNS
        self.cfg = data.load_config(Path("outputs") / RGB)
        path = Path("outputs") / RGB / "manifest.json"
        if data.sha256(path) != vision.MANIFEST:
            raise ValueError("Unexpected vision split manifest")
        self.splits = json.loads(path.read_text())["splits"]
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    def read(self, *cmd: str) -> bytes:
        """Run a read-only command over SSH."""
        return subprocess.check_output([*self.ssh, shlex.join(cmd)])

    def load(self, path: Path, digest: str, *, checkpoint: bool = False) -> dict[str, Any]:
        """Validate the archived tensor file before loading."""
        raw = self.read("cat", "--", str(path))
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Wrong digest for {path}")
        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=not checkpoint)

    def inputs(self, split: str) -> dict[str, Tensor]:
        """Read the original trajectories for rendering."""
        return self.load(self.root / RGB / f"{split}.pt", self.splits[split]["sha256"])

    def encoders(self, *, full_only: bool = False) -> tuple[vision.Encoders, dict[str, str]]:
        """Verify that each archived joint encoder is identical to the dense encoder."""
        models: vision.Encoders = {}
        hashes: dict[str, str] = {}
        for seed in vision.SEEDS:
            for arm in ("full",) if full_only else vision.ARMS:
                report = self.local / "final-evaluation-test" / f"test-seed{seed}-{arm}.json"
                digest = json.loads(report.read_text())["checkpoint_sha256"]
                path = analysis.endpoint(self.root / RUNS, seed, arm)
                payload = self.load(path, digest, checkpoint=True)
                if arm != "dense" and Path(payload["config"]["parent"]) != analysis.endpoint(
                    self.root / RUNS, seed, "dense"
                ):
                    raise ValueError("Wrong dense parent")
                model = train.model_from_checkpoint(payload, phase=arm)
                if arm == "dense":
                    joint = path.parents[1] / "joint" / "final.pt"
                    sha = self.read("sha256sum", str(joint)).decode().split()[0]
                    old = train.model_from_checkpoint(self.load(joint, sha, checkpoint=True))
                    for k, v in model.online_encoder.state_dict().items():
                        torch.testing.assert_close(
                            v, old.online_encoder.state_dict()[k], rtol=0, atol=0
                        )
                    hashes[f"{seed}/joint"] = sha
                models[seed, arm] = (
                    model.online_encoder.eval().requires_grad_(False).to(self.device)
                )
                hashes[f"{seed}/{arm}"] = digest
            print(f"Verified checkpoints for seed {seed}", flush=True)
        return models, hashes

    def codes(self, seed: int, arm: str, hashes: dict[str, str]) -> Tensor:
        """Extract the online TRAIN storage from the FrozenCache archive with CRC checking."""
        if arm == "dense":
            directory = self.root / RUNS / f"seed{seed}/joint"
            prefix = hashes[f"{seed}/joint"][:16]
        else:
            directory = self.cache / f"{arm}-{seed}"
            prefix = hashes[f"{seed}/{arm}"][:16]
        # FrozenCache atomically renames the completed file. Never read a .tmp file.
        deadline = time.monotonic() + self.cache_wait
        while True:
            files = self.read(
                "find", str(directory), "-maxdepth", "1", "-name", f"frozen-cache-{prefix}-*.pt"
            )
            paths = files.decode().splitlines()
            if paths or time.monotonic() >= deadline:
                break
            time.sleep(15)
        if len(paths) != 1:
            raise ValueError(f"Need exactly one cache for {directory}")
        raw = bytearray(self.read("unzip", "-p", paths[0], "*/data/0"))
        return torch.frombuffer(raw, dtype=torch.float32).reshape(
            self.cfg.train_groups * self.cfg.views * self.cfg.episode_frames, 8
        )


class Observations:
    """Render the original RGB views only for queried frame indices."""

    def __init__(self, source: Stream) -> None:
        """Keep simulator internals inside the image provider."""
        self.renderer = source.cfg.renderer
        self._frames = source.inputs("train")["states"].float().reshape(-1, 8)

    def frames(self, indices: Tensor) -> Tensor:
        """Render the same frames as RenderedInputs.episodes."""
        return self.renderer(self._frames[indices])

    def __call__(self, indices: Tensor) -> Tensor:
        """Return the fixed 4 by 4 average-pooled RGB features."""
        pixels = self.frames(indices.flatten())
        return F.avg_pool2d(pixels, vision.POOL).reshape(*indices.shape, -1)


def fit_stream(stream: Stream, output: Path, *, full_only: bool = False) -> None:
    """Fit the requested maps from verified train encodings and original images."""
    output.mkdir(parents=True, exist_ok=False)
    models, hashes = stream.encoders(full_only=full_only)
    arms = ("full",) if full_only else ("dense", "baseline")
    protocol = dict(
        fit_arms=arms,
        scored_split="test",
        checkpoints=hashes,
        manifest=vision.MANIFEST,
        settings=asdict(DEFAULT),
        pool=vision.POOL,
        torch=str(torch.__version__),
    )
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    obs = Observations(stream)
    for arm in arms:
        for seed in vision.SEEDS:
            print(f"Loading {arm} {seed}", flush=True)
            values = stream.codes(seed, arm, hashes)
            idx = torch.linspace(0, len(values) - 1, 512).long()
            images = obs.frames(idx).to(stream.device)
            check = models[seed, arm](images).cpu()
            rmse = float((values[idx] - check).square().mean().sqrt())
            if not rmse < 0.005:
                raise ValueError(f"Cache check failed, RMSE {rmse}")
            t = fit(values, obs, seed=seed)
            fitted = {
                k: v.numpy().tolist() if isinstance(v, Tensor) else v for k, v in asdict(t).items()
            }
            fitted["cache_rmse"] = rmse
            (output / f"transform-{arm}-{seed}.json").write_text(json.dumps(fitted, indent=2))
            print(
                f"{arm} {seed} cache RMSE {rmse:.6f} loss {t.unrotated_loss:.4f}"
                f" -> {t.best_losses.min():.4f}",
                flush=True,
            )


@torch.no_grad()
def evaluation_split(
    stream: Stream, models: vision.Encoders, split: str
) -> tuple[dict[tuple[int, str], Tensor], dict[str, Tensor]]:
    """Encode only the first evaluation window per trajectory, as in rendered_batches."""
    if split not in ("calibration", "test"):
        raise ValueError("Expected an evaluation split")
    z = stream.inputs(split)["states"][:, :, : stream.cfg.frames].reshape(-1, 8).double()
    refs = analysis.true_charts(z, stream.cfg.renderer)
    outputs = {key: torch.empty_like(z) for key in models}
    for start in range(0, len(z), 512):
        batch = slice(start, start + 512)
        rgb = stream.cfg.renderer(z[batch].float()).to(stream.device)
        for key, encoder in models.items():
            outputs[key][batch] = encoder(rgb).cpu()
    print(f"Encoded {len(z)} {split} frames per model", flush=True)
    return outputs, refs


def read_transform(path: Path) -> Transform:
    """Reload an already-frozen affine transform without losing precision."""
    record = json.loads(path.read_text())
    return Transform(
        mean=torch.tensor(record["mean"], dtype=torch.double),
        whitener=torch.tensor(record["whitener"], dtype=torch.double),
        rotation=torch.tensor(record["rotation"], dtype=torch.double),
        anchors=torch.tensor(record["anchors"]),
        unrotated_loss=record["unrotated_loss"],
        best_losses=torch.tensor(record["best_losses"], dtype=torch.double),
    )


def evaluate_stream(stream: Stream, output: Path) -> None:
    """Score the saved transforms once against all three coordinate systems."""
    if (output / "results.json").exists():
        raise FileExistsError(output / "results.json")
    protocol = json.loads((output / "protocol.json").read_text())
    arms = tuple(protocol.get("fit_arms", ("dense", "baseline")))
    transforms = {
        (seed, arm): read_transform(output / f"transform-{arm}-{seed}.json")
        for seed in vision.SEEDS
        for arm in arms
    }
    models, hashes = stream.encoders(full_only=arms == ("full",))
    if hashes != protocol["checkpoints"] or protocol["manifest"] != vision.MANIFEST:
        raise ValueError("Different evaluation artifacts")
    cal, cal_refs = evaluation_split(stream, models, "calibration")
    test, test_refs = evaluation_split(stream, models, "test")
    vision.evaluate(
        stream.local / "final-evaluation-test", output, transforms, cal, cal_refs, test, test_refs
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument(
        "--evaluate", action="store_true", help="Evaluate the arms in the saved protocol"
    )
    stage.add_argument(
        "--full-only", action="store_true", help="Fit DSReg on the Full endpoints alone"
    )
    parser.add_argument(
        "--cache-wait", type=int, default=0, help="Seconds to wait for each in-progress cache"
    )
    parser.add_argument("--host", required=True)
    for arg in ("socket", "artifacts", "cache", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.evaluate:
        evaluate_stream(Stream(args), args.output)
    else:
        fit_stream(Stream(args), args.output, full_only=args.full_only)
