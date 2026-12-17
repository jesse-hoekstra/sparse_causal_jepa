"""Post-hoc DSReg on the five RGB dimer seeds, with fixed pooled-pixel features."""

import argparse
import json
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from diagnostics.dsreg.fit import DEFAULT, Transform, fit
from diagnostics.dsreg.run import ARMS, SEEDS
from diagnostics.vision_dimer import analysis, data, dgp, train
from diagnostics.vision_dimer.evaluate import (
    _fit_predict,  # pyright: ignore[reportPrivateUsage]
    _standardize,  # pyright: ignore[reportPrivateUsage]
)
from scjepa.eval.recovery import fit_coordinate_match, mean_correlation_coefficient, pearson_matrix
from scjepa.eval.state_probes import state_probe_metrics
from scjepa.models.encoders import FramewiseEncoder

TARGETS = ("medium", "camera", "pixel")
METRICS = ("mcc_medium", "mcc_camera", "mcc_pixel", "r2_medium")
MANIFEST = "1a1440f6cfefa1603e1225e6a46a88e60c3db216de0090f6696d5f564aad054a"
POOL = 4
type Encoders = dict[tuple[int, str], FramewiseEncoder]


def load_encoders(
    root: Path, device: torch.device, reports: Path, *, full_only: bool = False
) -> tuple[Encoders, dict[str, str]]:
    """Verify and freeze the online state encoder of every archived endpoint."""
    encoders: Encoders = {}
    hashes: dict[str, str] = {}
    for seed in SEEDS:
        for arm in ("full",) if full_only else ARMS:
            path = analysis.endpoint(root, seed, arm)
            report = reports / f"test-seed{seed}-{arm}.json"
            digest = data.sha256(path)
            if digest != json.loads(report.read_text())["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed: {path}")
            model, stage, payload = analysis.load_model(path, device)
            expected = "adapt" if arm == "dense" else arm
            if stage != expected or payload["meta"]["seed"] != seed:
                raise ValueError(f"Wrong seed or stage for {path}")
            parent = analysis.endpoint(root, seed, "dense")
            if arm != "dense" and Path(payload["config"]["parent"]) != parent:
                raise ValueError(f"Wrong dense parent for {path}")
            encoders[seed, arm] = model.online_encoder.eval().requires_grad_(False)
            hashes[f"{seed}/{arm}"] = digest
    return encoders, hashes


@torch.no_grad()
def training_inputs(
    source: data.RenderedInputs, encoders: Encoders, *, full_only: bool = False
) -> tuple[Tensor, dict[tuple[int, str], Tensor]]:
    """Render each training episode once, retaining only pooled RGB and frozen codes."""
    n = len(source) * source.views * source.episode_frames
    features = torch.empty(n, 3 * (source.renderer.size // POOL) ** 2)
    fit_arms = ("full",) if full_only else ("dense", "baseline")
    codes = {key: torch.empty(n, dgp.STATE_DIM) for key in encoders if key[1] in fit_arms}
    offset = 0
    for start in range(0, len(source), 4):
        indices = torch.arange(start, min(start + 4, len(source)))
        frames = source.episodes(indices)["observations"].flatten(0, 2)
        batch = slice(offset, offset + len(frames))
        features[batch] = F.avg_pool2d(frames, POOL).flatten(1)
        for key in codes:
            codes[key][batch] = encoders[key](frames)
        offset += len(frames)
        if offset % 204800 == 0:
            print(f"Encoded {offset}/{n} RGB frames for {len(codes)} fits", flush=True)
    return features, codes


def fit_all(
    source: data.RenderedInputs,
    encoders: Encoders,
    output: Path,
    device: torch.device,
    *,
    full_only: bool = False,
) -> dict[tuple[int, str], Transform]:
    """Fit the requested arms before accessing evaluation labels."""
    features, codes = training_inputs(source, encoders, full_only=full_only)
    transforms: dict[tuple[int, str], Transform] = {}
    for (seed, arm), values in codes.items():
        t = fit(values, features, seed=seed, device=device)
        transforms[seed, arm] = t
        record = {
            k: v.numpy().tolist() if isinstance(v, Tensor) else v for k, v in asdict(t).items()
        }
        (output / f"transform-{arm}-{seed}.json").write_text(json.dumps(record, indent=2))
        print(f"{seed} {arm} loss {t.unrotated_loss:.4f} -> {t.best_losses.min():.4f}", flush=True)
    return transforms


@torch.no_grad()
def evaluation_inputs(
    directory: Path, split: str, encoders: Encoders, device: torch.device
) -> tuple[dict[tuple[int, str], Tensor], dict[str, Tensor]]:
    """Encode the original first 12 frames of each evaluation trajectory."""
    source = data.RenderedInputs(directory, split, device)
    codes: dict[tuple[int, str], list[Tensor]] = {key: [] for key in encoders}
    for batch in train.rendered_batches(source):
        x = batch["observations"].flatten(0, 1)
        for key, encoder in encoders.items():
            codes[key].append(encoder.encode_sequence(x).reshape(-1, dgp.STATE_DIM).double().cpu())
    states = (
        data.load_labels(directory, split)["states"][:, :, : source.frames]
        .reshape(-1, dgp.STATE_DIM)
        .double()
    )
    refs = analysis.true_charts(states, source.renderer)
    return {key: torch.cat(parts) for key, parts in codes.items()}, refs


def score(
    cal: Tensor, test: Tensor, cal_refs: dict[str, Tensor], test_refs: dict[str, Tensor]
) -> dict[str, Any]:
    """Use the dimer calibration match and calibrated linear state probe."""
    row: dict[str, Any] = {}
    for name in TARGETS:
        match = fit_coordinate_match(cal, cal_refs[name], method="pearson")
        truth = test_refs[name]
        row[f"mcc_{name}"] = mean_correlation_coefficient(match, test, truth)
        row[f"columns_{name}"] = list(match.columns)
        row[f"corr_{name}"] = pearson_matrix(test, truth)[:, list(match.columns)].numpy().tolist()
    cx, tx = _standardize(cal, test)
    cz, tz = _standardize(cal_refs["medium"], test_refs["medium"])
    row["r2_medium"] = state_probe_metrics(_fit_predict(cx, cz, tx, "linear"), tz)["r2"]
    return row


def experiment(
    artifacts: Path,
    output: Path,
    device: torch.device,
    *,
    archived: bool = False,
    full_only: bool = False,
) -> None:
    """Load a completed public dimer experiment or the original archived run."""
    if archived:
        root = artifacts / "diagnostics/vision-dimer-rgb-v1-s05all"
        directory = artifacts / "data/vision-dimer-rgb-v1"
        reports = root / "final-evaluation-test"
        expected = MANIFEST
    else:
        root = artifacts / "runs"
        directory = artifacts / "data"
        reports = artifacts / "evaluation"
        expected = data.sha256(reports / "data-manifest-with-test.json")
    if data.sha256(directory / "manifest.json") != expected:
        raise ValueError("Unexpected data manifest")
    output.mkdir(parents=True, exist_ok=False)
    encoders, hashes = load_encoders(root, device, reports, full_only=full_only)
    protocol = dict(
        checkpoints=hashes,
        manifest=expected,
        fit_arms=["full"] if full_only else ["dense", "baseline"],
        scored_split="test",
        settings=asdict(DEFAULT),
        pool=POOL,
        torch=str(torch.__version__),
    )
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(f"Verified {len(encoders)} checkpoints", flush=True)
    transforms = fit_all(
        data.RenderedInputs(directory, "train", device),
        encoders,
        output,
        device,
        full_only=full_only,
    )
    print("All transforms frozen. Scoring evaluation splits.", flush=True)
    cal, cal_refs = evaluation_inputs(directory, "calibration", encoders, device)
    test, test_refs = evaluation_inputs(directory, "test", encoders, device)
    evaluate(reports, output, transforms, cal, cal_refs, test, test_refs)


def evaluate(
    reports: Path,
    output: Path,
    transforms: dict[tuple[int, str], Transform],
    cal: dict[tuple[int, str], Tensor],
    cal_refs: dict[str, Tensor],
    test: dict[tuple[int, str], Tensor],
    test_refs: dict[str, Tensor],
) -> None:
    """Verify all endpoints and score their frozen transforms."""
    rows: list[dict[str, Any]] = []
    for key in cal:
        seed, arm = key
        x, y = cal[key], test[key]
        row = score(x, y, cal_refs, test_refs)
        path = reports / f"test-seed{seed}-{arm}.json"
        saved = json.loads(path.read_text())
        if (
            saved["scored_split"] != "test"
            or row["columns_medium"] != saved["assignment"]
            or abs(row["mcc_medium"] - saved["mcc"]) > 1e-5
            or abs(row["r2_medium"] - statistics.mean(saved["state_r2_linear"])) > 1e-5
        ):
            raise ValueError(f"Archived scores failed to reproduce for {key}")
        rows.append(dict(seed=seed, arm=arm, **row))
        if key in transforms:
            t = transforms[key]
            for name, fn in (("whitened", t.whiten), ("dsreg", t.apply)):
                rows.append(
                    dict(seed=seed, arm=f"{arm}_{name}", **score(fn(x), fn(y), cal_refs, test_refs))
                )
    summary: dict[str, Any] = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        if sorted(r["seed"] for r in rows if r["arm"] == arm) != list(SEEDS):
            raise ValueError(f"Incomplete seed set for {arm}")
        summary[arm] = {}
        for metric in METRICS:
            values = [r[metric] for r in rows if r["arm"] == arm]
            summary[arm][metric] = dict(mean=statistics.mean(values), sd=statistics.stdev(values))
    reference = score(cal_refs["camera"], test_refs["camera"], cal_refs, test_refs)
    results = dict(rows=rows, summary=summary, camera_reference=reference)
    (output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument("--artifacts", type=Path, help="Original archive root")
    location.add_argument("--experiment-dir", type=Path, help="Parent of data, runs and evaluation")
    parser.add_argument(
        "--full-only", action="store_true", help="Compare Full with whitening and DSReg on Full"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    experiment(
        (args.artifacts or args.experiment_dir).resolve(),
        args.output,
        torch.device("cuda"),
        archived=args.artifacts is not None,
        full_only=args.full_only,
    )
