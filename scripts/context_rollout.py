"""Measure own-context replay and reproduce the reported sibling-code forecast on test."""

import argparse
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor

from diagnostics.masked_mlp_learned import run
from diagnostics.shared.io import read_json, sha
from diagnostics.vision_dimer import analysis, data, train
from scjepa.experiments.storage import write_json
from scjepa.models.model import SCJEPA, ModelOutput

ARMS: tuple[run.Condition, ...] = ("dense", "baseline", "full")


@torch.inference_mode()
def measure(
    model: SCJEPA, batches: Iterable[dict[str, Tensor]], *, variance_correction: int
) -> dict[str, Any]:
    """Score all predicted frames, pooling coordinates and time before taking the NMSE ratio."""
    model.eval()
    lag, context = model.predictor.history_len, model.context_len
    errors: dict[str, list[Tensor]] = {"context": [], "forecast": []}
    targets: dict[str, list[Tensor]] = {"context": [], "forecast": []}
    groups = episodes = 0
    for batch in batches:
        x, a = batch["observations"], batch["actions"]
        groups += x.shape[0]
        episodes += x.shape[0] * x.shape[1]
        out = cast(ModelOutput, model(x, a))
        # Grouped forward returns the unshifted codes even though its forecast uses a sibling.
        own_code = out.parameters.flatten(0, 1)
        history = out.online_states.flatten(0, 1)[:, :lag]
        replay = model.rollout(history, own_code, context - lag, a.flatten(0, 1)[:, : context - 1])
        truth = model.target_encoder.encode_sequence(x.flatten(0, 1)[:, lag:context])
        for key, prediction, target in (
            ("context", replay, truth),
            ("forecast", out.predictions.flatten(0, 1), out.targets.flatten(0, 1)),
        ):
            if prediction.shape != target.shape:
                raise ValueError(f"{key} prediction shape differs from target")
            target = target.double()
            errors[key].append((prediction.double() - target).square().sum((0, 2)).cpu())
            targets[key].append(target.flatten(0, 1).cpu())

    result: dict[str, Any] = {
        "groups": groups,
        "episodes": episodes,
        "context_frames": context,
        "initial_frames": lag,
        "variance_correction": variance_correction,
    }
    for key in targets:
        y = torch.cat(targets[key])
        variance = float(y.var(0, correction=variance_correction).mean())
        squared_error = torch.stack(errors[key]).sum(0)
        mse = float(squared_error.sum()) / y.numel()
        if not math.isfinite(mse) or not math.isfinite(variance) or variance <= 0:
            raise ValueError(f"Invalid {key} error or target variance")
        result[key] = {
            "mse": mse,
            "target_variance": variance,
            "nmse": mse / variance,
            "steps": len(squared_error),
        }
    return result


def evaluate(artifacts: Path, dataset: str, device: torch.device, output: Path) -> None:
    """Score the fifteen fixed endpoints of one archived experiment and check every forecast."""
    rgb = dataset == "rgb"
    data_dir = artifacts / "data" / ("vision-dimer-rgb-v1" if rgb else "masked-mlp-gelu-20261101")
    diag = artifacts / "diagnostics"
    rgb_root = diag / "vision-dimer-rgb-v1-s05all"
    synth_eval = diag / "masked-mlp-gelu-350k-20261102/test-confirmation-20261102"
    test_file = data_dir / "test.pt"
    test_hash = sha(test_file)
    if rgb:
        archive = rgb_root / "final-evaluation-test"
        expected_hash = read_json(archive / "data-manifest-with-test.json")["splits"]["test"][
            "sha256"
        ]
    else:
        expected_hash = read_json(synth_eval / "protocol.json")["test_inputs_sha256"]
    if test_hash != expected_hash:
        raise ValueError(f"Archived test hash differs for {test_file}")

    rgb_inputs = data.RenderedInputs(data_dir, "test", device) if rgb else None
    synthetic: dict[str, Tensor] = (
        {} if rgb else torch.load(test_file, weights_only=True)["tensors"]
    )
    rows: list[dict[str, Any]] = []
    for seed in range(5):
        for arm in ARMS:
            if rgb_inputs is not None:
                report = read_json(
                    rgb_root / "final-evaluation-test" / f"test-seed{seed}-{arm}.json"
                )
                checkpoint = analysis.endpoint(rgb_root, seed, arm)
                expected = report["checkpoint_sha256"]
                reference = report["nmse"]
            else:
                report = read_json(synth_eval / f"seed{seed}" / arm / "report.json")
                source = report["source"]
                # Archive paths are absolute on the training host. Rebase them to this copy.
                directory = Path(source["directory"])
                checkpoint = (
                    artifacts
                    / directory.relative_to(
                        next(p for p in directory.parents if p.name == "outputs")
                    )
                    / "last.pt"
                )
                expected = source["checkpoint_sha256"]
                reference = report["metrics"]["normalized_prediction_mse"]
            if sha(checkpoint) != expected:
                raise ValueError(f"Archived checkpoint hash differs for {checkpoint}")

            if rgb_inputs is not None:
                model = analysis.load_model(checkpoint, device)[0]
                batches = train.rendered_batches(rgb_inputs)
            else:
                model = run.build_control(arm, seed, predictor_activation="gelu").to(device)
                model.load_state_dict(
                    torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
                )
                size = int(report["source"]["batch_size"])
                batches = (
                    {
                        name: synthetic[name][start : start + size].to(device)
                        for name in ("observations", "actions")
                    }
                    for start in range(0, len(synthetic["observations"]), size)
                )
            metrics = measure(model, batches, variance_correction=int(rgb))
            if (metrics["groups"], metrics["episodes"], metrics["forecast"]["steps"]) != (
                512,
                5120,
                2,
            ):
                raise ValueError(f"Unexpected test cohort or forecast horizon for {checkpoint}")
            if not math.isclose(metrics["forecast"]["nmse"], reference, rel_tol=1e-5, abs_tol=1e-8):
                raise ValueError(
                    f"Forecast did not reproduce for {checkpoint}: {metrics} vs {reference}"
                )
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "checkpoint": str(checkpoint.relative_to(artifacts)),
                    "checkpoint_sha256": expected,
                    "archived_forecast_nmse": reference,
                    **metrics,
                }
            )
            print(
                dataset,
                seed,
                arm,
                metrics["context"]["nmse"],
                metrics["forecast"]["nmse"],
                flush=True,
            )
    write_json(
        output, {"dataset": dataset, "split": "test", "test_sha256": test_hash, "runs": rows}
    )


def main() -> None:
    """Evaluate all reported models on the archived test cohort for one dataset."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=("synthetic", "rgb"))
    cli.add_argument("--artifacts", type=Path, default=Path("outputs"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    # The published RGB test forecasts used cuDNN TF32 convolutions.
    torch.backends.cudnn.allow_tf32 = args.dataset == "rgb"
    evaluate(args.artifacts, args.dataset, torch.device(args.device), args.output)


if __name__ == "__main__":
    main()
