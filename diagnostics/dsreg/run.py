"""Five-seed, post-hoc Experiment 1 comparison. No neural training."""

import argparse
import json
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from diagnostics.dsreg.archive import Archive
from diagnostics.dsreg.fit import Settings, Transform, fit
from diagnostics.masked_mlp_learned.run import Condition
from scjepa.eval.recovery import (
    fit_coordinate_match,
    mean_correlation_coefficient,
    pearson_matrix,
)
from scjepa.eval.state_probes import fit_state_probe, state_probe_metrics
from scjepa.models.encoders import FramewiseEncoder

ARMS: tuple[Condition, ...] = ("dense", "baseline", "full")
MODELS = {
    "dense": "Dense",
    "dense_dsreg": "Dense + DSReg",
    "baseline": "Baseline",
    "baseline_dsreg": "Baseline + DSReg",
    "full": "Full SC-JEPA",
}
CONTROLS = {"dense_whitened": "Dense whitened", "baseline_whitened": "Baseline whitened"}
METRICS = ("mcc_z", "mcc_Wz", "r2_z", "mcc_Wz_minus_z")
SEEDS = range(5)


@torch.no_grad()
def encode(encoder: FramewiseEncoder, observations: Tensor) -> Tensor:
    """Encode each frame independently, using the original 16-group batches."""
    return torch.cat(
        [
            encoder.encode_sequence(observations[start : start + 16].flatten(0, 1)).reshape(-1, 6)
            for start in range(0, len(observations), 16)
        ]
    )


def score(cal: Tensor, test: Tensor, refs: dict[str, dict[str, Tensor]]) -> dict[str, Any]:
    """Use separate calibration assignments for each target and one dense ridge probe."""
    row: dict[str, Any] = {}
    for target in ("z", "Wz"):
        match = fit_coordinate_match(cal, refs["calibration"][target], method="pearson")
        truth = refs["test"][target]
        row[f"mcc_{target}"] = mean_correlation_coefficient(match, test, truth)
        row[f"columns_{target}"] = list(match.columns)
        row[f"corr_{target}"] = pearson_matrix(test, truth)[:, list(match.columns)].numpy().tolist()
    probe = fit_state_probe(cal, refs["calibration"]["z"], ridge=1e-3)
    row["r2_z"] = state_probe_metrics(probe.predict(test), refs["test"]["z"])["r2"]
    row["mcc_Wz_minus_z"] = row["mcc_Wz"] - row["mcc_z"]
    return row


def _stats(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values)}


def summarize(rows: list[dict[str, Any]], *, full_only: bool = False) -> dict[str, Any]:
    """Aggregate over seeds with sample SD and paired changes in preference."""
    summary: dict[str, Any] = {}
    expected = ("full", "full_whitened", "full_dsreg") if full_only else tuple(MODELS | CONTROLS)
    for arm in expected:
        records = [r for r in rows if r["arm"] == arm]
        if sorted(r["seed"] for r in records) != list(SEEDS):
            raise ValueError(f"Incomplete seed set for {arm}")
        summary[arm] = {key: _stats([r[key] for r in records]) for key in METRICS}
    gaps = {(r["seed"], r["arm"]): r["mcc_Wz_minus_z"] for r in rows}
    for base in ("full",) if full_only else ("dense", "baseline"):
        for arm in (base, f"{base}_whitened"):
            summary[f"paired_gap_change_vs_{arm}"] = _stats(
                [gaps[s, f"{base}_dsreg"] - gaps[s, arm] for s in SEEDS]
            )
    return summary


def experiment(archive: Archive, output: Path, *, full_only: bool = False) -> None:
    """Freeze all requested transforms before accessing evaluation splits."""
    output.mkdir(parents=True, exist_ok=False)
    settings = Settings()
    arms: tuple[Condition, ...] = ("full",) if full_only else ARMS
    fit_arms = ("full",) if full_only else ("dense", "baseline")
    metadata = {
        "data_identity": archive.protocol["data_identity"],
        "protocol_identity": archive.protocol["identity"],
        "fit_arms": fit_arms,
        "scored_split": "test",
        "checkpoints": {
            f"{s}/{a}": r["checkpoint_sha256"] for (s, a), r in archive.sources.items() if a in arms
        },
        "settings": asdict(settings),
        "torch": str(torch.__version__),
    }
    (output / "protocol.json").write_text(json.dumps(metadata, indent=2))
    print("Loading original training observations", flush=True)
    x = archive.observations("train")
    encoders: dict[tuple[int, str], FramewiseEncoder] = {}
    transforms: dict[tuple[int, str], Transform] = {}
    for seed in SEEDS:
        for arm in arms:
            encoder = archive.encoder(seed, arm)
            encoders[seed, arm] = encoder
            if arm not in fit_arms:
                continue
            transform = fit(encode(encoder, x), x.reshape(-1, 6), seed=seed, cfg=settings)
            transforms[seed, arm] = transform
            fitted = {
                k: v.numpy().tolist() if isinstance(v, Tensor) else v
                for k, v in asdict(transform).items()
            }
            (output / f"transform-{arm}-{seed}.json").write_text(json.dumps(fitted, indent=2))
            print(
                f"Seed {seed} {arm} L1 {transform.unrotated_loss:.4f}"
                f" -> {min(transform.best_losses):.4f}",
                flush=True,
            )
    del x
    print("All rotations frozen. Evaluating calibration and test splits.", flush=True)
    inputs = {split: archive.observations(split) for split in ("calibration", "test")}
    refs = {split: archive.references(split, obs) for split, obs in inputs.items()}
    reference = score(refs["calibration"]["Wz"], refs["test"]["Wz"], refs)
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        for arm in arms:
            encoder = encoders[seed, arm]
            cal = encode(encoder, inputs["calibration"])
            test = encode(encoder, inputs["test"])
            row = score(cal, test, refs)
            archive.check_scores(seed, arm, row["mcc_z"], row["r2_z"])
            if row["columns_z"] != archive.sources[seed, arm]["matching"]["online_columns"]:
                raise ValueError(f"Calibration mapping changed for {seed}/{arm}")
            rows.append(dict(seed=seed, arm=arm, **row))
            if arm in fit_arms:
                t = transforms[seed, arm]
                for name, fn in (("whitened", t.whiten), ("dsreg", t.apply)):
                    rows.append(
                        dict(seed=seed, arm=f"{arm}_{name}", **score(fn(cal), fn(test), refs))
                    )
    results = {
        "rows": rows,
        "summary": summarize(rows, full_only=full_only),
        "Wz_reference": reference,
    }
    (output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(json.dumps(results["summary"], indent=2))


def main() -> None:
    """Run once into a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    location = parser.add_mutually_exclusive_group()
    location.add_argument(
        "--artifacts", type=Path, default=Path("outputs"), help="Original archive root"
    )
    location.add_argument(
        "--test-dir", type=Path, help="Directory created by frozen_test declare and evaluate"
    )
    parser.add_argument("--ssh", help="Read tensor files in memory from the original training host")
    parser.add_argument("--socket", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--full-only", action="store_true", help="Compare Full with whitening and DSReg on Full"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    experiment(
        Archive(args.artifacts, args.ssh, args.socket, test_dir=args.test_dir),
        args.output,
        full_only=args.full_only,
    )


if __name__ == "__main__":
    main()
