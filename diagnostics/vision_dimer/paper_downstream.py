"""Summarize the paper's free-bead electric-pulse experiment across paired seeds."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np


def main() -> None:
    """Read the simulator and model response matrices written by the downstream evaluator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downstream", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    args = parser.parse_args()
    source = args.downstream
    reference = json.loads((source / "truth.json").read_text())
    if reference.get("split", args.split) != args.split:
        raise ValueError("Simulator response belongs to a different split")
    truth = reference["pulse_response"]
    if set(truth) != {"1a", "1b", "2a", "2b"}:
        raise ValueError("Expected simulator responses for all four beads")
    readouts = ["pulse_response"]
    if args.split == "validation":
        readouts.append("affine_pulse_response")
    summary: dict[str, dict[str, dict[str, float | list[float]]]] = {}
    for readout in readouts:
        arms: dict[str, dict[str, float | list[float]]] = {}
        for arm in ("full", "baseline"):
            errors: list[float] = []
            for seed in range(5):
                run = json.loads((source / f"seed{seed}-{arm}.json").read_text())
                if (run["split"], run["arm"], run["seed"]) != (args.split, arm, seed):
                    raise ValueError(f"Unexpected endpoint in seed{seed}-{arm}.json")
                response = run[readout]
                if response.keys() != truth.keys():
                    raise ValueError("Simulator and model bead identifiers differ")
                errors.append(
                    mean(
                        float(
                            np.linalg.norm(
                                np.asarray(response[b], dtype=float) - np.asarray(t, dtype=float)
                            )
                        )
                        / float(np.linalg.norm(np.asarray(t, dtype=float)))
                        for b, t in truth.items()
                    )
                )
            arms[arm] = {"per_seed": errors, "mean": mean(errors), "sample_sd": stdev(errors)}
        summary[readout] = arms
    if args.split == "test":
        dest = args.output_dir / "generated" / "pulse_response.json"
        payload = summary["pulse_response"]
    else:
        dest = args.output_dir / "generated" / "validation_pulse_response.json"
        payload = summary
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
