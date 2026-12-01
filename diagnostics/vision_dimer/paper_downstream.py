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
    args = parser.parse_args()
    source = args.downstream
    truth = json.loads((source / "truth.json").read_text())["pulse_response"]
    summary = {}
    for arm in ("full", "baseline"):
        errors = []
        for seed in range(5):
            run = json.loads((source / f"seed{seed}-{arm}.json").read_text())
            response = run["pulse_response"]
            if response.keys() != truth.keys() or len(truth) != 4:
                raise ValueError("Expected simulator and model responses for all four beads")
            errors.append(
                mean(
                    float(np.linalg.norm(np.subtract(response[b], t)) / np.linalg.norm(t))
                    for b, t in truth.items()
                )
            )
        summary[arm] = {"per_seed": errors, "mean": mean(errors), "sample_sd": stdev(errors)}
    dest = args.output_dir / "generated" / "pulse_response.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
