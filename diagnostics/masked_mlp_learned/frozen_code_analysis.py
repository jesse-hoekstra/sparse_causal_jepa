"""Export test metrics and validation learning curves for the pair-mixed control."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, cast

import matplotlib
import numpy as np

from diagnostics.masked_mlp_learned.frozen_code import STEPS
from diagnostics.masked_mlp_learned.run import SEEDS
from diagnostics.masked_mlp_oracle import paper_analysis as paper
from diagnostics.shared.io import read_json, sha
from scjepa.data.datasets import canonical_fingerprint
from scjepa.experiments.storage import write_json

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ARMS = ("baseline", "full")
METRICS = ("state_mcc", "code_mcc", "forecast/normalized_mse", "code_r2_min", "code_r2_mean")


def export(batch: Path, test: Path, output: Path) -> None:
    """Summarize fixed test endpoints and plot the corresponding training histories."""
    protocol = read_json(test / "protocol.json")
    if protocol["identity"] != canonical_fingerprint(
        {k: v for k, v in protocol.items() if k != "identity"}
    ):
        raise ValueError("Test declaration changed")
    endpoints = {(r["arm"], r["seed"]): r for r in protocol["runs"]}
    if len(protocol["runs"]) != len(ARMS) * len(SEEDS) or set(endpoints) != {
        (arm, seed) for arm in ARMS for seed in SEEDS
    }:
        raise ValueError("Expected both arms for every training seed")

    rows: list[dict[str, Any]] = []
    figure, ax = cast(tuple[Any, Any], plt.subplots(figsize=(6.4, 3.4), layout="constrained"))
    rotations = paper.chance_levels((3, 3))
    ax.axhspan(rotations["mcc_p05"], rotations["mcc_p95"], color="0.9")
    ax.axhline(rotations["mcc_mean"], color="0.5", linestyle="--", linewidth=0.8)
    ax.axhline(1 / np.sqrt(2), color="0.5", linestyle=":", linewidth=0.8)
    for arm in ARMS:
        curves: list[list[list[float]]] = []
        for seed in SEEDS:
            source = endpoints[arm, seed]
            directory = test / f"seed-{seed}" / arm
            receipt = read_json(directory / "completion.json")
            path = directory / "report.json"
            if (
                receipt["protocol_identity"] != protocol["identity"]
                or sha(path) != receipt["hashes"]["report.json"]
            ):
                raise ValueError(f"Test report changed for {arm} seed {seed}")
            report = read_json(path)
            if (
                report["source"] != source
                or report["split"] != "test"
                or report["protocol_identity"] != protocol["identity"]
                or report["groups"] != protocol["test_groups"]
            ):
                raise ValueError(
                    f"Test report does not match the declaration for {arm} seed {seed}"
                )
            rows.append({"arm": arm, "seed": seed, **{k: report["metrics"][k] for k in METRICS}})

            training = batch / f"{arm}-s{seed}" / "results"
            history = training / "history.jsonl"
            if (
                sha(training / "completion.json") != source["completion_sha256"]
                or sha(history)
                != read_json(training / "completion.json")["hashes"]["history.jsonl"]
            ):
                raise ValueError(f"Training history changed for {arm} seed {seed}")
            records = [json.loads(line) for line in history.read_text().splitlines()]
            curve = [r for r in records if "validation/state_mcc" in r]
            if [r["step"] for r in curve] != list(range(0, STEPS + 1, 10_000)):
                raise ValueError(f"Incomplete validation curve for {arm} seed {seed}")
            curves.append([[r["validation/state_mcc"], r["validation/code_mcc"]] for r in curve])

        values = np.asarray(curves)
        x = np.arange(0, STEPS + 1, 10_000) / 1000
        for index, (label, style) in enumerate((("states", "-"), ("parameters", "--"))):
            series = values[:, :, index]
            ax.plot(x, series.T, style, color=paper.COLORS[arm], alpha=0.3, linewidth=0.7)
            ax.plot(
                x,
                np.median(series, axis=0),
                style,
                color=paper.COLORS[arm],
                label=f"{arm.capitalize()} {label}",
            )
    ax.set(xlabel="Additional updates (thousands)", ylabel="Validation MCC")
    ax.legend(frameon=False, ncol=2)
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "fig_mcc_curves.pdf")
    plt.close(figure)
    with (output / "per_run.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(
        output / "summary.json",
        {
            arm: {k: paper.describe([row[k] for row in rows if row["arm"] == arm]) for k in METRICS}
            for arm in ARMS
        },
    )


def main() -> None:
    """Read completed training and test evaluations."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("batch-dir", "test-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    export(args.batch_dir, args.test_dir, args.output_dir)


if __name__ == "__main__":
    main()
