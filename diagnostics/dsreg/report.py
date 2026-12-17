"""Generate the test tables and calibration-ordered absolute correlation maps."""

# Matplotlib exposes untyped keyword arguments throughout the plotting API.
# pyright: reportUnknownMemberType=false

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure

from diagnostics.dsreg.run import CONTROLS, METRICS, MODELS, SEEDS
from diagnostics.dsreg.vision import METRICS as VISION_METRICS

FULL_COMPARISON = {
    "full": "Full SC-JEPA",
    "full_whitened": "Full + whitening",
    "full_dsreg": "Full + DSReg",
}


def heatmaps(rows: list[dict[str, Any]], title: str) -> Figure:
    """Average only after matching each seed and reference separately."""
    ink = "#142e46"
    palette = LinearSegmentedColormap.from_list(
        "ocean", ["#f6f8fb", "#c8e6e6", "#6ac3c2", "#208895", "#115674", "#0b2549"]
    )
    vision = "mcc_medium" in rows[0]
    full_only = {r["arm"] for r in rows} == set(FULL_COMPARISON)
    models = FULL_COMPARISON if full_only else MODELS
    targets = (
        {"medium": "Medium axes", "camera": "Camera axes", "pixel": "Pixel centers"}
        if vision
        else {"z": "States  $z$", "Wz": "Observation axes  $Wz$"}
    )
    height = 7 + 2.82 * (len(targets) - 2)
    scale_y = 7 / height
    fig = plt.figure(figsize=(10 if full_only else 15, height), facecolor="white")
    fig.text(
        0.053,
        1 - 0.065 * scale_y,
        "RGB dimer SC-JEPA" if vision else "Synthetic SC-JEPA",
        fontsize=19,
        weight="bold",
        color=ink,
    )
    fig.text(0.947, 1 - 0.065 * scale_y, title, ha="right", fontsize=14, color=ink)
    fig.text(
        0.053,
        1 - 0.116 * scale_y,
        "Absolute test correlations   /   Columns matched on calibration for each target and seed",
        color=ink,
        fontsize=11,
    )
    for i, target in enumerate(targets):
        y = 1 - (0.485 + i * 0.402) * scale_y
        fig.text(
            0.025 if full_only else 0.019,
            y + 0.168 * scale_y,
            targets[target],
            rotation=90,
            va="center",
            ha="center",
            fontsize=12,
            color=ink,
            weight="bold",
        )
        for j, (arm, label) in enumerate(models.items()):
            selected = [row for row in rows if row["arm"] == arm]
            matrix = np.mean([r[f"corr_{target}"] for r in selected], axis=0)
            mcc = np.mean([r[f"mcc_{target}"] for r in selected])
            np.testing.assert_allclose(matrix.diagonal().mean(), mcc, atol=1e-10)
            left, width = (0.082 + j * 0.31, 0.219) if full_only else (0.053 + j * 0.187, 0.146)
            ax = fig.add_axes((left, y, width, 0.313 * scale_y))
            ax.imshow(matrix, cmap=palette, vmin=0, vmax=1)
            if not i:
                ax.set_title(label, fontsize=13, weight="bold", color=ink, pad=8)
            ax.set_xlabel(f"MCC  {mcc:.4f}", color=ink, fontsize=11)
            ax.set_xticks([])
            ax.set_yticks(
                range(len(matrix)),
                labels=[str(n + 1) for n in range(len(matrix))] if j == 0 else [],
            )
            ax.tick_params(length=0, colors=ink, labelsize=9)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for (r, c), v in np.ndenumerate(matrix):
                ax.text(
                    c,
                    r,
                    f"{v:.2f}",
                    va="center",
                    ha="center",
                    color="white" if v > 0.55 else ink,
                    fontsize=7.2 if vision else 8.5,
                )
    scale = fig.add_axes((0.697, 0.036 * scale_y, 0.25, 0.014 * scale_y))
    fig.colorbar(
        plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=palette),
        cax=scale,
        orientation="horizontal",
        ticks=[0, 0.25, 0.5, 0.75, 1],
    )
    scale.tick_params(labelsize=9, length=0, colors=ink)
    fig.text(
        0.053,
        0.029 * scale_y,
        "Rows show reference coordinates. The mean diagonal gives the MCC.",
        fontsize=10,
        color=ink,
    )
    return fig


def report(root: Path) -> None:
    """Write separate tables and plots without replacing any existing outputs."""
    results = json.loads((root / "results.json").read_text())
    out = root / "report"
    out.mkdir(exist_ok=False)
    vision = "camera_reference" in results
    metrics = VISION_METRICS if vision else METRICS
    names = (
        FULL_COMPARISON
        if {r["arm"] for r in results["rows"]} == set(FULL_COMPARISON)
        else MODELS | CONTROLS
    )
    with (out / "per_seed.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "model", *metrics])
        for r in results["rows"]:
            writer.writerow([r["seed"], names[r["arm"]], *(r[k] for k in metrics)])
    table = [
        "| Model | Medium MCC | Camera MCC | Pixel MCC | Linear R² against medium |"
        if vision
        else "| Model | MCC against z | MCC against Wz | Linear R² against z | MCC(Wz) - MCC(z) |",
        "|---|---:|---:|---:|---:|",
    ]
    with (out / "summary.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["model", *(f"{k}_{s}" for k in metrics for s in ("mean", "sd"))])
        for arm, label in names.items():
            row = results["summary"][arm]
            writer.writerow([label, *(row[k][s] for k in metrics for s in ("mean", "sd"))])
            scores = [f"{row[k]['mean']:.5f} ± {row[k]['sd']:.5f}" for k in metrics]
            table.append("| " + " | ".join([label, *scores]) + " |")
    (out / "table.md").write_text("\n".join(table) + "\n")
    for seed in [None, *SEEDS]:
        rows = [r for r in results["rows"] if seed is None or r["seed"] == seed]
        fig = heatmaps(rows, "Mean across five seeds" if seed is None else f"Seed {seed}")
        if seed is None:
            fig.savefig(out / "correlations.pdf")
        name = "correlations" if seed is None else f"seed-{seed}"
        fig.savefig(out / f"{name}.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
