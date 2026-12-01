# RGB dimer experiment

Two bonded pairs of beads move in an anisotropic medium. The model sees 64 × 64 RGB frames and applied fields. Evaluation compares its learned states with the eight physical position coordinates and its inferred parameters with the four drag coefficients.

## Train and evaluate

Run from the repository root with the environment active. Data generation runs locally. Training and final model evaluation require CUDA. The loop runs seeds sequentially on one GPU. Seeds can also run independently on separate GPUs with shared data and output directories.

```bash
data="$PWD/outputs/vision/data"
runs="$PWD/outputs/vision/runs"
evaluation="$PWD/outputs/vision/evaluation"
python -m diagnostics.vision_dimer.data --data-dir "$data"
for seed in 0 1 2 3 4; do
  bash diagnostics/vision_dimer/run_seed.sh "$seed" "$data" "$runs"
done
bash diagnostics/vision_dimer/final_evaluation.sh "$data" "$runs" "$evaluation"
```

Each seed trains 16 candidate encoders, selects by training loss, projects the code from eight to four dimensions, and adapts the dense initializer. The baseline and full models each train for 500,000 sparse updates. The fourth argument to `run_seed.sh` sets the number of concurrent acquisitions per GPU (default 8, use 1 for lower memory use). Rerun the same command to resume an interrupted training stage.

## Outputs

The evaluation directory contains per-seed test metrics and calibration-matched correlation matrices for all three models. State MCC measures recovery of bead positions. Parameter MCC averages the four matched code–drag correlations. The paper exports report means and sample standard deviations across seeds.

The pulse experiment adds one unit to a dimer’s electric field for one step and measures each bead’s displacement two frames later. It scores coordinate-wise readouts on test and compares coordinate-wise and joint affine readouts on the same validation contexts. Response errors are averaged over the four beads within each seed.

For a CPU-only numerical check of the simulator assumptions, run `python -m diagnostics.vision_dimer.verify_assumptions --out assumptions.json`.
