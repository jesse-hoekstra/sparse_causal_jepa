# Synthetic dynamics

Each system has six state coordinates, 24 action coordinates and six fixed parameters. The model infers the parameters from one episode and forecasts another episode from the same system.

## Train the three models

Run from the repository root with the environment active. The batch launcher uses five SSH-accessible Linux GPU hosts with Bash, tmux, and the same checkout, Python environment and output paths on a shared filesystem. Replace the five hostnames below. The data and batch directories must be fresh.

```bash
data="$PWD/outputs/synthetic/data"
batch="$PWD/outputs/synthetic/train"
final="$PWD/outputs/synthetic/final"
test_dir="$PWD/outputs/synthetic/test"

PREDICTOR_ACTIVATION=gelu bash diagnostics/masked_mlp_learned/experiment_batch.sh \
  "$batch" "$data" 0.2 1.0 gpu0 gpu1 gpu2 gpu3 gpu4
```

The launcher generates data, trains 16 candidate parameter encoders per seed, selects by training loss, projects the code from 12 to six dimensions, and adapts the dense initializer. It calibrates a shared forecast tolerance on seed 0 and trains both sparse models for 300,000 updates. Extend each to the reported 350,000 updates before scoring.

```bash
mkdir -p "$final"
ln -s "$batch/calibration" "$final/calibration"
for seed in 0 1 2 3 4; do
  for stage in dense projected; do
    ln -s "$batch/$stage-s$seed" "$final/$stage-s$seed"
  done
  for arm in baseline full; do
    python -m diagnostics.masked_mlp_learned.continuation \
      --source-dir "$batch/$arm-s$seed/results" --output-dir "$final/$arm-s$seed/results" \
      --additional-steps 50000 --device cuda
  done
done
```

## Score fixed checkpoints

Declare all 15 endpoints before scoring the test split. The export writes per-seed metrics, figures, and tables. Source and checkpoint hashes bind each run to its training code. Use the same checkout for training, continuation, and evaluation. To resume a run created with an earlier revision, check out the revision recorded for that run.

```bash
python -m diagnostics.masked_mlp_oracle.paper_analysis --batch-dir "$final" --output-dir "$final/paper"
python -m diagnostics.masked_mlp_learned.frozen_test declare \
  --batch-dir "$final" --data-dir "$data" --output-dir "$test_dir" --sparse-steps 350000
for seed in 0 1 2 3 4; do
  python -m diagnostics.masked_mlp_learned.frozen_test evaluate \
    --protocol "$test_dir/protocol.json" --seed "$seed" --device cuda
done
python -m diagnostics.masked_mlp_learned.frozen_test summarize --protocol "$test_dir/protocol.json"
python -m diagnostics.masked_mlp_oracle.paper_analysis \
  --test-dir "$test_dir" --validation-dir "$final/paper" --output-dir "$test_dir/paper"
python -m diagnostics.vision_dimer.analysis code-invariance \
  --experiment1-test-dir "$test_dir" --output "$test_dir/code-invariance.json"
```

## Frozen pair-mixed parameter control

Both arms start from the baseline state encoder and predictor. They share a frozen full-model parameter encoder whose outputs are rotated within matched pairs. Only the full arm learns sparse parameter gates.

```bash
control="$PWD/outputs/synthetic/frozen"
for seed in 0 1 2 3 4; do
  for arm in baseline full; do
    python -m diagnostics.masked_mlp_learned.frozen_code \
      --baseline-dir "$final/baseline-s$seed/results" --donor-dir "$final/full-s$seed/results" \
      --data-dir "$data" --output-dir "$control/$arm-s$seed/results" \
      --condition "$arm" --seed "$seed" --device cuda
  done
done
python -m diagnostics.masked_mlp_learned.frozen_code_test declare \
  --batch-dir "$control" --data-dir "$data" --output-dir "$control/test"
for seed in 0 1 2 3 4; do
  python -m diagnostics.masked_mlp_learned.frozen_code_test evaluate \
    --protocol "$control/test/protocol.json" --seed "$seed" --device cuda
done
python -m diagnostics.masked_mlp_learned.frozen_code_analysis \
  --batch-dir "$control" --test-dir "$control/test" --output-dir "$control/paper"
```
