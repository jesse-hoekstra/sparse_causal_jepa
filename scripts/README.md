# CPU smoke test

From the repository root, run `python scripts/smoke.py` after installing the analysis dependencies. It checks forward and backward passes for the learned-code, oracle-parameter, and RGB models without a dataset or GPU.

## Test context rollouts

With the archived experiments in `outputs/`, run the two commands from the repository root.

```bash
python -m scripts.context_rollout synthetic --output results/context-rollout/synthetic.json
python -m scripts.context_rollout rgb --output results/context-rollout/rgb.json
```

Each command authenticates the test split and all fifteen checkpoints. For each episode it infers a code from the ten context frames, initializes the predictor with the required observed history, and predicts the rest of that context recursively under its recorded actions. The forecast follows the original two-step, cross-episode protocol. Both errors use the EMA target encoder and the mean coordinate variance of the frames being scored. The output records each seed and arm after checking that its forecast NMSE reproduces the archived value. Use `--artifacts` to select a different archive root. Reproducing the RGB archive requires a CUDA device with cuDNN TF32 convolution support.
