# Post-hoc DSReg on frozen SC-JEPA encoders

This comparison tests which coordinates emerge when sparsity is imposed on observation
dependencies. The implementation follows *DSReg: Provably Recovering Individual World
Latents Without Reconstruction*, Algorithm 1 and Equation (4), with the materialized
ridge slopes from Algorithm 2(a,b). It uses existing SC-JEPA online state encoders
in place of DSReg's representation training stage. Only the rotation is optimized.
The predictor is unchanged. These comparisons measure state recovery.

## Run on your own five-seed experiments

Install the [analysis dependencies](../../README.md) and complete the
[synthetic](../masked_mlp_learned/README.md) or [RGB dimer](../vision_dimer/README.md)
training and test evaluation first. The repository contains the code to generate
the inputs. Checkpoints and result archives are separate. Use trusted checkpoints
and keep the paths recorded during training accessible.

Run the commands for the dataset you have from the repository root. Each output
directory must be new. The default comparison fits DSReg separately on Dense and
Baseline and includes unmodified Full. The second run fits DSReg on Full.
Each comparison includes whitening alone as a control.

### Synthetic dynamics

The test directory contains the protocol and seed reports produced by
`diagnostics.masked_mlp_learned.frozen_test`. The protocol identifies the data
and endpoint paths. This runner uses CPU inference.

```bash
python -m diagnostics.dsreg.run --test-dir outputs/synthetic/test --output results/dsreg-synthetic
python -m diagnostics.dsreg.run --test-dir outputs/synthetic/test --full-only --output results/dsreg-synthetic-full
```

### RGB dimers

The experiment directory contains `data/`, `runs/` and `evaluation/` as in the
RGB instructions. This runner uses CUDA for inference. Storing the pooled training
features alone takes about 9.4 GiB of host memory.

```bash
python -m diagnostics.dsreg.vision --experiment-dir outputs/vision --output results/dsreg-rgb
python -m diagnostics.dsreg.vision --experiment-dir outputs/vision --full-only --output results/dsreg-rgb-full
```

### Tables and figures

Each run writes the input hashes and settings to `protocol.json`, the fitted
transforms, anchors and losses to `transform-*.json`, and the test metrics,
assignments and correlation matrices to `results.json`. To generate the report
for any completed run, pass its output directory.

```bash
MPLBACKEND=Agg python -m diagnostics.dsreg.report results/dsreg-synthetic
```

The new `report/` directory contains seed-level and aggregate CSVs, a Markdown
table and heatmaps per seed and across seeds. Each panel uses the matching for
that reference and seed before averaging. The same column index can therefore
correspond to different learned coordinates across panels.

## Protocol

- Freeze the online state encoder for each checkpoint. The 50k Dense adaptation
  endpoint is the common parent of Baseline and Full for each seed. The sparse
  endpoints have 350k updates for synthetic dynamics and 500k for RGB dimers.
- Use every training frame. This gives 983,040 synthetic inputs and 3,276,800
  RGB inputs across 8,192 groups of 10 trajectories each. DSReg sees only the
  frozen frame codes and the corresponding observations or fixed image features.
  The simulator uses its trajectories internally for rendering. No action, state
  label, physical parameter or reference coordinate transform enters DSReg.
- Center the codes and whiten with the symmetric inverse square root of the
  training covariance using divisor N. For each model seed, draw 128 distinct
  anchor indices and use the same random starts across arms. The 32 nearest
  other training rows are determined by Euclidean distance in each whitened
  representation. Subtract the anchor from both codes and observed features.
  Add 0.001 to the diagonal of the unnormalized Gram matrix for local ridge
  regression (Appendix C.1).
- Minimize the entrywise absolute sum of the rotated local slopes, averaged
  over anchors. Algorithm 2 also divides by the constant number of entries.
  Optimize the independent entries of a skew-symmetric generator by Adam and
  use the matrix exponential for an orthogonal rotation. We use the six starts
  and 128 anchors described in Appendix C.3. The exact schedule for these
  dimensions is an implementation choice. Use the identity and five random
  orthogonal starts, 1,000 updates and cosine decay from 0.03 to zero. Select
  the lowest training loss across steps and starts. We omit the optional
  hard-count refinement.
- Freeze all transforms before scoring. For each reference, maximize absolute
  Pearson correlations by one-to-one matching on calibration. Fit the original
  standardized linear ridge state probe with penalty 0.001 on calibration.
  Score both on test, averaging probe R² across physical coordinates. Calibration
  and test each contain 512 groups of 10 trajectories, with the first 12 frames
  per trajectory (61,440 rows per split). Check the unmodified models against
  the original calibration assignments and test metrics. Report means and
  sample standard deviations over five seeds on the same data.
- **Synthetic** uses the six original observation coordinates for the local
  regressions. Evaluate against both the dynamical states and the rotated
  coordinates `z @ W.T` before the componentwise cubic observation map.
- **RGB** uses fixed pooled pixels for local regression, following Appendix C.6.
  We chose non-overlapping 4 × 4 average pooling separately in each channel,
  giving 768 features. The CNN still sees the original 64 × 64 RGB frames.
  Evaluate against the eight physical coordinates, the camera coordinates
  after a 45° rotation per bead, and pixel centers after the nonlinear lens.
  The linear probe targets the physical coordinates.

High probe R² supports approximate linear decodability. It cannot distinguish
orthogonally related bases or establish exact linear identifiability.

## Original archive and streaming options

The original archive layout is also supported through `--artifacts outputs`
in place of `--test-dir` or `--experiment-dir`. This mode checks a pinned
synthetic protocol or RGB manifest. With mirrored metadata, the synthetic runner
can stream tensors from the original training host via `--ssh "$host" --socket "$socket"`.

The original RGB analysis used `diagnostics.dsreg.vision_stream` with a local JSON
mirror and remote frozen caches. It verifies checkpoint digests and checks that
the joint and Dense online encoders have identical weights. For each sparse
endpoint, the existing `diagnostics.vision_dimer.train cache` command can build
a cache beside a symlink to its checkpoint in a separate `baseline-0/` or
`full-0/` directory, repeated for each seed. The streamed path reads the online
training storage from these PyTorch archives, checks it against sampled CNN outputs,
and renders only the selected neighborhoods. Use `--help` for the host and path
options. Fit with or without `--full-only`, then run with `--evaluate` and the same
output directory. Numerical differences across kernels may affect neighbor choices.

Run the diagnostic tests with `python -m pytest tests/test_dsreg.py tests/test_dsreg_vision.py`.
