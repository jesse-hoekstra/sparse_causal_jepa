# SC-JEPA

SC-JEPA learns a state from each observation and infers system parameters from a short sequence of observations and actions. A predictor uses both to forecast future states. The experiments compare a dense predictor, a baseline with sparse state and action dependencies, and a full model that also learns sparse parameter dependencies.

## Quick start

From the repository root, create a Python 3.12 environment and run the CPU smoke test.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[analysis]'
python scripts/smoke.py
```

The smoke test runs forward and backward passes on small synthetic inputs. For the full test suite, install the development dependencies and run `python -m pytest`.

```bash
python -m pip install -e '.[analysis,dev]'
python -m pytest
```

## Reproduce the experiments

Both experiments generate their own data. The reported training schedules use CUDA and five seeds. Physical labels are used to evaluate the learned representations.

- [Synthetic dynamics](diagnostics/masked_mlp_learned/README.md) — train on nonlinear observations, compare the three models, and run the frozen pair-mixed parameter control.
- [RGB dimers](diagnostics/vision_dimer/README.md) — train on bead videos, measure state and parameter recovery, and evaluate the predicted response to an electric pulse.
- [Post-hoc DSReg](diagnostics/dsreg/README.md) — compare physical and observation-aligned coordinates using frozen encoders from both experiments.

The models, objectives, and training utilities live in [src/scjepa](src/scjepa). Weights & Biases logging is optional and requires the `logging` extra. The vendored SIGReg implementation carries non-commercial terms. See the [third-party notices](src/scjepa/third_party/README.md).
