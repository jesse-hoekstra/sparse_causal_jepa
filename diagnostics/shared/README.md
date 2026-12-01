# Synthetic data and evaluation utilities

Generate the synthetic trajectories and observation cache with `python -m diagnostics.shared.prepare --output-dir PATH --rotation-scale 0.2`. The output contains separate training inputs and evaluation labels. The [synthetic training launcher](../masked_mlp_learned/README.md) runs this step automatically.
