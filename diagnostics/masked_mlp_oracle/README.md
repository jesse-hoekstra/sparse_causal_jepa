# Masked predictor and oracle control

This package defines the masked MLP used in the synthetic experiment. To run the oracle comparison with supplied physical parameters, use `python -m diagnostics.masked_mlp_oracle.run --help` for dense training and calibration, then `python -m diagnostics.masked_mlp_oracle.from_dense --help` for sparse training.

The `paper_analysis` module exports figures and tables for both learned and supplied parameter codes. The [synthetic experiment guide](../masked_mlp_learned/README.md) includes the export commands.
