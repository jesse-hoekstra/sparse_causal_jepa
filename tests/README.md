# Tests

Install `.[analysis,dev]` from the repository root and run `python -m pytest`. To run one experiment’s tests, pass a file or filter, for example `python -m pytest tests/test_vision_dimer.py` or `python -m pytest -k frozen_code`.

The suite covers data generation, training and resumption, calibration and test scoring, graph alignment, and pulse responses. Distributed tests use CPU processes.
