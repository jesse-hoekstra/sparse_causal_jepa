import math
from pathlib import Path
from unittest.mock import Mock

import torch
from torch.nn import functional as F

from diagnostics.dsreg.fit import local_slopes
from diagnostics.dsreg.vision import Encoders, evaluation_inputs, score, training_inputs
from diagnostics.dsreg.vision_stream import Observations, evaluation_split
from diagnostics.vision_dimer import analysis, data, dgp
from diagnostics.vision_dimer.model import ConvStateEncoder


def test_vision_frame_alignment(tmp_path: Path) -> None:
    cfg = data.DataConfig(
        train_groups=2,
        calibration_groups=2,
        validation_groups=2,
        test_groups=2,
        views=2,
        episode_frames=15,
    )
    data.prepare(tmp_path, cfg, include_test=True)
    encoder = ConvStateEncoder().eval().requires_grad_(False)
    models: Encoders = {(0, "dense"): encoder, (0, "full"): encoder}
    train = data.RenderedInputs(tmp_path, "train", torch.device("cpu"))
    pooled, codes = training_inputs(train, models)
    images = train.episodes(torch.arange(2))["observations"].flatten(0, 2)
    assert pooled.shape == (60, 768)
    torch.testing.assert_close(pooled, F.avg_pool2d(images, 4).flatten(1))
    stream = Mock(cfg=cfg, device=torch.device("cpu"))

    def inputs(split: str) -> dict[str, torch.Tensor]:
        return torch.load(tmp_path / f"{split}.pt", weights_only=True)

    stream.inputs.side_effect = inputs
    obs = Observations(stream)
    idx = torch.tensor([5, 14, 16, 33])
    torch.testing.assert_close(obs(idx), pooled[idx])
    h = codes[0, "dense"].double()
    expected = local_slopes(h, pooled, idx, 10, 1e-3)
    torch.testing.assert_close(local_slopes(h, obs, idx, 10, 1e-3), expected)
    assert list(codes) == [(0, "dense")]
    _, full = training_inputs(train, models, full_only=True)
    assert list(full) == [(0, "full")]
    torch.testing.assert_close(full[0, "full"], codes[0, "dense"])
    torch.testing.assert_close(codes[0, "dense"], encoder(images))
    cal, refs = evaluation_inputs(tmp_path, "calibration", models, torch.device("cpu"))
    streamed, stream_refs = evaluation_split(stream, models, "calibration")
    torch.testing.assert_close(streamed, cal)
    torch.testing.assert_close(stream_refs, refs)
    assert cal[0, "dense"].shape == (48, 8)
    z = data.load_labels(tmp_path, "calibration")["states"][:, :, :12].reshape(-1, 8).double()
    torch.testing.assert_close(refs["medium"], z)
    torch.testing.assert_close(refs["camera"], cfg.renderer.camera(z).reshape(-1, 8))


def test_camera_and_physical_coordinate_matching() -> None:
    rng = torch.Generator().manual_seed(15)
    refs = [
        analysis.true_charts(
            torch.randn(2000, 8, dtype=torch.double, generator=rng), dgp.Renderer()
        )
        for _ in range(2)
    ]
    row = score(refs[0]["camera"], refs[1]["camera"], refs[0], refs[1])
    assert math.isclose(row["mcc_camera"], 1.0)
    assert math.isclose(row["mcc_medium"], 2**-0.5, abs_tol=0.03)
    assert row["r2_medium"] > 0.999


def test_full_dsreg_comparison_keeps_the_paired_whitening_control(tmp_path: Path) -> None:
    import json

    from diagnostics.dsreg.fit import Transform
    from diagnostics.dsreg.vision import SEEDS, evaluate

    rng = torch.Generator().manual_seed(42)
    cfg = dgp.Renderer()
    cal = analysis.true_charts(torch.randn(500, 8, dtype=torch.double, generator=rng), cfg)
    test = analysis.true_charts(torch.randn(500, 8, dtype=torch.double, generator=rng), cfg)
    identity = torch.eye(8, dtype=torch.double)
    transform = Transform(
        torch.zeros(8),
        identity,
        cfg.camera(identity).reshape(8, 8).T,
        torch.arange(2),
        2.0,
        torch.ones(1),
    )
    out = tmp_path / "final-evaluation-test"
    out.mkdir()
    keys = [(seed, "full") for seed in SEEDS]
    for seed in SEEDS:
        (out / f"test-seed{seed}-full.json").write_text(
            json.dumps(
                {
                    "scored_split": "test",
                    "assignment": list(range(8)),
                    "mcc": 1.0,
                    "state_r2_linear": [1.0] * 8,
                }
            )
        )
    evaluate(
        out,
        tmp_path,
        dict.fromkeys(keys, transform),
        dict.fromkeys(keys, cal["medium"]),
        cal,
        dict.fromkeys(keys, test["medium"]),
        test,
    )
    result = json.loads((tmp_path / "results.json").read_text())
    summary = result["summary"]
    assert set(summary) == {"full", "full_dsreg", "full_whitened"}
    assert len(result["rows"]) == 15
    assert summary["full_whitened"] == summary["full"]
    assert math.isclose(summary["full_dsreg"]["mcc_camera"]["mean"], 1.0)
    assert summary["full_dsreg"]["mcc_medium"]["mean"] < 0.8
