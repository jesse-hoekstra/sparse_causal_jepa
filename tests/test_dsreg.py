from pathlib import Path

import pytest
import torch

from diagnostics.dsreg.fit import Settings, fit, local_slopes
from diagnostics.dsreg.run import experiment, score
from scjepa.eval.recovery import pearson_matrix


def test_local_slopes_use_anchor_differences_and_exclude_self() -> None:
    h = torch.tensor([[1.0], [2.0], [-1.0], [10.0]], dtype=torch.double)
    x = torch.cat([h.square(), 3 * h + 7], 1)
    slopes = local_slopes(h, x, torch.tensor([0]), k=2, ridge=0.5)
    # Differences in h are 1 and -2, so the regularized gram is 5.5.
    expected = torch.tensor([[[3.0], [15.0]]], dtype=h.dtype) / 5.5
    torch.testing.assert_close(slopes, expected)


def test_dsreg_recovers_observation_basis_without_gradients() -> None:
    rng = torch.Generator().manual_seed(123)
    u = torch.randn(5000, 3, generator=rng, dtype=torch.double)
    mixing = u.new_tensor([[1, 2, 0], [0, 1, 2], [2, 0, 1]])
    codes = (u @ mixing + 2).requires_grad_()
    observations = u + 0.1 * u**3
    cfg = Settings(anchors=64, neighbors=32, starts=3, steps=160)
    t = fit(codes[:4000], observations[:4000], seed=4, cfg=cfg)
    assert codes.grad is None
    identity = torch.eye(3, dtype=u.dtype)
    torch.testing.assert_close(t.rotation @ t.rotation.T, identity)
    white = t.whiten(codes[:4000])
    torch.testing.assert_close(white.T @ white / len(white), identity)
    assert t.best_losses.min() < t.unrotated_loss
    corr = pearson_matrix(t.apply(codes[4000:]), u[4000:])
    assert (corr.amax(1) > 0.99).all()
    assert (corr.amax(0) > 0.99).all()


def test_calibration_matching_stays_fixed_on_test() -> None:
    z = torch.tensor([[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])
    refs = {split: {"z": z, "Wz": z.flip(1)} for split in ("calibration", "test")}
    row = score(z, z.flip(1), refs)
    assert row["columns_z"] == [0, 1]
    assert row["columns_Wz"] == [1, 0]
    assert row["mcc_z"] == row["mcc_Wz"] == 0
    assert row["r2_z"] < 0


def test_refuse_to_replace_existing_directory(tmp_path: Path) -> None:
    from unittest.mock import Mock

    with pytest.raises(FileExistsError):
        experiment(Mock(), tmp_path)


def test_full_only_paired_summary_requires_all_seeds() -> None:
    from diagnostics.dsreg.run import SEEDS, summarize

    rows = [
        dict(seed=s, arm=arm, mcc_z=1.0 - gap, mcc_Wz=1.0, mcc_Wz_minus_z=gap, r2_z=1.0)
        for s in SEEDS
        for arm, gap in (("full", 0.0), ("full_whitened", 0.125), ("full_dsreg", 0.5))
    ]
    summary = summarize(rows, full_only=True)
    assert summary["paired_gap_change_vs_full"] == {"mean": 0.5, "sd": 0.0}
    assert summary["paired_gap_change_vs_full_whitened"]["mean"] == 0.375
    with pytest.raises(ValueError, match="Incomplete seed set for full_dsreg"):
        summarize(rows[:-1], full_only=True)
