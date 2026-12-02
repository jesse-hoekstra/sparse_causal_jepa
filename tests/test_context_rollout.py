import math

import pytest
import torch

from scjepa.training.factory import ModelConfig, build_model
from scripts.context_rollout import measure


@pytest.mark.parametrize(("lag", "correction"), [(1, 0), (2, 1)])
@torch.inference_mode()
def test_context_score_matches_manual_own_episode_replay(lag: int, correction: int) -> None:
    context = 5
    model = build_model(
        ModelConfig(
            observation_dim=4,
            state_dim=3,
            action_dim=2,
            param_dim=2,
            history_len=lag,
            context_len=context,
            autoregressive=True,
        )
    ).eval()
    generator = torch.Generator().manual_seed(35)
    x = torch.randn(3, 2, 7, 4, generator=generator)
    actions = torch.randn(3, 2, 6, 2, generator=generator)
    batches = [
        {"observations": x[:1], "actions": actions[:1]},
        {"observations": x[1:], "actions": actions[1:]},
    ]
    measured = measure(model, batches, variance_correction=correction)
    flat_x, flat_a = x.flatten(0, 1), actions.flatten(0, 1)
    z = model.online_encoder.encode_sequence(flat_x[:, :context])
    code = model.parameter_encoder(z, flat_a[:, : context - 1])
    history = z[:, :lag]
    steps: list[torch.Tensor] = []
    for t in range(lag, context):
        pred = model.predictor(history, code, flat_a[:, t - lag : t]).prediction
        steps.append(pred)
        history = torch.cat((history[:, 1:], pred[:, None]), dim=1)
    target = model.target_encoder.encode_sequence(flat_x[:, lag:context]).double()
    mse = (torch.stack(steps, 1).double() - target).square().mean()
    variance = target.flatten(0, 1).var(0, correction=correction).mean()
    assert math.isclose(measured["context"]["nmse"], float(mse / variance), rel_tol=1e-5)
    assert measured["context"]["steps"] == context - lag
    assert measured["forecast"]["steps"] == 2
    assert measured["episodes"] == 6
