"""DSReg Algorithm 1 with materialized local slopes from Algorithm 2(a,b)."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch
from scipy.spatial import cKDTree
from torch import Tensor


@dataclass(frozen=True)
class Settings:
    """Small-dimensional protocol fixed before evaluation."""

    anchors: int = 128
    neighbors: int = 32
    ridge: float = 1e-3
    starts: int = 6
    steps: int = 1000
    rate: float = 0.03


@dataclass(frozen=True)
class Transform:
    """Training-only affine transform, with diagnostics in Equation (4) units."""

    mean: Tensor
    whitener: Tensor
    rotation: Tensor
    anchors: Tensor
    unrotated_loss: float
    best_losses: Tensor

    def whiten(self, codes: Tensor) -> Tensor:
        """Apply symmetric whitening in row convention."""
        return (codes.detach().cpu().double() - self.mean) @ self.whitener

    def apply(self, codes: Tensor) -> Tensor:
        """Return Rh, storing one sample per row."""
        return self.whiten(codes) @ self.rotation.T


type Observations = Tensor | Callable[[Tensor], Tensor]


def local_slopes(h: Tensor, x: Observations, anchors: Tensor, k: int, ridge: float) -> Tensor:
    """Return m x p x d anchor-relative slopes using k other training rows."""
    if not h.size(1) < k < len(h) or ridge <= 0:
        raise ValueError("Require d < k < n and positive ridge")
    tree = cKDTree(h.numpy())
    indices = torch.as_tensor(tree.query(h[anchors].numpy(), k=k + 1)[1])
    # Exclude the anchor by index even if two examples coincide.
    keep = indices != anchors[:, None]
    neighbors = indices[keep & (keep.cumsum(1) <= k)].reshape(len(anchors), k)
    dh = h[neighbors] - h[anchors, None]
    if isinstance(x, Tensor):
        dx = x[neighbors].double() - x[anchors, None].double()
    else:
        # Lazy rendering keeps all pixels outside the chosen neighborhoods out of memory.
        dx = x(neighbors).double() - x(anchors)[:, None].double()
    gram = dh.mT @ dh + ridge * torch.eye(h.size(1), dtype=h.dtype)
    return cast(Tensor, torch.linalg.solve(gram, dh.mT @ dx)).mT  # pyright: ignore[reportUnknownMemberType]


def _optimize(
    slopes: Tensor, cfg: Settings, rng: torch.Generator, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Minimize the entrywise L1 loss independently from multiple orthogonal starts."""
    m, _, dim = slopes.shape
    rows = slopes.flatten(0, 1).to(device)
    draws = torch.randn(cfg.starts, dim, dim, generator=rng, dtype=rows.dtype)
    q, r = cast(tuple[Tensor, Tensor], torch.linalg.qr(draws))  # pyright: ignore[reportUnknownMemberType]
    initial = q * r.diagonal(dim1=-2, dim2=-1).sign()[:, None, :]
    initial[0] = torch.eye(dim)
    # Only the independent entries of the skew-symmetric generators are optimized.
    i, j = torch.triu_indices(dim, dim, offset=1)
    angles = torch.zeros(cfg.starts, len(i), dtype=rows.dtype, requires_grad=True)
    optimizer = torch.optim.Adam([angles], lr=cfg.rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.steps)
    best = initial.new_full((cfg.starts,), math.inf)
    rotations = initial.clone()
    for step in range(cfg.steps + 1):
        upper = initial.new_zeros(initial.shape)
        upper[:, i, j] = angles
        rotation = torch.matrix_exp(upper - upper.mT) @ initial
        losses = (rows @ rotation.mT.to(device)).abs().sum((1, 2)).cpu() / m
        with torch.no_grad():
            improved = losses < best
            best[improved] = losses[improved]
            rotations[improved] = rotation[improved]
        if step < cfg.steps:
            optimizer.zero_grad()
            losses.sum().backward()  # pyright: ignore[reportUnknownMemberType]
            optimizer.step()  # pyright: ignore[reportUnknownMemberType]
            schedule.step()
    if not torch.isfinite(best).all():
        raise ValueError("Nonfinite DSReg loss")
    return rotations[best.argmin()], best


DEFAULT = Settings()


def fit(
    codes: Tensor,
    observations: Observations,
    *,
    seed: int,
    cfg: Settings = DEFAULT,
    device: torch.device | None = None,
) -> Transform:
    """Fit on frozen frame codes and their raw training observations only."""
    if codes.ndim != 2 or (
        isinstance(observations, Tensor)
        and (observations.ndim != 2 or len(codes) != len(observations))
    ):
        raise ValueError("Expected aligned sample-by-coordinate matrices")
    if not 1 <= cfg.anchors <= len(codes) or min(cfg.starts, cfg.steps, cfg.rate) <= 0:
        raise ValueError("Invalid anchor or optimizer settings")
    codes = codes.detach().cpu().double()
    x = observations.detach().cpu() if isinstance(observations, Tensor) else observations
    mean = codes.mean(0)
    centered = codes - mean
    cov = centered.T @ centered / len(codes)
    values, vectors = cast(tuple[Tensor, Tensor], torch.linalg.eigh(cov))  # pyright: ignore[reportUnknownMemberType]
    if values[0] <= 1e-12 * values[-1]:
        raise ValueError("Rank-deficient code covariance")
    whitener = (vectors * values.rsqrt()) @ vectors.T
    rng = torch.Generator().manual_seed(seed)
    anchors = torch.randperm(len(codes), generator=rng)[: cfg.anchors]
    slopes = local_slopes(centered @ whitener, x, anchors, cfg.neighbors, cfg.ridge)
    rotation, losses = _optimize(slopes, cfg, rng, device or torch.device("cpu"))
    return Transform(
        mean, whitener, rotation, anchors, float(slopes.abs().sum() / len(slopes)), losses
    )
