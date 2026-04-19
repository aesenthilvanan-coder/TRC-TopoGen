"""Latent Bayesian optimization over generator latent space."""

from __future__ import annotations

import torch
from botorch.acquisition import UpperConfidenceBound
from botorch.fit import fit_gpytorch_model
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood


def run_latent_bo(latents: torch.Tensor, scores: torch.Tensor, bounds: torch.Tensor, n_candidates: int = 16) -> torch.Tensor:
    """Fit a GP surrogate over latent vectors and propose promising new latent points."""
    gp = SingleTaskGP(latents, scores.unsqueeze(-1))
    mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
    fit_gpytorch_model(mll)
    acq = UpperConfidenceBound(gp, beta=0.1)
    candidates, _ = optimize_acqf(acq, bounds=bounds, q=n_candidates, num_restarts=4, raw_samples=32)
    return candidates
