"""Latent noise prediction (DDPM-style) on top of ``ConditionalGraphVAE`` + reverse sampling for ``generate``."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from trc_topogen.models.generators.conditional_graph_vae import ConditionalGraphVAE


class DiffusionGraph(nn.Module):
    """Epsilon network predicting noise in latent space conditioned on time and genomic vector."""

    def __init__(self, config: DictConfig):
        super().__init__()
        latent_dim = int(config.model.generator.latent_dim)
        condition_dim = int(config.model.generator.condition_dim)
        self.time_mlp = nn.Sequential(nn.Linear(1, latent_dim), nn.ReLU(), nn.Linear(latent_dim, latent_dim))
        self.network = nn.Sequential(
            nn.Linear(latent_dim + condition_dim + latent_dim, latent_dim * 2),
            nn.ReLU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )

    def forward(self, noisy_latent: torch.Tensor, time_step: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        time_emb = self.time_mlp(time_step.view(-1, 1).float())
        return self.network(torch.cat([noisy_latent, condition, time_emb], dim=-1))


class LatentDiffusionConditionalGraphVAE(ConditionalGraphVAE):
    """Adds epsilon prediction loss on ``latent_z`` and DDPM-style reverse sampling before ``decode``."""

    def __init__(self, config: DictConfig):
        super().__init__(config)
        self.num_steps = int(getattr(config.model.generator, "diffusion_steps", 32))
        self.eps_net = DiffusionGraph(config)
        betas = torch.linspace(1e-4, 2e-2, self.num_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)

    def forward(self, data, condition):
        out = super().forward(data, condition)
        z0 = out["latent_z"]
        b = z0.size(0)
        device = z0.device
        t = torch.randint(0, self.num_steps, (b,), device=device, dtype=torch.long)
        noise = torch.randn_like(z0)
        ab = self.alphas_cumprod[t].view(-1, 1)
        zt = torch.sqrt(ab) * z0 + torch.sqrt(1.0 - ab) * noise
        t_norm = (t + 1).float().view(-1, 1) / float(self.num_steps)
        eps_hat = self.eps_net(zt, t_norm, condition)
        out["diffusion_loss"] = F.mse_loss(eps_hat, noise)
        return out

    def _reverse_sample_z(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = z
        for ti in reversed(range(self.num_steps)):
            t = torch.full((x.size(0),), ti, device=x.device, dtype=torch.long)
            t_norm = (t + 1).float().view(-1, 1) / float(self.num_steps)
            eps_theta = self.eps_net(x, t_norm, cond)
            beta_t = self.betas[ti]
            alpha_t = self.alphas[ti]
            ab_t = self.alphas_cumprod[ti]
            coef1 = 1.0 / torch.sqrt(alpha_t)
            coef2 = beta_t / torch.sqrt(1.0 - ab_t + 1e-8)
            mean = coef1 * (x - coef2 * eps_theta)
            if ti == 0:
                x = mean
            else:
                x = mean + torch.sqrt(beta_t) * torch.randn_like(x)
        return x

    def generate(self, n: int, condition: torch.Tensor, temperature: float = 1.0, max_attempts_multiplier: int = 3):
        valid: list[str] = []
        attempts = 0
        device = condition.device
        while len(valid) < n and attempts < n * max_attempts_multiplier:
            batch_n = min(n - len(valid), max(1, condition.size(0)))
            z = torch.randn(batch_n, self.latent_dim, device=device) * temperature
            z0 = self._reverse_sample_z(z, condition[:batch_n])
            decoded = self.decode(z0, condition[:batch_n])
            for smiles in decoded:
                if smiles and smiles not in valid:
                    valid.append(smiles)
            attempts += batch_n
        return valid[:n]
