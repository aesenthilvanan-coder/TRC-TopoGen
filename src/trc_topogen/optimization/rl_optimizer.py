"""Policy optimization for conditional molecular generators (REINFORCE, PPO, hill climbing)."""

from __future__ import annotations

import logging
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig

from trc_topogen.chemistry.scaffold import get_murcko_scaffold
from trc_topogen.reward.reward_logger import RewardLogger
from trc_topogen.training.losses import rl_reinforce_loss

_RL_LOG = logging.getLogger("trc_topogen.rl")


class REINFORCEOptimizer:
    """Optimize a conditional generator against a multi-objective reward with diversity guards."""

    def __init__(self, generator, reward_function, config: DictConfig, output_dir: Path):
        self.generator = generator
        self.reward_function = reward_function
        self.config = config
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = RewardLogger(output_dir)
        self.baseline = 0.0
        alg = str(config.training.rl_optimization.algorithm).lower().replace("-", "_")
        lr = float(config.training.rl_optimization.lr)
        if alg in ("hill_climbing", "hill"):
            self.optimizer = torch.optim.SGD(generator.parameters(), lr=lr)
        else:
            self.optimizer = torch.optim.Adam(generator.parameters(), lr=lr)

    def _compute_log_prob(self, smiles_list: list[str], condition: torch.Tensor) -> torch.Tensor:
        return self.generator.sequence_log_prob(smiles_list, condition)

    def _diversity_and_dedup(self, smiles: list[str], rewards: torch.Tensor) -> torch.Tensor:
        scaffolds = [
            get_murcko_scaffold(self.reward_function.featurizer.smiles_to_mol(smi))
            if self.reward_function.featurizer.smiles_to_mol(smi) is not None
            else ""
            for smi in smiles
        ]
        counts = Counter(scaffolds)
        if counts:
            dominant_fraction = max(counts.values()) / max(len(scaffolds), 1)
            if dominant_fraction > float(self.config.training.rl_optimization.max_same_scaffold_fraction):
                penalty = float(self.config.training.rl_optimization.diversity_penalty_coeff)
                for idx, scaffold in enumerate(scaffolds):
                    if counts[scaffold] / max(len(scaffolds), 1) > float(
                        self.config.training.rl_optimization.max_same_scaffold_fraction
                    ):
                        rewards[idx] -= penalty
        duplicate_counts = Counter(smiles)
        min_reward = float(rewards.min().item()) if rewards.numel() else -1.0
        for idx, smi in enumerate(smiles):
            if duplicate_counts[smi] > 1:
                rewards[idx] = min_reward
        return rewards

    def _scaffold_diversity_ratio(self, smiles: list[str]) -> float:
        scaffolds: list[str] = []
        for smi in smiles:
            mol = self.reward_function.featurizer.smiles_to_mol(smi)
            if mol is None:
                continue
            scaffolds.append(get_murcko_scaffold(mol) or "")
        if not scaffolds:
            return 0.0
        return len(set(scaffolds)) / len(scaffolds)

    def _emit_rl_iteration_log(
        self,
        iteration: int,
        smiles: list[str],
        rewards: torch.Tensor,
        np_components: dict[str, np.ndarray],
        baseline: float,
    ) -> None:
        """Spec Part 21: one INFO line per RL iteration with reward, validity, uniqueness, scaffold diversity, components, baseline."""
        rew = rewards.detach().float().cpu().numpy()
        mean_reward = float(np.mean(rew)) if rew.size else 0.0
        val = np_components.get("validity", np.zeros(max(len(smiles), 1)))
        mean_validity = float(np.mean(val)) if np.asarray(val).size else 0.0
        mean_uniqueness = len(set(smiles)) / max(len(smiles), 1)
        scaffold_div = self._scaffold_diversity_ratio(smiles)
        comp_parts = []
        for key in sorted(np_components.keys()):
            arr = np.asarray(np_components[key], dtype=np.float64)
            comp_parts.append(f"{key}_mean={float(np.mean(arr)):.4f}")
        _RL_LOG.info(
            "rl_iter iter=%d mean_reward=%.4f mean_validity=%.4f mean_uniqueness=%.4f scaffold_diversity=%.4f baseline=%.4f %s",
            iteration,
            mean_reward,
            mean_validity,
            mean_uniqueness,
            scaffold_div,
            baseline,
            " ".join(comp_parts),
        )

    def _encoder_freeze_schedule(self, iteration: int, num_iterations: int) -> None:
        freeze_until = max(1, int(num_iterations * 0.2))
        if iteration == 1:
            for param in self.generator.encoder.parameters():
                param.requires_grad = False
        if iteration == freeze_until:
            for param in self.generator.encoder.parameters():
                param.requires_grad = True

    def optimize(self, condition: torch.Tensor, num_iterations: int) -> list[str]:
        alg = str(self.config.training.rl_optimization.algorithm).lower().replace("-", "_")
        if alg == "ppo":
            return self._optimize_ppo(condition, num_iterations)
        if alg in ("hill_climbing", "hill"):
            return self._optimize_hill_climbing(condition, num_iterations)
        return self._optimize_reinforce(condition, num_iterations)

    def _optimize_reinforce(self, condition: torch.Tensor, num_iterations: int) -> list[str]:
        unique_valid: dict[str, float] = {}
        for iteration in range(1, num_iterations + 1):
            self._encoder_freeze_schedule(iteration, num_iterations)
            self.optimizer.zero_grad(set_to_none=True)
            smiles = self.generator.generate(
                int(self.config.training.rl_optimization.molecules_per_iter),
                condition,
            )
            rewards, components = self.reward_function.compute_reward(smiles, condition[: len(smiles)])
            rewards = self._diversity_and_dedup(smiles, rewards)
            log_probs = self._compute_log_prob(smiles, condition[: len(smiles)])
            baseline_tensor = torch.tensor(self.baseline, device=condition.device)
            loss = rl_reinforce_loss(
                log_probs,
                rewards.to(condition.device),
                baseline_tensor,
                entropy=None,
                entropy_coeff=float(self.config.training.rl_optimization.entropy_coeff),
            )
            loss.backward()
            self.optimizer.step()
            mean_reward = float(rewards.mean().item()) if rewards.numel() else -1.0
            self.baseline = (
                float(self.config.training.rl_optimization.baseline_ema) * self.baseline
                + (1 - float(self.config.training.rl_optimization.baseline_ema)) * mean_reward
            )
            for smi, reward in zip(smiles, rewards.tolist()):
                unique_valid[smi] = max(unique_valid.get(smi, -1e9), reward)
            np_components = {key: value.detach().cpu().numpy() for key, value in (components or {}).items()}
            self.logger.log_iteration(iteration, rewards.detach().cpu().numpy(), np_components)
            self._emit_rl_iteration_log(iteration, smiles, rewards, np_components, self.baseline)
        threshold = np.percentile(list(unique_valid.values()), 50) if unique_valid else -1e9
        return [smi for smi, reward in unique_valid.items() if reward >= threshold]

    def _optimize_ppo(self, condition: torch.Tensor, num_iterations: int) -> list[str]:
        unique_valid: dict[str, float] = {}
        clip = float(self.config.training.rl_optimization.ppo_clip)
        ppo_epochs = max(1, int(self.config.training.rl_optimization.ppo_epochs))
        for iteration in range(1, num_iterations + 1):
            self._encoder_freeze_schedule(iteration, num_iterations)
            smiles = self.generator.generate(
                int(self.config.training.rl_optimization.molecules_per_iter),
                condition,
            )
            rewards, components = self.reward_function.compute_reward(smiles, condition[: len(smiles)])
            rewards = self._diversity_and_dedup(smiles, rewards)
            old_logp = self._compute_log_prob(smiles, condition[: len(smiles)]).detach()
            adv = rewards.to(condition.device) - torch.tensor(self.baseline, device=condition.device)
            for _ in range(ppo_epochs):
                self.optimizer.zero_grad(set_to_none=True)
                new_logp = self._compute_log_prob(smiles, condition[: len(smiles)])
                ratio = torch.exp(new_logp - old_logp)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
                policy_loss = -torch.mean(torch.min(surr1, surr2))
                policy_loss.backward()
                self.optimizer.step()
            mean_reward = float(rewards.mean().item()) if rewards.numel() else -1.0
            self.baseline = (
                float(self.config.training.rl_optimization.baseline_ema) * self.baseline
                + (1 - float(self.config.training.rl_optimization.baseline_ema)) * mean_reward
            )
            for smi, reward in zip(smiles, rewards.tolist()):
                unique_valid[smi] = max(unique_valid.get(smi, -1e9), reward)
            np_components = {key: value.detach().cpu().numpy() for key, value in (components or {}).items()}
            self.logger.log_iteration(iteration, rewards.detach().cpu().numpy(), np_components)
            self._emit_rl_iteration_log(iteration, smiles, rewards, np_components, self.baseline)
        threshold = np.percentile(list(unique_valid.values()), 50) if unique_valid else -1e9
        return [smi for smi, reward in unique_valid.items() if reward >= threshold]

    def _optimize_hill_climbing(self, condition: torch.Tensor, num_iterations: int) -> list[str]:
        """Gradient hill-climbing: revert the optimizer step if batch mean reward does not improve."""
        unique_valid: dict[str, float] = {}
        best_mean = -1e9
        for iteration in range(1, num_iterations + 1):
            self._encoder_freeze_schedule(iteration, num_iterations)
            snapshot = deepcopy(self.generator.state_dict())
            self.optimizer.zero_grad(set_to_none=True)
            smiles = self.generator.generate(
                int(self.config.training.rl_optimization.molecules_per_iter),
                condition,
            )
            rewards, components = self.reward_function.compute_reward(smiles, condition[: len(smiles)])
            rewards = self._diversity_and_dedup(smiles, rewards)
            log_probs = self._compute_log_prob(smiles, condition[: len(smiles)])
            baseline_tensor = torch.tensor(self.baseline, device=condition.device)
            loss = rl_reinforce_loss(
                log_probs,
                rewards.to(condition.device),
                baseline_tensor,
                entropy=None,
                entropy_coeff=float(self.config.training.rl_optimization.entropy_coeff),
            )
            loss.backward()
            self.optimizer.step()
            mean_reward = float(rewards.mean().item()) if rewards.numel() else -1.0
            if mean_reward < best_mean - 1e-6:
                self.generator.load_state_dict(snapshot, strict=False)
            else:
                best_mean = max(best_mean, mean_reward)
            self.baseline = (
                float(self.config.training.rl_optimization.baseline_ema) * self.baseline
                + (1 - float(self.config.training.rl_optimization.baseline_ema)) * mean_reward
            )
            for smi, reward in zip(smiles, rewards.tolist()):
                unique_valid[smi] = max(unique_valid.get(smi, -1e9), reward)
            np_components = {key: value.detach().cpu().numpy() for key, value in (components or {}).items()}
            self.logger.log_iteration(iteration, rewards.detach().cpu().numpy(), np_components)
            self._emit_rl_iteration_log(iteration, smiles, rewards, np_components, self.baseline)
        threshold = np.percentile(list(unique_valid.values()), 50) if unique_valid else -1e9
        return [smi for smi, reward in unique_valid.items() if reward >= threshold]
