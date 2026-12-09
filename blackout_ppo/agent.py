"""Clipped PPO with a categorical policy and separate actor and critic heads."""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .environment import ACTIONS, FEATURES, Observatory, generate


@dataclass(frozen=True)
class Config:
    updates: int = 75
    environments: int = 48
    horizon: int = 32
    epochs: int = 3
    minibatch: int = 384
    learning_rate: float = 0.00055
    gamma: float = .98
    trace_decay: float = .95
    clip: float = .2
    entropy_weight: float = .012
    value_weight: float = .35


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(FEATURES, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh())
        self.actor = nn.Linear(48, len(ACTIONS))
        self.critic = nn.Linear(48, 1)
        for layer in (self.body[0], self.body[2], self.actor, self.critic):
            gain = .03 if layer is self.actor else 1 if layer is self.critic else 2 ** .5
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)

    def forward(self, obs, legal=None):
        hidden = self.body(obs)
        logits = self.actor(hidden)
        if legal is not None:
            logits = logits.masked_fill(~legal, torch.finfo(logits.dtype).min)
        return logits, self.critic(hidden).squeeze(-1)


def generalized_advantage(reward, value, next_value, terminated, truncated, gamma, decay):
    """Bootstrap time limits from their final observation, while cutting the trace at any reset."""
    deltas = reward + gamma * next_value * (~terminated) - value
    unbroken = ~(terminated | truncated)
    advantages = torch.zeros_like(reward)
    future = torch.zeros_like(reward[0])
    for time in reversed(range(len(reward))):
        future = deltas[time] + gamma * decay * unbroken[time] * future
        advantages[time] = future
    return advantages, advantages + value


@torch.inference_mode()
def dev_return(model, cases, forecast):
    env = Observatory(cases, forecast)
    scores = np.zeros(cases.count)
    while True:
        obs, legal = map(torch.from_numpy, env.observation())
        logits, _ = model(obs, legal)
        reward, terminated, _, _ = env.step(logits.argmax(dim=1).numpy())
        scores += reward
        if terminated:
            return float(scores.mean())


class Collector:
    def __init__(self, seed, config, forecast):
        self.config, self.forecast = config, forecast
        self.seeds = np.random.default_rng(seed + 100_003)
        self.reset()

    def reset(self):
        scenarios = generate(self.config.environments, int(self.seeds.integers(2**32)))
        self.env = Observatory(scenarios, self.forecast)

    @torch.no_grad()
    def take(self, model):
        columns = [[] for _ in range(8)]
        for _ in range(self.config.horizon):
            obs, legal = map(torch.from_numpy, self.env.observation())
            logits, value = model(obs, legal)
            dist = Categorical(logits=logits)
            action = dist.sample()
            reward, terminated, _, _ = self.env.step(action.numpy())
            if terminated:
                next_value = torch.zeros_like(value)
                self.reset()
            else:
                next_obs = torch.from_numpy(self.env.observation()[0])
                _, next_value = model(next_obs)
            row = (obs, legal, action, dist.log_prob(action), value, torch.from_numpy(reward), next_value,
                   torch.full_like(value, terminated, dtype=torch.bool))
            for column, tensor in zip(columns, row):
                column.append(tensor)
        obs, legal, action, old_logprob, value, reward, next_value, terminal = map(torch.stack, columns)
        advantage, targets = generalized_advantage(reward, value, next_value, terminal, torch.zeros_like(terminal),
                                                   self.config.gamma, self.config.trace_decay)
        flat_advantage = advantage.flatten()
        normalized = (flat_advantage - flat_advantage.mean()) / (flat_advantage.std(unbiased=False) + 1e-8)
        return obs.flatten(0, 1), legal.flatten(0, 1), action.flatten(), old_logprob.flatten(), normalized, targets.flatten()


def train(config, seed, forecast):
    torch.manual_seed(seed)
    model = ActorCritic()
    collector = Collector(seed, config, forecast)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)
    development = generate(48, 516_311)
    history = [{"update": 0, "dev_mean_return": dev_return(model, development, forecast)}]
    for update in range(config.updates):
        obs, legal, action, old_logprob, advantage, returns = collector.take(model)
        optimizer.param_groups[0]["lr"] = config.learning_rate * (1 - .75 * update / config.updates)
        diagnostics = []
        for _ in range(config.epochs):
            for batch in torch.randperm(len(obs)).split(config.minibatch):
                logits, value = model(obs[batch], legal[batch])
                dist = Categorical(logits=logits)
                log_ratio = dist.log_prob(action[batch]) - old_logprob[batch]
                ratio = log_ratio.exp()
                direct = ratio * advantage[batch]
                clipped = ratio.clamp(1 - config.clip, 1 + config.clip) * advantage[batch]
                policy_loss = -torch.minimum(direct, clipped).mean()
                value_loss = (value - returns[batch]).square().mean()
                entropy = dist.entropy().mean()
                objective = policy_loss + config.value_weight * value_loss - config.entropy_weight * entropy
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    diagnostics.append(torch.stack(((ratio - 1 - log_ratio).mean(),
                                                    ((ratio - 1).abs() > config.clip).float().mean(), entropy)))
        if update in (0, config.updates - 1) or (update + 1) % 15 == 0:
            kl, fraction, entropy = torch.stack(diagnostics).mean(0).tolist()
            dev_score = dev_return(model, development, forecast)
            history.append({"update": update + 1, "approx_kl": kl, "clip_fraction": fraction, "entropy": entropy,
                            "dev_mean_return": dev_score})
            print(f"seed={seed} forecast={forecast} {update + 1}/{config.updates} development={dev_score:.1f} "
                  f"KL={kl:.4f} clipped={fraction:.1%}", flush=True)
    return {"seed": seed, "forecast": forecast, "config": asdict(config), "history": history, "weights": model.state_dict()}
