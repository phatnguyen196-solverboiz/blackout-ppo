"""Vectorized, action-independent weather and battery transition model."""

from dataclasses import dataclass

import numpy as np


HORIZON = 48
CAPACITY = 16
COST = np.array([1, 3, 6], dtype=np.int64)
BLACKOUT_PENALTY = 5.0
FORECAST_LIMIT = 36
ACTIONS = ("Standby", "Survey", "Transient")
FEATURES = 10
REGIMES = ("nominal", "long-storm", "false-clear")


@dataclass(frozen=True)
class Scenarios:
    solar: np.ndarray
    forecast: np.ndarray
    points: np.ndarray
    initial_charge: np.ndarray

    @property
    def count(self):
        return len(self.initial_charge)


def generate(count, seed, regime="nominal"):
    if count < 1 or regime not in REGIMES:
        raise ValueError("Expected a positive scenario count and a known weather regime.")
    rng = np.random.default_rng(seed)
    hour = np.arange(HORIZON)[None, :]
    local = (hour + 6) % 24
    daylight = np.maximum(0, np.sin((local - 6) * np.pi / 12))
    shifted = regime != "nominal"
    onset = rng.integers(4, 32, size=(count, 1))
    duration = rng.integers(17, 27, size=(count, 1)) if shifted else rng.integers(4, 12, size=(count, 1))
    storm = (hour >= onset) & (hour < onset + duration)
    clear = 5.8 * daylight * rng.uniform(.75, 1.1, size=(count, 1))
    solar = np.rint(clear * np.where(storm, .15, 1) + rng.normal(0, .31, size=(count, HORIZON))).clip(0, 6).astype(np.int64)
    solar[:, daylight[0] < .02] = 0
    signal = rng.random((count, HORIZON))
    points = np.zeros((count, HORIZON, len(ACTIONS)), dtype=np.float32)
    points[:, :, 1] = np.where(signal > .21, rng.uniform(1.2, 4.3, size=signal.shape), 0)
    transient = rng.random(signal.shape) < np.where(storm, .14, .29)
    points[:, :, 2] = np.where(transient, rng.uniform(6, 12.5, size=signal.shape), 0)
    padded = np.pad(solar, ((0, 0), (0, 6)))
    next_solar = sum(padded[:, offset:HORIZON + offset] for offset in range(1, 7))
    bias = np.where(storm, 7.0, 1.5) if regime == "false-clear" else 0
    forecast = np.clip(next_solar + rng.normal(0, 2.3, size=solar.shape) + bias, 0, FORECAST_LIMIT).astype(np.float32)
    return Scenarios(solar, forecast, points, rng.integers(8, 16, size=count))


def legal_actions(charge, points):
    legal = (charge[..., None] >= COST) & (points > 0)
    legal[..., 0] = True
    return legal


def transition(charge, solar, points, action):
    blackout = charge == 0
    spent = np.minimum(charge, COST[action])
    next_charge = np.minimum(CAPACITY, charge - spent + solar)
    reward = points - BLACKOUT_PENALTY * blackout
    return next_charge, reward.astype(np.float32), blackout


class Observatory:
    def __init__(self, scenarios, use_forecast=True):
        self.scenarios = scenarios
        self.use_forecast = use_forecast
        self.charge = scenarios.initial_charge.copy()
        self.hour = 0

    def observation(self):
        if self.hour == HORIZON:
            raise RuntimeError("A terminal episode needs a reset.")
        n, h = self.scenarios.count, self.hour
        theta = 2 * np.pi * ((h + 6) % 24) / 24
        points = self.scenarios.points[:, h]
        solar = self.scenarios.solar[:, h]
        forecast = self.scenarios.forecast[:, h] / FORECAST_LIMIT if self.use_forecast else np.zeros(n)
        features = np.column_stack((self.charge / CAPACITY, solar / 6, forecast,
                                    np.full(n, np.sin(theta)), np.full(n, np.cos(theta)),
                                    np.full(n, (HORIZON - h) / HORIZON), points[:, 1] / 4.3,
                                    points[:, 2] / 12.5, self.charge >= COST[1], self.charge >= COST[2]))
        return features.astype(np.float32), legal_actions(self.charge, points)

    def step(self, action):
        if self.hour == HORIZON:
            raise RuntimeError("A terminal episode needs a reset.")
        h = self.hour
        action = np.asarray(action)
        if action.shape != self.charge.shape or action.dtype.kind not in "iu" or np.any((action < 0) | (action >= len(ACTIONS))):
            raise ValueError("Expected one action ID per observatory.")
        rows = np.arange(self.scenarios.count)
        points = self.scenarios.points[:, h]
        if not legal_actions(self.charge, points)[rows, action].all():
            raise ValueError("Only available, affordable captures are legal.")
        value = points[rows, action]
        self.charge, reward, blackout = transition(self.charge, self.scenarios.solar[:, h], value, action)
        self.hour += 1
        return reward, self.hour == HORIZON, value, blackout
