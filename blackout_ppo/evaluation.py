"""Replay common held-out disturbances and solve a clairvoyant DP ceiling."""

from dataclasses import replace

import numpy as np
import torch

from .agent import ActorCritic
from .environment import ACTIONS, CAPACITY, COST, FORECAST_LIMIT, HORIZON, Observatory, REGIMES, generate, legal_actions, transition


SCENARIO_SEEDS = dict(zip(REGIMES, (803_721, 803_812, 803_812)))
BASELINES = ("random", "greedy", "reserve")
DEFAULT_BIASES = (-8, -4, 0, 4, 8, 12)


def oracle(scenarios):
    """Find exact undiscounted return with known future solar and captures."""
    charge_grid = np.arange(CAPACITY + 1)[None, :, None]
    case_indices = np.arange(scenarios.count)[:, None, None]
    actions = np.arange(len(ACTIONS))[None, None, :]
    scores = np.zeros((scenarios.count, CAPACITY + 1), dtype=np.float64)
    for hour in reversed(range(HORIZON)):
        points = scenarios.points[:, hour, None, :]
        legal = legal_actions(charge_grid[..., 0], points)
        charge_after, reward, _ = transition(charge_grid, scenarios.solar[:, hour, None, None], points, actions)
        scores = np.where(legal, reward + scores[case_indices, charge_after], -np.inf).max(axis=2)
    return scores[np.arange(scenarios.count), scenarios.initial_charge]


def baseline_actions(name, env, legal, rng):
    points = env.scenarios.points[:, env.hour]
    if name == "random":
        utility = rng.uniform(size=points.shape)
    elif name == "greedy":
        utility = points
    elif name == "reserve":
        # Protect a fixed share of the battery through an expected deficit over the next six hours.
        near_harvest = env.scenarios.forecast[:, env.hour]
        remaining = HORIZON - env.hour - 1
        reserve = np.minimum(np.clip(8 - near_harvest, 1, 8), remaining)
        charge_after_now = env.charge[:, None] - COST + env.scenarios.solar[:, env.hour, None]
        enough_reserve = charge_after_now >= reserve[:, None]
        utility = np.where(enough_reserve, points, -np.inf)
        utility[:, 0] = 0
    else:
        raise ValueError(f"Unknown policy {name!r}")
    return np.where(legal, utility, -np.inf).argmax(axis=1)


@torch.inference_mode()
def rollout(scenarios, *, baseline=None, checkpoint=None, seed=703, trace=False):
    if (baseline is None) == (checkpoint is None):
        raise ValueError("Choose one baseline or one trained policy.")
    env = Observatory(scenarios, True if checkpoint is None else checkpoint["forecast"])
    rng = np.random.default_rng(seed)
    if checkpoint is not None:
        model = ActorCritic()
        model.load_state_dict(checkpoint["weights"])
        model.eval()
    total = np.zeros(scenarios.count, dtype=np.float64)
    capture = np.zeros_like(total)
    blackouts = np.zeros(scenarios.count, dtype=np.int64)
    transients = np.zeros_like(blackouts)
    timeline = []
    for hour in range(HORIZON):
        obs, legal = env.observation()
        if baseline is not None:
            action = baseline_actions(baseline, env, legal, rng)
        else:
            logits, _ = model(torch.from_numpy(obs), torch.from_numpy(legal))
            action = logits.argmax(dim=1).numpy()
        before = int(env.charge[0])
        reward, _, value, blackout = env.step(action)
        total += reward
        capture += value
        blackouts += blackout
        transients += action == 2
        if trace:
            timeline.append({"hour": hour + 1, "charge_before": before, "charge": int(env.charge[0]),
                             "solar": int(scenarios.solar[0, hour]), "action": ACTIONS[action[0]],
                             "blackout": bool(blackout[0]), "science": float(value[0]), "return": float(total[0])})
    return {"return": total, "science": capture, "blackouts": blackouts, "transients": transients, "timeline": timeline}


def summary(roll, ceiling):
    total, blackouts = roll["return"], roll["blackouts"]
    if np.any(total > ceiling + 1e-5):
        raise AssertionError("A policy exceeded the exact simulator ceiling.")
    return {"mean_return": float(total.mean()), "return_p10": float(np.quantile(total, .1)),
            "mean_science": float(roll["science"].mean()), "mean_blackout_hours": float(blackouts.mean()),
            "blackout_free": float((blackouts == 0).mean()), "mean_transients": float(roll["transients"].mean()),
            "mean_oracle_gap": float((ceiling - total).mean())}


def bootstrap_interval(delta, seed):
    rng = np.random.default_rng(seed)
    resampled = delta[rng.integers(len(delta), size=(2000, len(delta)))].mean(axis=1)
    return np.quantile(resampled, [.025, .975]).tolist()


def group_checkpoints(checkpoints):
    runs = {"forecast": {}, "no-forecast": {}}
    for checkpoint in checkpoints:
        arm = "forecast" if checkpoint["forecast"] else "no-forecast"
        seed = checkpoint["seed"]
        if seed in runs[arm]:
            raise ValueError(f"Duplicate seed {seed} in {arm}.")
        runs[arm][seed] = checkpoint
    if not runs["forecast"] or runs["forecast"].keys() != runs["no-forecast"].keys():
        raise ValueError("Provide matched seeds for both training arms.")
    return runs


def forecast_sweep(checkpoints, count, biases=DEFAULT_BIASES):
    """Intervene on the issued estimate and pair each return with the zero-bias mission."""
    biases = tuple(biases)
    if not biases or len(set(biases)) != len(biases) or not all(np.isfinite(biases)):
        raise ValueError("Provide distinct, finite forecast biases.")
    runs = group_checkpoints(checkpoints)
    seeds = sorted(runs["forecast"])
    scenario_seed = SCENARIO_SEEDS["long-storm"]
    scenarios = generate(count, scenario_seed, "long-storm")
    ceiling = oracle(scenarios)

    def run_arm(arm, mission):
        return [rollout(mission, checkpoint=runs[arm][seed]) for seed in seeds]

    def aggregate(rolls):
        return {key: float(np.mean([roll[key] for roll in rolls])) for key in ("return", "blackouts", "science")}

    def comparison(rolls, reference):
        interventions = np.stack([roll["return"] for roll in rolls])
        if np.any(interventions > ceiling + 1e-5):
            raise AssertionError("A policy exceeded the exact simulator ceiling.")
        delta = (interventions - reference).mean(axis=0)
        return {"mean_return_difference": float(delta.mean()),
                "paired_scenario_bootstrap_95pct": bootstrap_interval(delta, scenario_seed + 10)}

    reference = run_arm("forecast", scenarios)
    reference_returns = np.stack([roll["return"] for roll in reference])
    reserve = rollout(scenarios, baseline="reserve")
    no_forecast = aggregate(run_arm("no-forecast", scenarios))
    conditions = []
    for bias in sorted(biases):
        if bias == 0:
            forecast_rolls, reserve_roll = reference, reserve
        else:
            adjusted = np.clip(scenarios.forecast.astype(np.float64) + bias, 0, FORECAST_LIMIT).astype(np.float32)
            modified = replace(scenarios, forecast=adjusted)
            forecast_rolls = run_arm("forecast", modified)
            reserve_roll = rollout(modified, baseline="reserve")
        conditions.append({
            "bias": bias, "forecast_ppo": aggregate(forecast_rolls), "reserve": aggregate([reserve_roll]),
            "forecast_ppo_delta": comparison(forecast_rolls, reference_returns),
            "reserve_delta": comparison([reserve_roll], reserve["return"][None, :]),
        })
    return {"scenario_seed": scenario_seed, "scenarios": count, "training_seeds": seeds,
            "forecast_clip": [0, FORECAST_LIMIT], "no_forecast_ppo": no_forecast, "conditions": conditions}


def benchmark(checkpoints, count):
    runs = group_checkpoints(checkpoints)
    seeds = sorted(runs["forecast"])
    all_regimes = {}
    long_storm_returns = {}
    for regime, scenario_seed in SCENARIO_SEEDS.items():
        scenarios = generate(count, scenario_seed, regime)
        ceiling = oracle(scenarios)
        traces = {}
        baselines = {}
        totals = {}
        for name in BASELINES:
            roll = rollout(scenarios, baseline=name, trace=name == "reserve")
            baselines[name] = summary(roll, ceiling)
            totals[name] = roll["return"][None, :]
            if name == "reserve":
                traces[name] = roll["timeline"]
        learned = {}
        for name, checkpoints_by_seed in runs.items():
            table = {}
            episode_returns = []
            for seed in seeds:
                roll = rollout(scenarios, checkpoint=checkpoints_by_seed[seed], trace=seed == seeds[0])
                table[str(seed)] = summary(roll, ceiling)
                episode_returns.append(roll["return"])
                if seed == seeds[0]:
                    traces[name] = roll["timeline"]
            averaged = {key: float(np.mean([row[key] for row in table.values()])) for key in next(iter(table.values()))}
            score_by_seed = [row["mean_return"] for row in table.values()]
            learned[name] = {"mean_over_seeds": averaged, "return_min_max": [min(score_by_seed), max(score_by_seed)],
                             "by_training_seed": table}
            totals[name] = np.stack(episode_returns)
        paired = totals["forecast"] - totals["no-forecast"]
        regime_report = {"scenario_seed": scenario_seed, "scenarios": count, "oracle_mean_return": float(ceiling.mean()),
                         "baselines": baselines, "learned": learned, "forecast_minus_no_forecast": {
                             "mean_return_difference": float(paired.mean()),
                             "paired_scenario_bootstrap_95pct": bootstrap_interval(paired.mean(axis=0), scenario_seed + 10),
                             "return_difference_by_training_seed": paired.mean(axis=1).tolist(),
                         }, "example_timelines": traces}
        if regime == "long-storm":
            long_storm_returns = totals
        if regime == "false-clear":
            regime_report["false_clear_minus_long_storm"] = {}
            for name, values in totals.items():
                delta = (values - long_storm_returns[name]).mean(axis=0)
                regime_report["false_clear_minus_long_storm"][name] = {
                    "mean_return_difference": float(delta.mean()),
                    "paired_scenario_bootstrap_95pct": bootstrap_interval(delta, scenario_seed + 11),
                }
        all_regimes[regime] = regime_report
    metadata = {arm: {str(seed): {key: record[key] for key in ("config", "history")} for seed, record in records.items()}
                for arm, records in runs.items()}
    return {"schema_version": 1, "training_seeds": seeds, "training": metadata,
            "torch_version": str(torch.__version__), "numpy_version": np.__version__, "regimes": all_regimes}
