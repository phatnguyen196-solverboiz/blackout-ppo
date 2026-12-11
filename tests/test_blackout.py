from functools import lru_cache
import unittest

import numpy as np
import torch

from blackout_ppo.agent import ActorCritic, Collector, Config, generalized_advantage, train
from blackout_ppo.environment import CAPACITY, COST, HORIZON, Observatory, Scenarios, generate
from blackout_ppo.evaluation import SCENARIO_SEEDS, benchmark, forecast_sweep, oracle, rollout


class ObservatoryTests(unittest.TestCase):
    def test_corrupted_forecast_reuses_identical_physical_trajectories(self):
        seed = SCENARIO_SEEDS["long-storm"]
        ordinary = generate(8, seed, "long-storm")
        biased = generate(8, seed, "false-clear")
        for field in ("solar", "points", "initial_charge"):
            np.testing.assert_array_equal(getattr(ordinary, field), getattr(biased, field))
        self.assertTrue(np.all(biased.forecast >= ordinary.forecast))
        self.assertTrue(np.any(biased.forecast > ordinary.forecast))

    def test_action_uses_charge_before_sunlight_arrives(self):
        solar = np.full((1, HORIZON), 5)
        points = np.full((1, HORIZON, 3), 2, dtype=np.float32)
        points[:, :, 0] = 0
        world = Scenarios(solar, solar, points, np.array([0]))
        env = Observatory(world)
        legal = env.observation()[1]
        np.testing.assert_array_equal(legal, [[True, False, False]])
        with self.assertRaises(ValueError):
            env.step([2])
        reward, terminated, science, blackout = env.step([0])
        self.assertFalse(terminated)
        self.assertEqual(reward[0], -5)
        self.assertEqual(science[0], 0)
        self.assertTrue(blackout[0])
        self.assertEqual(env.charge[0], 5)

    def test_oracle_matches_independent_recursive_search(self):
        cases = generate(2, 28, "long-storm")
        actual_ceiling = oracle(cases)
        for case in range(cases.count):
            @lru_cache(None)
            def expected(t, charge):
                if t == HORIZON:
                    return 0.0
                options = []
                for action in range(3):
                    points = float(cases.points[case, t, action])
                    if action and (charge < COST[action] or points == 0):
                        continue
                    after = max(charge - int(COST[action]), 0) + int(cases.solar[case, t])
                    options.append(points - (5 if charge == 0 else 0) + expected(t + 1, min(CAPACITY, after)))
                return max(options)
            self.assertAlmostEqual(actual_ceiling[case], expected(0, int(cases.initial_charge[case])))
        self.assertTrue(np.all(rollout(cases, baseline="greedy")["return"] <= actual_ceiling))


class PPOTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_gae_bootstraps_time_limits_but_stops_both_boundary_traces(self):
        reward = torch.tensor([[2., 2.], [7., 7.]])
        value = torch.tensor([[1., 1.], [1., 1.]])
        next_value = torch.tensor([[5., 5.], [3., 3.]])
        terminated = torch.tensor([[True, False], [False, False]])
        truncated = torch.tensor([[False, True], [False, False]])
        advantage, target = generalized_advantage(reward, value, next_value, terminated, truncated, .9, 1.)
        torch.testing.assert_close(advantage, torch.tensor([[1., 5.5], [8.7, 8.7]]))
        torch.testing.assert_close(target, advantage + value)

    def test_gae_keeps_unbroken_trace_across_a_rollout_fragment(self):
        reward = torch.ones((2, 1))
        value = torch.zeros_like(reward)
        next_value = torch.tensor([[0.], [2.]])
        mask = torch.zeros_like(reward, dtype=torch.bool)
        advantage, _ = generalized_advantage(reward, value, next_value, mask, mask, .5, 1.)
        torch.testing.assert_close(advantage, torch.tensor([[2.], [2.]]))

    def test_action_mask_and_rollout_reset(self):
        model = ActorCritic()
        allowed = torch.tensor([[True, False, False]])
        logits, _ = model(torch.zeros((1, 10)), allowed)
        torch.testing.assert_close(logits.softmax(dim=1), torch.tensor([[1., 0., 0.]]))
        collector = Collector(51, Config(environments=3, horizon=2), True)
        collector.env.hour = HORIZON - 1
        rows = collector.take(model)
        self.assertEqual(collector.env.hour, 1)
        self.assertEqual(len(rows[0]), 6)
        self.assertTrue(torch.isfinite(rows[-1]).all())

    def test_small_train_and_evaluate_jobs_change_model_weights(self):
        config = Config(updates=1, environments=4, horizon=6, epochs=1, minibatch=24)
        torch.manual_seed(30)
        initial_parameters = ActorCritic().state_dict()
        trained = train(config, 30, True)
        ablation = train(config, 30, False)
        self.assertTrue(any(not torch.equal(initial_parameters[key], value) for key, value in trained["weights"].items()))
        result = benchmark([trained, ablation], 5)
        controlled = result["regimes"]["false-clear"]["false_clear_minus_long_storm"]
        self.assertEqual(controlled["no-forecast"]["mean_return_difference"], 0)
        self.assertEqual(controlled["greedy"]["mean_return_difference"], 0)
        sweep = forecast_sweep([trained, ablation], 5, (-8, 0, 12))
        self.assertEqual([point["bias"] for point in sweep["conditions"]], [-8, 0, 12])
        neutral = sweep["conditions"][1]
        long_storm = result["regimes"]["long-storm"]["learned"]
        self.assertEqual(neutral["forecast_ppo"]["return"], long_storm["forecast"]["mean_over_seeds"]["mean_return"])
        self.assertEqual(sweep["no_forecast_ppo"]["return"], long_storm["no-forecast"]["mean_over_seeds"]["mean_return"])
        self.assertEqual(neutral["forecast_ppo_delta"]["paired_scenario_bootstrap_95pct"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
