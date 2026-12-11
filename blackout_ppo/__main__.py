"""Command line entry point for real training and paired benchmarking."""

import argparse
import json
import math
from pathlib import Path

import torch

from .agent import Config, train
from .evaluation import DEFAULT_BIASES, benchmark, forecast_sweep
from .report import write_report


def positive(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return value


def main():
    parser = argparse.ArgumentParser(description="Train PPO to operate a solar-powered observatory.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train forecast and no-forecast policies on matched seeds")
    training.add_argument("--seeds", type=int, nargs="+", default=[41, 73, 107])
    training.add_argument("--updates", type=positive, default=Config.updates)
    training.add_argument("--output", type=Path, default=Path("runs/policies"))
    evaluation = commands.add_parser("benchmark", help="evaluate checkpoints on matched held-out scenario seeds")
    evaluation.add_argument("--checkpoints", type=Path, default=Path("artifacts/policies"))
    evaluation.add_argument("--episodes", type=positive, default=192)
    evaluation.add_argument("--json", type=Path, default=Path("runs/benchmark.json"))
    evaluation.add_argument("--html", type=Path, default=Path("runs/lab.html"))
    sensitivity = commands.add_parser("sweep", help="stress-test constant forecast bias on the same missions")
    sensitivity.add_argument("--checkpoints", type=Path, default=Path("artifacts/policies"))
    sensitivity.add_argument("--episodes", type=positive, default=192)
    sensitivity.add_argument("--biases", type=float, nargs="+", default=DEFAULT_BIASES)
    sensitivity.add_argument("--json", type=Path, default=Path("runs/forecast-sensitivity.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
            parser.error("Use distinct seeds from 0 to 2^32 - 1.")
        args.output.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            for forecast in (True, False):
                destination = args.output / f"policy-{seed}-{int(forecast)}.pt"
                temporary = destination.with_suffix(".tmp")
                torch.save(train(Config(updates=args.updates), seed, forecast), temporary)
                temporary.replace(destination)
                print(f"Saved {destination}")
        return
    paths = sorted(args.checkpoints.glob("policy-*.pt"))
    if not paths:
        parser.error(f"No checkpoints found in {args.checkpoints}.")
    if args.command == "benchmark" and args.json.resolve() == args.html.resolve():
        parser.error("JSON and HTML output paths must differ.")
    if args.command == "sweep" and (len(set(args.biases)) != len(args.biases) or not all(map(math.isfinite, args.biases))):
        parser.error("Provide distinct, finite forecast biases.")
    outputs = [args.json] if args.command == "sweep" else [args.json, args.html]
    if {path.resolve() for path in paths} & {path.resolve() for path in outputs}:
        parser.error("Report paths must differ from checkpoint paths.")
    checkpoints = [torch.load(path, weights_only=True, map_location="cpu") for path in paths]
    result = (forecast_sweep(checkpoints, args.episodes, args.biases) if args.command == "sweep"
              else benchmark(checkpoints, args.episodes))
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.command == "sweep":
        print(f"{'Bias':>6} {'Forecast return':>16} {'Delta vs zero':>14} {'Reserve return':>15}")
        for row in result["conditions"]:
            print(f"{row['bias']:6g} {row['forecast_ppo']['return']:16.2f} "
                  f"{row['forecast_ppo_delta']['mean_return_difference']:14.2f} {row['reserve']['return']:15.2f}")
        print(f"Saved {args.json}")
        return
    write_report(result, args.html)
    print(f"{'Regime':15} {'Random':>8} {'Greedy':>8} {'Reserve':>8} {'Forecast':>10} {'No forecast':>12} {'Oracle':>8}")
    for regime, data in result["regimes"].items():
        scores = [f"{row['mean_return']:8.1f}" for row in data["baselines"].values()]
        learned = [row["mean_over_seeds"]["mean_return"] for row in data["learned"].values()]
        print(f"{regime:15} {' '.join(scores)} {learned[0]:10.1f} {learned[1]:12.1f} {data['oracle_mean_return']:8.1f}")
    print(f"Saved {args.json} and {args.html}")


if __name__ == "__main__":
    main()
