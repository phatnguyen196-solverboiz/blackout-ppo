"""Command line entry point for real training and paired benchmarking."""

import argparse
import json
from pathlib import Path

import torch

from .agent import Config, train
from .evaluation import benchmark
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
    if args.json.resolve() == args.html.resolve():
        parser.error("JSON and HTML output paths must differ.")
    checkpoints = [torch.load(path, weights_only=True, map_location="cpu") for path in paths]
    result = benchmark(checkpoints, args.episodes)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_report(result, args.html)
    print(f"{'Regime':15} {'Random':>8} {'Greedy':>8} {'Reserve':>8} {'Forecast':>10} {'No forecast':>12} {'Oracle':>8}")
    for regime, data in result["regimes"].items():
        scores = [f"{row['mean_return']:8.1f}" for row in data["baselines"].values()]
        learned = [row["mean_over_seeds"]["mean_return"] for row in data["learned"].values()]
        print(f"{regime:15} {' '.join(scores)} {learned[0]:10.1f} {learned[1]:12.1f} {data['oracle_mean_return']:8.1f}")
    print(f"Saved {args.json} and {args.html}")


if __name__ == "__main__":
    main()
