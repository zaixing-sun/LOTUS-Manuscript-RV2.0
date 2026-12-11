#!/usr/bin/env python3
"""Train the LATOA actor and critic using the RV2.0 A2C settings."""

from argparse import ArgumentParser
from pathlib import Path

from stable_baselines3 import A2C
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn

from latoa_env import LATOATrainingEnv


ROLLOUT_LENGTH = 64
TRAINING_STEPS = 4_000_000


def learning_rate(progress_remaining):
    return progress_remaining * 7e-4


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="New directory for the A2C model and progress CSV"
    )
    parser.add_argument("--edge-nodes", type=int, default=8)
    parser.add_argument("--cloud-nodes", type=int, default=4)
    parser.add_argument("--tasks", type=int, default=3000, help="Tasks per training episode")
    parser.add_argument("--steps", type=int, default=TRAINING_STEPS, help="Requested training timesteps")
    parser.add_argument("--seed", type=int, help="Optional Python, NumPy, and PyTorch seed")
    parser.add_argument("--device", default="auto", help="PyTorch device (for example, cpu or cuda)")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    def make_env():
        return Monitor(LATOATrainingEnv(args.edge_nodes, args.cloud_nodes, args.tasks))

    env = DummyVecEnv([make_env])
    try:
        args.output.mkdir(parents=True)
        model = A2C(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            n_steps=ROLLOUT_LENGTH,
            gamma=0.99,
            gae_lambda=1.0,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            use_rms_prop=True,
            policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}, "activation_fn": nn.Tanh},
            seed=args.seed,
            device=args.device,
        )
        model.lotus_topology = (args.edge_nodes, args.cloud_nodes)
        model.set_logger(configure(str(args.output), ["stdout", "csv"]))
        model.learn(total_timesteps=args.steps, log_interval=1)
        model.save(args.output / "model.zip")
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
