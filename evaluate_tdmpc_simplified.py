import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from train_tdmpc_simplified import make_models
from planner import RandomShootingPlanner


class ZeroTerminalValue(torch.nn.Module):
    """消融实验：令规划评分中的末端 Q 恒为零。"""

    def forward(self, z, action):
        return z.new_zeros((*z.shape[:-1], 1))

def run_episode(env, planner, seed):
    obs, info = env.reset(seed=seed)
    env.action_space.seed(seed)

    # 固定该回合规划器的动作采样随机性。
    torch.manual_seed(seed)

    total_reward = 0.0
    length = 0

    while True:
        if planner is None:
            action = env.action_space.sample()
        else:
            action = planner.plan(obs)

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += float(reward)
        length += 1

        if terminated or truncated:
            return total_reward, length


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=str, default=None)

    parser.add_argument(
        "--no-terminal-value",
        action="store_true",
        help="Evaluate planning without terminal Q",
    )
    
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be positive")

    torch.set_num_threads(1)

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    checkpoint_path = Path(args.checkpoint)

    # 加载我们自己训练并保存的 checkpoint。
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    config = checkpoint["config"]

    models = make_models(device)
    models.load_state_dict(checkpoint["models"])
    models.eval()

    env = gym.make("Pendulum-v1")

    if args.no_terminal_value:
        planning_value = ZeroTerminalValue().to(device)
    else:
        planning_value = models["value"]

    print("Terminal Q enabled:", not args.no_terminal_value)

    # 使用训练时相同的规划设置。
    planner = RandomShootingPlanner(
        encoder=models["encoder"],
        dynamics=models["dynamics"],
        reward_model=models["reward"],
        value_model=planning_value,
        action_low=env.action_space.low,
        action_high=env.action_space.high,
        horizon=config["plan_horizon"],
        num_samples=config["num_samples"],
        gamma=config["gamma"],
    )

    if args.out is None:
        output_path = checkpoint_path.parent / (
            f"{checkpoint_path.stem}_test_seed{args.seed}"
            f"_n{args.episodes}.csv"
        )
    else:
        output_path = Path(args.out)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Device:", device)
    print("Checkpoint:", checkpoint_path.resolve())
    print("Training step:", checkpoint["step"])
    print("Planning horizon:", config["plan_horizon"])
    print("Candidate sequences:", config["num_samples"])

    random_returns = []
    planner_returns = []

    with open(output_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "episode",
            "seed",
            "random_return",
            "planner_return",
            "difference",
            "random_length",
            "planner_length",
        ])

        for episode in range(args.episodes):
            seed = args.seed + episode

            random_return, random_length = run_episode(
                env, planner=None, seed=seed
            )
            planner_return, planner_length = run_episode(
                env, planner=planner, seed=seed
            )

            random_returns.append(random_return)
            planner_returns.append(planner_return)

            difference = planner_return - random_return

            writer.writerow([
                episode + 1,
                seed,
                random_return,
                planner_return,
                difference,
                random_length,
                planner_length,
            ])
            file.flush()

            print(
                f"episode={episode + 1:02d} "
                f"random={random_return:.1f} "
                f"planner={planner_return:.1f} "
                f"diff={difference:+.1f}"
            )

    env.close()

    random_returns = np.asarray(random_returns)
    planner_returns = np.asarray(planner_returns)

    print()
    print(
        f"Random return: {random_returns.mean():.1f} "
        f"+/- {random_returns.std():.1f}"
    )
    print(
        f"Planner return: {planner_returns.mean():.1f} "
        f"+/- {planner_returns.std():.1f}"
    )
    print(
        "Mean paired difference:",
        f"{(planner_returns - random_returns).mean():+.1f}",
    )
    print("Evaluation CSV:", output_path.resolve())
    print("Evaluation finished.")


if __name__ == "__main__":
    main()