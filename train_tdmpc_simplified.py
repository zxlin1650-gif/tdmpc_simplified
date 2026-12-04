import argparse
import copy
import csv
import random
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from encoder import Encoder
from dynamics import LatentDynamics
from reward_model import RewardModel
from value_model import ValueModel
from replay_buffer import ReplayBuffer
from rollout import latent_rollout
from planner import RandomShootingPlanner


def make_models(device):
    return nn.ModuleDict({
        "encoder": Encoder(),
        "dynamics": LatentDynamics(),
        "reward": RewardModel(),
        "value": ValueModel(),
    }).to(device)


def update_models(
    models,
    target,
    optimizer,
    batch,
    action_low,
    action_high,
    gamma,
    tau,
    num_target_actions,
):
    observations = batch["obs"]
    actions = batch["actions"]
    rewards = batch["rewards"]
    terminated = batch["terminated"]

    batch_size, horizon, action_dim = actions.shape

    # 构造不参与反向传播的训练目标。
    with torch.no_grad():
        target_z = target["encoder"](observations)
        next_z = target_z[:, 1:]

        # 在每个真实下一状态下采样 K 个候选动作。
        # [B, H, K, A]
        candidates = torch.rand(
            batch_size,
            horizon,
            num_target_actions,
            action_dim,
            device=observations.device,
        )
        candidates = action_low + candidates * (
            action_high - action_low
        )

        # [B, H, K, latent_dim]
        expanded_next_z = next_z.unsqueeze(2).expand(
            -1, -1, num_target_actions, -1
        )

        candidate_q = target["value"](
            expanded_next_z,
            candidates,
        )

        # [B, H, 1]
        best_next_q = candidate_q.max(dim=2).values

        # 时间截断仍 bootstrap；任务终止不 bootstrap。
        q_targets = (
            rewards
            + gamma * (1.0 - terminated) * best_next_q
        )

    # 只有起点来自在线 encoder。
    initial_z = models["encoder"](observations[:, 0])

    rollout = latent_rollout(
        models["dynamics"],
        models["reward"],
        initial_z,
        actions,
    )

    predicted_latents = rollout["latents"]
    predicted_rewards = rollout["rewards"]

    # 在模型预测的轨迹上学习 Q。
    predicted_q = models["value"](
        predicted_latents[:, :-1],
        actions,
    )

    consistency_loss = F.mse_loss(
        predicted_latents[:, 1:],
        target_z[:, 1:],
    )
    reward_loss = F.mse_loss(
        predicted_rewards,
        rewards,
    )
    q_loss = F.mse_loss(
        predicted_q,
        q_targets,
    )

    loss = (
        2.0 * consistency_loss
        + reward_loss
        + 0.1 * q_loss
    )

    if not torch.isfinite(loss).item():
        raise RuntimeError("Training loss is NaN or infinity")

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    nn.utils.clip_grad_norm_(
        models.parameters(),
        max_norm=10.0,
        error_if_nonfinite=True,
    )
    optimizer.step()

    # EMA 更新目标网络。
    with torch.no_grad():
        for online_param, target_param in zip(
            models.parameters(),
            target.parameters(),
        ):
            target_param.lerp_(online_param, tau)

    return {
        "loss": loss.item(),
        "consistency": consistency_loss.item(),
        "reward": reward_loss.item(),
        "q": q_loss.item(),
    }


def evaluate(planner, episodes, seed):
    """单独的评估环境，不把评估数据写入 replay buffer。"""
    env = gym.make("Pendulum-v1")
    returns = []

    for episode in range(episodes):
        episode_seed = seed + episode
        obs, info = env.reset(seed=episode_seed)
        env.action_space.seed(episode_seed)

        total_reward = 0.0

        while True:
            if planner is None:
                action = env.action_space.sample()
            else:
                action = planner.plan(obs)

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)

            if terminated or truncated:
                break

        returns.append(total_reward)

    env.close()
    return float(np.mean(returns)), float(np.std(returns))


def save_checkpoint(path, models, args, step, eval_return):
    # 此 checkpoint 用于加载评估，暂不支持断点续训。
    torch.save({
        "models": models.state_dict(),
        "config": vars(args),
        "step": step,
        "eval_return": eval_return,
    }, path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=str, default="runs/seed0")

    parser.add_argument("--start-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-horizon", type=int, default=3)

    parser.add_argument("--plan-horizon", type=int, default=5)
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--target-actions", type=int, default=32)

    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=3e-4)

    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--eval-episodes", type=int, default=3)

    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be positive")
    if not 1 <= args.train_horizon <= 200:
        parser.error("--train-horizon must be between 1 and 200")
    if args.start_steps < args.train_horizon:
        parser.error("--start-steps must be >= --train-horizon")
    if min(
        args.batch_size,
        args.target_actions,
        args.log_every,
        args.eval_every,
        args.eval_episodes,
    ) < 1:
        parser.error("Batch, sampling, logging and evaluation counts must be positive")
    if not 0 <= args.tau <= 1:
        parser.error("--tau must be between 0 and 1")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 小网络避免 CPU 线程过多带来的额外开销。
    torch.set_num_threads(1)

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Device:", device)
    print("Output directory:", output_dir.resolve())

    env = gym.make("Pendulum-v1")
    env.action_space.seed(args.seed)

    models = make_models(device)
    target = copy.deepcopy(models)
    target.requires_grad_(False)
    target.eval()

    optimizer = torch.optim.Adam(
        models.parameters(),
        lr=args.lr,
    )

    action_low = torch.as_tensor(
        env.action_space.low,
        dtype=torch.float32,
        device=device,
    )
    action_high = torch.as_tensor(
        env.action_space.high,
        dtype=torch.float32,
        device=device,
    )

    buffer = ReplayBuffer(
        obs_dim=3,
        action_dim=1,
        capacity=100_000,
        device=device,
        seed=args.seed,
    )

    planner = RandomShootingPlanner(
        encoder=models["encoder"],
        dynamics=models["dynamics"],
        reward_model=models["reward"],
        value_model=models["value"],
        action_low=env.action_space.low,
        action_high=env.action_space.high,
        horizon=args.plan_horizon,
        num_samples=args.num_samples,
        gamma=args.gamma,
    )

    eval_seed = 10_000 + args.seed

    random_mean, random_std = evaluate(
        planner=None,
        episodes=args.eval_episodes,
        seed=eval_seed,
    )
    print(
        f"Random baseline: {random_mean:.1f} "
        f"+/- {random_std:.1f}"
    )

    best_return = -float("inf")
    obs, info = env.reset(seed=args.seed)

    episode_return = 0.0
    metrics = None

    with (
        open(output_dir / "train.csv", "w", newline="") as train_file,
        open(output_dir / "eval.csv", "w", newline="") as eval_file,
    ):
        train_writer = csv.writer(train_file)
        eval_writer = csv.writer(eval_file)

        train_writer.writerow([
            "step", "loss", "consistency", "reward", "q"
        ])
        eval_writer.writerow([
            "step", "agent", "mean_return", "std_return"
        ])
        eval_writer.writerow([
            0, "random", random_mean, random_std
        ])
        eval_file.flush()

        for step in range(1, args.steps + 1):
            # 先随机收集数据，再使用规划器。
            if step <= args.start_steps:
                action = env.action_space.sample()
            else:
                action = planner.plan(obs)

            next_obs, reward, terminated, truncated, info = env.step(action)

            buffer.add(
                obs,
                action,
                reward,
                next_obs,
                terminated,
                truncated,
            )

            episode_return += float(reward)

            if terminated or truncated:
                print(
                    f"step={step} "
                    f"train_episode_return={episode_return:.1f}"
                )
                obs, info = env.reset()
                episode_return = 0.0
            else:
                obs = next_obs

            # 每个环境步进行一次参数更新。
            if step >= args.start_steps:
                batch = buffer.sample(
                    batch_size=args.batch_size,
                    horizon=args.train_horizon,
                )

                metrics = update_models(
                    models,
                    target,
                    optimizer,
                    batch,
                    action_low,
                    action_high,
                    args.gamma,
                    args.tau,
                    args.target_actions,
                )

            if step % args.log_every == 0:
                if metrics is None:
                    print(
                        f"step={step} collecting random data; "
                        f"buffer={len(buffer)}"
                    )
                else:
                    train_writer.writerow([
                        step,
                        metrics["loss"],
                        metrics["consistency"],
                        metrics["reward"],
                        metrics["q"],
                    ])
                    train_file.flush()

                    print(
                        f"step={step} "
                        f"loss={metrics['loss']:.3f} "
                        f"consistency={metrics['consistency']:.3f} "
                        f"reward={metrics['reward']:.3f} "
                        f"q={metrics['q']:.3f}"
                    )

            if (
                step % args.eval_every == 0
                or step == args.steps
            ):
                models.eval()

                mean_return, std_return = evaluate(
                    planner=planner,
                    episodes=args.eval_episodes,
                    seed=eval_seed,
                )

                models.train()

                eval_writer.writerow([
                    step, "planner", mean_return, std_return
                ])
                eval_file.flush()

                print(
                    f"EVAL step={step} "
                    f"return={mean_return:.1f} "
                    f"+/- {std_return:.1f}"
                )

                save_checkpoint(
                    output_dir / "last.pt",
                    models,
                    args,
                    step,
                    mean_return,
                )

                if mean_return > best_return:
                    best_return = mean_return

                    save_checkpoint(
                        output_dir / "best.pt",
                        models,
                        args,
                        step,
                        mean_return,
                    )

    env.close()
    print("Training finished.")
    print("Best evaluation return:", round(best_return, 1))


if __name__ == "__main__":
    main()