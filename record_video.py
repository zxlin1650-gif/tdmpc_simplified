import os

# 不创建桌面窗口，直接生成图像。
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import argparse
import json
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import torch

from train_tdmpc_simplified import make_models
from planner import RandomShootingPlanner


def record_episode(planner, seed, output_path):
    env = gym.make(
        "Pendulum-v1",
        render_mode="rgb_array",
    )

    obs, info = env.reset(seed=seed)
    env.action_space.seed(seed)
    torch.manual_seed(seed)

    total_reward = 0.0
    length = 0
    fps = env.metadata.get("render_fps", 30)

    try:
        with imageio.get_writer(
            str(output_path),
            fps=fps,
            codec="libx264",
        ) as writer:
            # 保存动作执行前的初始画面。
            writer.append_data(env.render())

            while True:
                if planner is None:
                    action = env.action_space.sample()
                else:
                    action = planner.plan(obs)

                obs, reward, terminated, truncated, info = env.step(
                    action
                )

                total_reward += float(reward)
                length += 1
                writer.append_data(env.render())

                if terminated or truncated:
                    break
    finally:
        env.close()

    return {
        "environment_seed": seed,
        "return": total_reward,
        "episode_length": length,
        "fps": fps,
        "video": output_path.name,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=25000)
    parser.add_argument("--out", default="videos/demo_seed25000")
    args = parser.parse_args()

    torch.set_num_threads(1)
    device = torch.device("cpu")

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True,
    )
    config = checkpoint["config"]

    models = make_models(device)
    models.load_state_dict(checkpoint["models"])
    models.eval()

    # 临时环境仅用于读取动作上下界。
    env = gym.make("Pendulum-v1")

    planner = RandomShootingPlanner(
        encoder=models["encoder"],
        dynamics=models["dynamics"],
        reward_model=models["reward"],
        value_model=models["value"],
        action_low=env.action_space.low,
        action_high=env.action_space.high,
        horizon=config["plan_horizon"],
        num_samples=config["num_samples"],
        gamma=config["gamma"],
    )
    env.close()

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    random_result = record_episode(
        planner=None,
        seed=args.seed,
        output_path=output_dir / "random_policy.mp4",
    )

    learned_result = record_episode(
        planner=planner,
        seed=args.seed,
        output_path=output_dir / "learned_policy.mp4",
    )

    metadata = {
        "environment": "Pendulum-v1",
        "device": "cpu",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "training_seed": config["seed"],
        "checkpoint_step": checkpoint["step"],
        "planning_horizon": config["plan_horizon"],
        "candidate_sequences": config["num_samples"],
        "terminal_q_enabled": True,
        "random_policy": random_result,
        "learned_policy": learned_result,
    }

    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("Training seed:", config["seed"])
    print("Checkpoint step:", checkpoint["step"])
    print("Environment seed:", args.seed)
    print("Random return:", round(random_result["return"], 2))
    print("Learned return:", round(learned_result["return"], 2))
    print("Random episode length:", random_result["episode_length"])
    print("Learned episode length:", learned_result["episode_length"])
    print("Videos saved to:", output_dir.resolve())
    print("Recording finished.")


if __name__ == "__main__":
    main()