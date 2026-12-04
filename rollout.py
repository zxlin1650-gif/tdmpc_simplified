import torch


def latent_rollout(
    dynamics,
    reward_model,
    initial_z,
    actions,
):
    """
    在 latent 空间中连续预测。

    参数：
        initial_z: [B, latent_dim]
        actions:   [B, H, action_dim]

    返回：
        latents:   [B, H+1, latent_dim]
        rewards:   [B, H, 1]
    """
    if initial_z.ndim != 2:
        raise ValueError("initial_z must have shape [B, latent_dim]")

    if actions.ndim != 3:
        raise ValueError("actions must have shape [B, H, action_dim]")

    if initial_z.shape[0] != actions.shape[0]:
        raise ValueError("Batch sizes must match")

    horizon = actions.shape[1]

    if horizon < 1:
        raise ValueError("horizon must be at least 1")

    z = initial_z
    latents = [z]
    rewards = []

    for t in range(horizon):
        action = actions[:, t]

        # 奖励对应动作执行前的状态。
        predicted_reward = reward_model(z, action)

        # 下一步继续使用这个预测结果。
        z = dynamics(z, action)

        rewards.append(predicted_reward)
        latents.append(z)

    return {
        "latents": torch.stack(latents, dim=1),
        "rewards": torch.stack(rewards, dim=1),
    }


def smoke_test():
    from torch import nn

    class ToyDynamics(nn.Module):
        def forward(self, z, action):
            return z + action

    class ToyReward(nn.Module):
        def forward(self, z, action):
            return -(z.square() + action.square()).sum(
                dim=-1,
                keepdim=True,
            )

    # 用答案已知的简单模型检查递推和奖励时间对齐。
    initial_z = torch.tensor([[0.0]])
    actions = torch.tensor([[[1.0], [2.0], [3.0]]])

    result = latent_rollout(
        ToyDynamics(),
        ToyReward(),
        initial_z,
        actions,
    )

    expected_latents = torch.tensor(
        [[[0.0], [1.0], [3.0], [6.0]]]
    )
    expected_rewards = torch.tensor(
        [[[-1.0], [-5.0], [-18.0]]]
    )

    assert torch.allclose(result["latents"], expected_latents)
    assert torch.allclose(result["rewards"], expected_rewards)

    print("Toy latents:", result["latents"].flatten().tolist())
    print("Toy rewards:", result["rewards"].flatten().tolist())
    print("Recursion and reward alignment checks passed.")

    # 再检查与我们已经编写的神经网络是否兼容。
    from encoder import Encoder
    from dynamics import LatentDynamics
    from reward_model import RewardModel

    torch.manual_seed(0)

    encoder = Encoder()
    dynamics = LatentDynamics()
    reward_model = RewardModel()

    # 摆杆直立、角速度为零，复制成一批输入。
    obs = torch.tensor([[1.0, 0.0, 0.0]]).repeat(4, 1)
    action_sequences = torch.zeros(4, 5, 1)

    with torch.no_grad():
        initial_z = encoder(obs)

        result = latent_rollout(
            dynamics,
            reward_model,
            initial_z,
            action_sequences,
        )

    assert result["latents"].shape == (4, 6, 16)
    assert result["rewards"].shape == (4, 5, 1)
    assert torch.isfinite(result["latents"]).all()
    assert torch.isfinite(result["rewards"]).all()

    print("Neural latents:", tuple(result["latents"].shape))
    print("Neural rewards:", tuple(result["rewards"].shape))
    print("Rollout checks passed.")


if __name__ == "__main__":
    smoke_test()