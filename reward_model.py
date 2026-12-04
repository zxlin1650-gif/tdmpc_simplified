import torch
from torch import nn


class RewardModel(nn.Module):
    """根据当前 latent 和动作预测一步奖励。"""

    def __init__(
        self,
        latent_dim=16,
        action_dim=1,
        hidden_dim=64,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z, action):
        x = torch.cat([z, action], dim=-1)
        return self.net(x)


def smoke_test():
    torch.manual_seed(0)

    model = RewardModel()

    # 一批状态与动作。
    z = torch.randn(32, 16)
    action = torch.linspace(-2.0, 2.0, steps=32).unsqueeze(-1)

    predicted_reward = model(z, action)

    assert predicted_reward.shape == (32, 1)
    assert torch.isfinite(predicted_reward).all()

    print("Reward batch:", tuple(predicted_reward.shape))

    # 带时间维度的输入。
    z_sequence = torch.randn(32, 5, 16)
    action_sequence = torch.zeros(32, 5, 1)

    predicted_sequence = model(z_sequence, action_sequence)

    assert predicted_sequence.shape == (32, 5, 1)
    print("Reward sequence:", tuple(predicted_sequence.shape))

    # 单个状态与动作。
    single_reward = model(z[0], action[0])

    assert single_reward.shape == (1,)
    print("Single reward:", tuple(single_reward.shape))

    # 占位目标仅用于检查反向传播。
    target = torch.full_like(predicted_reward, -1.0)
    check_loss = (predicted_reward - target).square().mean()
    check_loss.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name

    assert model.net[0].weight.grad.abs().sum().item() > 0

    print("Gradient check passed.")
    print("Reward model checks passed.")


if __name__ == "__main__":
    smoke_test()