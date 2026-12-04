import torch
from torch import nn


class ValueModel(nn.Module):
    """动作价值函数 Q(z, action)，输出折扣累计奖励估计。"""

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

    model = ValueModel()

    # 一批 latent 和动作。
    z = torch.randn(32, 16)
    action = torch.linspace(-2.0, 2.0, steps=32).unsqueeze(-1)

    predicted_q = model(z, action)

    assert predicted_q.shape == (32, 1)
    assert torch.isfinite(predicted_q).all()

    print("Q batch:", tuple(predicted_q.shape))

    # 带时间维度的输入。
    z_sequence = torch.randn(32, 5, 16)
    action_sequence = torch.zeros(32, 5, 1)

    q_sequence = model(z_sequence, action_sequence)

    assert q_sequence.shape == (32, 5, 1)
    print("Q sequence:", tuple(q_sequence.shape))

    # 单个 latent 和动作。
    single_q = model(z[0], action[0])

    assert single_q.shape == (1,)
    print("Single Q:", tuple(single_q.shape))

    # 占位目标只用于检查梯度，不是正式的 TD 目标。
    target = torch.full_like(predicted_q, -10.0)
    check_loss = (predicted_q - target).square().mean()
    check_loss.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name

    assert model.net[0].weight.grad.abs().sum().item() > 0

    print("Gradient check passed.")
    print("Value model checks passed.")


if __name__ == "__main__":
    smoke_test()