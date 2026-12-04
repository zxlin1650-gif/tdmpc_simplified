import torch
from torch import nn


class LatentDynamics(nn.Module):
    """根据当前 latent 和动作，预测下一时刻的 latent。"""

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
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z, action):
        # 保留 batch、时间等维度，只拼接最后的特征维度。
        x = torch.cat([z, action], dim=-1)
        return self.net(x)


def smoke_test():
    torch.manual_seed(0)

    dynamics = LatentDynamics(
        latent_dim=16,
        action_dim=1,
        hidden_dim=64,
    )

    # 检查一批输入。
    z = torch.randn(32, 16)

    # 本项目先统一使用环境原始动作单位：[-2, 2]。
    action = torch.linspace(-2.0, 2.0, steps=32).unsqueeze(-1)
    predicted_next_z = dynamics(z, action)

    assert predicted_next_z.shape == (32, 16)
    assert torch.isfinite(predicted_next_z).all()

    print("Latent batch:", tuple(z.shape))
    print("Action batch:", tuple(action.shape))
    print("Predicted next latent:", tuple(predicted_next_z.shape))

    # 检查带时间维度的输入。
    z_sequence = torch.randn(32, 5, 16)
    action_sequence = torch.zeros(32, 5, 1)

    predicted_sequence = dynamics(z_sequence, action_sequence)

    assert predicted_sequence.shape == (32, 5, 16)
    print("Sequence output:", tuple(predicted_sequence.shape))

    # 检查单个状态和动作。
    single_next_z = dynamics(z[0], action[0])

    assert single_next_z.shape == (16,)
    print("Single output:", tuple(single_next_z.shape))

    # 验证动作确实参与了计算。
    fixed_z = torch.zeros(1, 16)
    left_action = torch.tensor([[-2.0]])
    right_action = torch.tensor([[2.0]])

    with torch.no_grad():
        left_prediction = dynamics(fixed_z, left_action)
        right_prediction = dynamics(fixed_z, right_action)

    assert not torch.allclose(left_prediction, right_prediction)
    print("Action influence check passed.")

    # 用占位目标检查梯度，不执行训练。
    target = torch.ones_like(predicted_next_z)
    check_loss = (predicted_next_z - target).square().mean()
    check_loss.backward()

    for name, parameter in dynamics.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name

    assert dynamics.net[0].weight.grad.abs().sum().item() > 0
    print("Gradient check passed.")
    print("Dynamics checks passed.")


if __name__ == "__main__":
    smoke_test()