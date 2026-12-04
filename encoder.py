import torch
from torch import nn


class Encoder(nn.Module):
    """将低维观测映射为 latent state。"""

    def __init__(
        self,
        obs_dim=3,
        latent_dim=16,
        hidden_dim=64,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, obs):
        return self.net(obs)


def smoke_test():
    torch.manual_seed(0)

    encoder = Encoder(
        obs_dim=3,
        latent_dim=16,
        hidden_dim=64,
    )

    # 模拟一批合法的 Pendulum 观测。
    theta = torch.linspace(-torch.pi, torch.pi, steps=32)
    velocity = torch.zeros_like(theta)

    obs = torch.stack(
        [theta.cos(), theta.sin(), velocity],
        dim=-1,
    )

    z = encoder(obs)

    assert z.shape == (32, 16)
    assert torch.isfinite(z).all()

    print("Observation batch:", tuple(obs.shape))
    print("Latent batch:", tuple(z.shape))

    # replay buffer 返回 [B, H+1, obs_dim]。
    # Linear 只变换最后一维，因此可以直接编码整个片段。
    obs_sequence = obs[:, None, :].repeat(1, 6, 1)
    z_sequence = encoder(obs_sequence)

    assert z_sequence.shape == (32, 6, 16)
    print("Latent sequence:", tuple(z_sequence.shape))

    # 检查单个观测也能直接输入。
    single_z = encoder(obs[0])

    assert single_z.shape == (16,)
    print("Single latent:", tuple(single_z.shape))

    # 仅检查梯度是否能传回网络，不代表正式训练目标。
    check_loss = z.square().mean()
    check_loss.backward()

    for name, parameter in encoder.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name

    assert encoder.net[0].weight.grad.abs().sum().item() > 0
    print("Gradient check passed.")

    num_parameters = sum(
        parameter.numel()
        for parameter in encoder.parameters()
    )
    print("Parameters:", num_parameters)
    print("Encoder checks passed.")


if __name__ == "__main__":
    smoke_test()