import numpy as np
import torch

from rollout import latent_rollout


def score_action_sequences(
    dynamics,
    reward_model,
    value_model,
    initial_z,
    actions,
    gamma=0.99,
):
    """
    initial_z: [N, latent_dim]
    actions:   [N, H+1, action_dim]
    返回：     [N]，每条候选序列的得分
    """
    if actions.ndim != 3 or actions.shape[1] < 2:
        raise ValueError("actions must have shape [N, H+1, A], H >= 1")

    horizon = actions.shape[1] - 1

    result = latent_rollout(
        dynamics,
        reward_model,
        initial_z,
        actions[:, :horizon],
    )

    # [N, H, 1] → [N, H]
    rewards = result["rewards"].squeeze(-1)

    discounts = gamma ** torch.arange(
        horizon,
        dtype=rewards.dtype,
        device=rewards.device,
    )

    reward_return = (rewards * discounts).sum(dim=1)

    terminal_z = result["latents"][:, -1]
    terminal_action = actions[:, -1]
    terminal_q = value_model(
        terminal_z, terminal_action
    ).squeeze(-1)

    return reward_return + (gamma ** horizon) * terminal_q


class RandomShootingPlanner:
    def __init__(
        self,
        encoder,
        dynamics,
        reward_model,
        value_model,
        action_low,
        action_high,
        horizon=5,
        num_samples=256,
        gamma=0.99,
    ):
        if horizon < 1 or num_samples < 1:
            raise ValueError("horizon and num_samples must be positive")
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be between 0 and 1")

        self.encoder = encoder
        self.dynamics = dynamics
        self.reward_model = reward_model
        self.value_model = value_model

        self.horizon = horizon
        self.num_samples = num_samples
        self.gamma = gamma

        # 所有模型应在创建 planner 前移动到同一设备。
        self.device = next(encoder.parameters()).device

        self.action_low = torch.as_tensor(
            action_low, dtype=torch.float32, device=self.device
        )
        self.action_high = torch.as_tensor(
            action_high, dtype=torch.float32, device=self.device
        )

        if self.action_low.ndim != 1:
            raise ValueError("Action bounds must be 1D arrays")
        if self.action_low.shape != self.action_high.shape:
            raise ValueError("Action bound shapes must match")
        if not torch.isfinite(self.action_low).all().item():
            raise ValueError("Action bounds must be finite")
        if not torch.isfinite(self.action_high).all().item():
            raise ValueError("Action bounds must be finite")
        if not (self.action_high > self.action_low).all().item():
            raise ValueError("Each upper bound must exceed its lower bound")

        self.action_dim = self.action_low.numel()

    @torch.no_grad()
    def plan(self, obs):
        obs = torch.as_tensor(
            obs, dtype=torch.float32, device=self.device
        )

        if obs.ndim != 1:
            raise ValueError("plan expects one observation with shape [obs_dim]")

        initial_z = self.encoder(obs.unsqueeze(0))
        initial_z = initial_z.expand(self.num_samples, -1)

        # 在环境动作范围内均匀采样。
        uniform = torch.rand(
            self.num_samples,
            self.horizon + 1,
            self.action_dim,
            device=self.device,
        )

        actions = self.action_low + uniform * (
            self.action_high - self.action_low
        )

        scores = score_action_sequences(
            self.dynamics,
            self.reward_model,
            self.value_model,
            initial_z,
            actions,
            gamma=self.gamma,
        )

        if not torch.isfinite(scores).all().item():
            raise RuntimeError("Planner scores contain NaN or infinity")

        best_index = scores.argmax().item()

        # 只返回最优序列的第一个动作。
        return actions[best_index, 0].cpu().numpy()


def smoke_test():
    from torch import nn
    from encoder import Encoder
    from dynamics import LatentDynamics
    from reward_model import RewardModel
    from value_model import ValueModel

    class ToyDynamics(nn.Module):
        def forward(self, z, action):
            return z + action

    class ToyReward(nn.Module):
        def forward(self, z, action):
            return -(z.square() + action.square()).sum(
                dim=-1, keepdim=True
            )

    class ToyValue(nn.Module):
        def forward(self, z, action):
            return -(z.square() + action.square()).sum(
                dim=-1, keepdim=True
            )

    # H=2，最后一个动作仅供末端 Q 评价。
    scores = score_action_sequences(
        ToyDynamics(),
        ToyReward(),
        ToyValue(),
        initial_z=torch.tensor([[0.0], [0.0]]),
        actions=torch.tensor([
            [[1.0], [2.0], [3.0]],
            [[0.0], [0.0], [0.0]],
        ]),
        gamma=0.9,
    )

    # 第一条：-1 + 0.9*(-5) + 0.9^2*(-18) = -20.08
    assert torch.allclose(
        scores,
        torch.tensor([-20.08, 0.0]),
        atol=1e-5,
    )
    assert scores.argmax().item() == 1
    print("Score calculation check passed.")

    torch.manual_seed(0)

    planner = RandomShootingPlanner(
        encoder=Encoder(),
        dynamics=LatentDynamics(),
        reward_model=RewardModel(),
        value_model=ValueModel(),
        action_low=[-2.0],
        action_high=[2.0],
    )

    action = planner.plan(
        np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )

    assert action.shape == (1,)
    assert action.dtype == np.float32
    assert np.isfinite(action).all()
    assert np.all(action >= -2.0)
    assert np.all(action <= 2.0)

    print("Planned action shape:", action.shape)
    print("Action bounds check passed.")
    print("Planner checks passed.")


if __name__ == "__main__":
    smoke_test()