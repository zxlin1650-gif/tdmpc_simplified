import numpy as np
import torch


class ReplayBuffer:
    def __init__(
        self,
        obs_dim,
        action_dim,
        capacity=100_000,
        device="cpu",
        seed=0,
    ):
        if capacity <= 0:
            raise ValueError("capacity must be positive")

        self.capacity = capacity
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        # 数据保存在 CPU 内存中。
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(
            (capacity, action_dim), dtype=np.float32
        )
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.terminated = np.zeros((capacity, 1), dtype=np.float32)
        self.truncated = np.zeros((capacity, 1), dtype=np.float32)

        # 标记每条 transition 属于哪个回合。
        self.episode_ids = np.zeros(capacity, dtype=np.int64)
        self.current_episode = 0

        self.ptr = 0
        self.size = 0

    def __len__(self):
        return self.size

    def add(
        self,
        obs,
        action,
        reward,
        next_obs,
        terminated,
        truncated,
    ):
        i = self.ptr

        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i, 0] = reward
        self.next_obs[i] = next_obs
        self.terminated[i, 0] = float(terminated)
        self.truncated[i, 0] = float(truncated)
        self.episode_ids[i] = self.current_episode

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

        if terminated or truncated:
            self.current_episode += 1

    def sample(self, batch_size, horizon=1):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if self.size < horizon:
            raise ValueError("Not enough transitions")

        # 未写满时，最旧数据在 0；写满后，最旧数据在 ptr。
        oldest = (self.ptr - self.size) % self.capacity

        # 按时间顺序枚举候选起点，再转换为数组中的位置。
        starts = np.arange(self.size - horizon + 1)
        first = (oldest + starts) % self.capacity
        last = (first + horizon - 1) % self.capacity

        # 回合编号单调增加，因此首尾同回合即可保证中间不跨回合。
        valid = (
            self.episode_ids[first] == self.episode_ids[last]
        )
        valid_starts = first[valid]

        if len(valid_starts) == 0:
            raise ValueError("No episode contains a valid segment")

        chosen = self.rng.choice(
            valid_starts,
            size=batch_size,
            replace=True,
        )

        # indices 的形状为 [batch_size, horizon]。
        indices = (
            chosen[:, None] + np.arange(horizon)[None, :]
        ) % self.capacity

        # 一个初始观测，加上 H 个 next_obs，得到 H+1 个观测。
        observations = np.concatenate(
            [
                self.obs[chosen][:, None, :],
                self.next_obs[indices],
            ],
            axis=1,
        )

        batch = {
            "obs": observations,
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "terminated": self.terminated[indices],
            "truncated": self.truncated[indices],
        }

        # 只有采样出来的 batch 会传到指定设备。
        return {
            name: torch.as_tensor(
                array,
                dtype=torch.float32,
                device=self.device,
            )
            for name, array in batch.items()
        }