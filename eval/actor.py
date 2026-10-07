"""Stateful action-chunk adapter for synchronous ABC inference."""

import numpy as np


def policy_rng(seed, world_index):
    """Give each world its own stream, independent of batch width and early stops."""
    return np.random.default_rng([seed, world_index])


class ChunkActor:
    """Own per-episode noise streams and historical executed-action prefixes."""

    def __init__(self, policy, *, execute_chunk_dim=15, prefix_length=0, seed=0):
        """Validate chunk alignment once, before creating a simulator."""
        if execute_chunk_dim <= 0 or prefix_length < 0:
            raise ValueError("execute_chunk_dim must be positive and prefix_length nonnegative")
        if prefix_length > execute_chunk_dim or prefix_length + execute_chunk_dim > policy.chunk_length:
            raise ValueError("Require prefix_length <= execute_chunk_dim and their sum <= chunk_length")
        if prefix_length and prefix_length >= policy.trained_max_prefix:
            raise ValueError("prefix_length exceeds the checkpoint's exclusive training bound")
        self.policy, self.execute_chunk_dim = policy, execute_chunk_dim
        self.prefix_length, self.seed = prefix_length, seed

    def reset(self, observation, episode_indices):
        """Initialize each prefix from robot state and each RNG from global episode ID."""
        self.streams = [policy_rng(self.seed, i) for i in episode_indices]
        self.prefix = np.repeat(np.asarray(observation["state"])[:, None, :], self.prefix_length, axis=1)

    def __call__(self, observation, *, active):
        """Return only the actions to execute, excluding historical prefix slots."""
        self.prefix[~active] = 0
        noise = np.stack(
            [
                rng.standard_normal((self.policy.chunk_length, self.policy.action_dim), dtype=np.float32)
                for rng in self.streams
            ]
        )
        actions = self.policy.infer(
            observation,
            noise=noise,
            action_prefix=self.prefix if self.prefix_length else None,
            prefix_length=self.prefix_length,
        )
        executed = actions[:, self.prefix_length : self.prefix_length + self.execute_chunk_dim]
        if self.prefix_length:
            self.prefix = executed[:, -self.prefix_length :].copy()
        return executed
