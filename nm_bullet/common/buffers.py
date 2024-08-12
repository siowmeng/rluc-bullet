import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch as th
from gym import spaces
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.vec_env import VecNormalize

from nm_bullet.common.type_aliases import ReplayBufferHSamples, ReplayBufferLagSamples
from nm_bullet.common.utils import LogCNormalize

try:
    # Check memory used by replay buffer when possible
    import psutil
except ImportError:
    psutil = None


class ReplayBufferH(ReplayBuffer):
    """
    Dict Replay buffer used in off-policy algorithms like SAC/TD3.
    Extends the ReplayBuffer to use dictionary observations

    :param buffer_size: Max number of element in the buffer
    :param observation_space: Observation space
    :param action_space: Action space
    :param device: PyTorch device
    :param n_envs: Number of parallel environments
    :param optimize_memory_usage: Enable a memory efficient variant
        Disabled for now (see https://github.com/DLR-RM/stable-baselines3/pull/243#discussion_r531535702)
    :param handle_timeout_termination: Handle timeout termination (due to timelimit)
        separately and treat the task as infinite horizon task.
        https://github.com/DLR-RM/stable-baselines3/issues/284
    """

    observations: np.ndarray
    hidden_obs: np.ndarray
    full_hidden_obs: np.ndarray
    next_observations: np.ndarray
    next_hidden_obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    logCs: np.ndarray
    dones: np.ndarray
    timeouts: np.ndarray

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Space,
        full_hidden_obs_shape: Tuple,
        action_space: spaces.Space,
        device: Union[th.device, str] = "auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        handle_timeout_termination: bool = True,
    ):
        super(ReplayBuffer, self).__init__(buffer_size, observation_space, action_space, device, n_envs=n_envs)

        self.full_hidden_obs_shape = full_hidden_obs_shape
        self.buffer_size = max(buffer_size // n_envs, 1)

        # Check that the replay buffer can fit into the memory
        if psutil is not None:
            mem_available = psutil.virtual_memory().available

        # there is a bug if both optimize_memory_usage and handle_timeout_termination are true
        # see https://github.com/DLR-RM/stable-baselines3/issues/934
        if optimize_memory_usage and handle_timeout_termination:
            raise ValueError(
                "ReplayBuffer does not support optimize_memory_usage = True "
                "and handle_timeout_termination = True simultaneously."
            )
        self.optimize_memory_usage = optimize_memory_usage

        self.observations = np.zeros((self.buffer_size, self.n_envs, *self.obs_shape), dtype=observation_space.dtype)
        self.hidden_obs = np.zeros((self.buffer_size, self.n_envs, self.full_hidden_obs_shape[-1]), dtype=np.float64)
        self.full_hidden_obs = np.zeros((self.buffer_size, self.n_envs, *self.full_hidden_obs_shape), dtype=np.float64)

        if not optimize_memory_usage:
            # When optimizing memory, `observations` contains also the next observation
            self.next_observations = np.zeros((self.buffer_size, self.n_envs, *self.obs_shape),
                                              dtype=observation_space.dtype)
            self.next_hidden_obs = np.zeros((self.buffer_size, self.n_envs, self.full_hidden_obs_shape[-1]),
                                            dtype=np.float64)

        # self.actions = np.zeros(
        #     (self.buffer_size, self.n_envs, self.action_dim), dtype=self._maybe_cast_dtype(action_space.dtype)
        # )
        self.actions = np.zeros(
            (self.buffer_size, self.n_envs, self.action_dim), dtype=action_space.dtype
        )

        self.rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.logCs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.dones = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        # Handle timeouts termination properly if needed
        # see https://github.com/DLR-RM/stable-baselines3/issues/284
        self.handle_timeout_termination = handle_timeout_termination
        self.timeouts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

        # Handle timeouts termination properly if needed
        # see https://github.com/DLR-RM/stable-baselines3/issues/284
        self.handle_timeout_termination = handle_timeout_termination
        self.timeouts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

        if psutil is not None:
            total_memory_usage: float = (
                    self.observations.nbytes + self.hidden_obs.nbytes + self.full_hidden_obs.nbytes
                    + self.actions.nbytes + self.rewards.nbytes + self.logCs.nbytes + self.dones.nbytes
            )

            if not optimize_memory_usage:
                total_memory_usage += (self.next_observations.nbytes + self.next_hidden_obs.nbytes)

            if total_memory_usage > mem_available:
                # Convert to GB
                total_memory_usage /= 1e9
                mem_available /= 1e9
                warnings.warn(
                    "This system does not have apparently enough memory to store the complete "
                    f"replay buffer {total_memory_usage:.2f}GB > {mem_available:.2f}GB"
                )

    def add(
            self,
            obs: np.ndarray,
            next_obs: np.ndarray,
            action: np.ndarray,
            reward: np.ndarray,
            done: np.ndarray,
            infos: List[Dict[str, Any]],
            hidden_obs: np.ndarray = None,
            full_hidden_obs: np.ndarray = None,
            next_hidden_obs: np.ndarray = None,
            logCs: np.ndarray = None,
    ) -> None:
        # Reshape needed when using multiple envs with discrete observations
        # as numpy cannot broadcast (n_discrete,) to (n_discrete, 1)
        if isinstance(self.observation_space, spaces.Discrete):
            obs = obs.reshape((self.n_envs, *self.obs_shape))
            next_obs = next_obs.reshape((self.n_envs, *self.obs_shape))

        # Reshape to handle multi-dim and discrete action spaces, see GH #970 #1392
        action = action.reshape((self.n_envs, self.action_dim))

        if hidden_obs is not None:
            hidden_obs = hidden_obs.reshape((self.n_envs, self.full_hidden_obs_shape[-1]))
            self.hidden_obs[self.pos] = np.array(hidden_obs)

        if full_hidden_obs is not None:
            # Swap axis of (GRU_Layers, n_env)
            full_hidden_obs = full_hidden_obs.swapaxes(0, 1)
            full_hidden_obs = full_hidden_obs.reshape((self.n_envs, *self.full_hidden_obs_shape))
            self.full_hidden_obs[self.pos] = np.array(full_hidden_obs)

        # Copy to avoid modification by reference
        self.observations[self.pos] = np.array(obs)

        if self.optimize_memory_usage:
            idx = (self.pos + 1) % self.buffer_size
            self.observations[idx] = np.array(next_obs)
            if next_hidden_obs is not None:
                next_hidden_obs = next_hidden_obs.reshape((self.n_envs, self.full_hidden_obs_shape[-1]))
                self.next_hidden_obs[idx] = np.array(next_hidden_obs)
        else:
            self.next_observations[self.pos] = np.array(next_obs)
            if next_hidden_obs is not None:
                next_hidden_obs = next_hidden_obs.reshape((self.n_envs, self.full_hidden_obs_shape[-1]))
                self.next_hidden_obs[self.pos] = np.array(next_hidden_obs)

        self.actions[self.pos] = np.array(action)
        self.rewards[self.pos] = np.array(reward)
        self.logCs[self.pos] = np.array(logCs)
        self.dones[self.pos] = np.array(done)

        if self.handle_timeout_termination:
            self.timeouts[self.pos] = np.array([info.get("TimeLimit.truncated", False) for info in infos])

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            self.pos = 0

    def sample_all(self, env: Optional[VecNormalize] = None,
                   logC_normalizer: Optional[LogCNormalize] = None,) -> ReplayBufferHSamples:
        if self.full:
            batch_idx = np.arange(self.buffer_size)
        else:
            batch_idx = np.arange(self.pos)

        return self.sample_idx(batch_idx, env=env, logC_normalizer=logC_normalizer)

    def sample_idx(self, batch_idx: np.array, env: Optional[VecNormalize] = None,
                   logC_normalizer: Optional[LogCNormalize] = None,) -> ReplayBufferHSamples:
        return self._get_samples(batch_idx, env=env, logC_normalizer=logC_normalizer)

    def sample(self, batch_size: int, env: Optional[VecNormalize] = None,
               logC_normalizer: Optional[LogCNormalize] = None,) -> ReplayBufferHSamples:
        """
        Sample elements from the replay buffer.
        Custom sampling when using memory efficient variant,
        as we should not sample the element with index `self.pos`
        See https://github.com/DLR-RM/stable-baselines3/pull/28#issuecomment-637559274

        :param batch_size: Number of element to sample
        :param env: associated gym VecEnv
            to normalize the observations/rewards when sampling
        :param logC_normalizer: logC normalizer used to normalize logCs
        :return:
        """
        if not self.optimize_memory_usage:
            upper_bound = self.buffer_size if self.full else self.pos
            batch_inds = np.random.randint(0, upper_bound, size=batch_size)
            return self._get_samples(batch_inds, env=env, logC_normalizer=logC_normalizer)
        # Do not sample the element with index `self.pos` as the transitions is invalid
        # (we use only one array to store `obs` and `next_obs`)
        if self.full:
            batch_inds = (np.random.randint(1, self.buffer_size, size=batch_size) + self.pos) % self.buffer_size
        else:
            batch_inds = np.random.randint(0, self.pos, size=batch_size)
        return self._get_samples(batch_inds, env=env, logC_normalizer=logC_normalizer)

    def _get_samples(  # type: ignore[override]
        self,
        batch_inds: np.ndarray,
        env: Optional[VecNormalize] = None,
        logC_normalizer: Optional[LogCNormalize] = None,
    ) -> ReplayBufferHSamples:
        # Sample randomly the env idx
        env_indices = np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))

        if self.optimize_memory_usage:
            next_obs = self._normalize_obs(self.observations[(batch_inds + 1) % self.buffer_size, env_indices, :], env)
            next_hidden_obs = self.next_hidden_obs[(batch_inds + 1) % self.buffer_size, env_indices, :]
        else:
            next_obs = self._normalize_obs(self.next_observations[batch_inds, env_indices, :], env)
            next_hidden_obs = self.next_hidden_obs[batch_inds, env_indices, :]

        data = (
            self._normalize_obs(self.observations[batch_inds, env_indices, :], env),
            self.hidden_obs[batch_inds, env_indices, :],
            # Swap axis of (batch_size, GRU_layers)
            self.full_hidden_obs[batch_inds, env_indices, :].swapaxes(0, 1),
            self.actions[batch_inds, env_indices, :],
            next_obs,
            next_hidden_obs,
            # Only use dones that are not due to timeouts
            # deactivated by default (timeouts is initialized as an array of False)
            (self.dones[batch_inds, env_indices] * (1 - self.timeouts[batch_inds, env_indices])).reshape(-1, 1),
            self._normalize_reward(self.rewards[batch_inds, env_indices].reshape(-1, 1), env),
            self._normalize_logC(self.logCs[batch_inds, env_indices].reshape(-1, 1), logC_normalizer),
        )
        return ReplayBufferHSamples(*tuple(map(self.to_torch, data)))

    @staticmethod
    def _normalize_logC(logC: np.ndarray, logC_normalizer: Optional[LogCNormalize] = None) -> np.ndarray:
        if logC_normalizer is not None:
            return logC_normalizer.normalize_logC(logC).astype(np.float32)
        return logC


class ReplayBufferLag(ReplayBuffer):
    """
    Dict Replay buffer used in off-policy algorithms like SAC/TD3.
    Extends the ReplayBuffer to use dictionary observations

    :param buffer_size: Max number of element in the buffer
    :param observation_space: Observation space
    :param action_space: Action space
    :param device: PyTorch device
    :param n_envs: Number of parallel environments
    :param optimize_memory_usage: Enable a memory efficient variant
        Disabled for now (see https://github.com/DLR-RM/stable-baselines3/pull/243#discussion_r531535702)
    :param handle_timeout_termination: Handle timeout termination (due to timelimit)
        separately and treat the task as infinite horizon task.
        https://github.com/DLR-RM/stable-baselines3/issues/284
    """

    observations: np.ndarray
    next_observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    safescores: np.ndarray
    dones: np.ndarray
    timeouts: np.ndarray

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        device: Union[th.device, str] = "auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        handle_timeout_termination: bool = True,
    ):
        super(ReplayBuffer, self).__init__(buffer_size, observation_space, action_space, device, n_envs=n_envs)

        self.buffer_size = max(buffer_size // n_envs, 1)

        # Check that the replay buffer can fit into the memory
        if psutil is not None:
            mem_available = psutil.virtual_memory().available

        # there is a bug if both optimize_memory_usage and handle_timeout_termination are true
        # see https://github.com/DLR-RM/stable-baselines3/issues/934
        if optimize_memory_usage and handle_timeout_termination:
            raise ValueError(
                "ReplayBuffer does not support optimize_memory_usage = True "
                "and handle_timeout_termination = True simultaneously."
            )
        self.optimize_memory_usage = optimize_memory_usage

        self.observations = np.zeros((self.buffer_size, self.n_envs, *self.obs_shape), dtype=observation_space.dtype)

        if not optimize_memory_usage:
            # When optimizing memory, `observations` contains also the next observation
            self.next_observations = np.zeros((self.buffer_size, self.n_envs, *self.obs_shape),
                                              dtype=observation_space.dtype)

        self.actions = np.zeros((self.buffer_size, self.n_envs, self.action_dim), dtype=action_space.dtype)

        self.rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.safescores = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.dones = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        # Handle timeouts termination properly if needed
        # see https://github.com/DLR-RM/stable-baselines3/issues/284
        self.handle_timeout_termination = handle_timeout_termination
        self.timeouts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

        # Handle timeouts termination properly if needed
        # see https://github.com/DLR-RM/stable-baselines3/issues/284
        self.handle_timeout_termination = handle_timeout_termination
        self.timeouts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

        if psutil is not None:
            total_memory_usage: float = (
                    self.observations.nbytes + self.actions.nbytes + self.rewards.nbytes
                    + self.safescores.nbytes + self.dones.nbytes
            )

            if not optimize_memory_usage:
                total_memory_usage += self.next_observations.nbytes

            if total_memory_usage > mem_available:
                # Convert to GB
                total_memory_usage /= 1e9
                mem_available /= 1e9
                warnings.warn(
                    "This system does not have apparently enough memory to store the complete "
                    f"replay buffer {total_memory_usage:.2f}GB > {mem_available:.2f}GB"
                )

    def add(
            self,
            obs: np.ndarray,
            next_obs: np.ndarray,
            action: np.ndarray,
            reward: np.ndarray,
            done: np.ndarray,
            infos: List[Dict[str, Any]],
            safescores: np.ndarray = None,
    ) -> None:
        # Reshape needed when using multiple envs with discrete observations
        # as numpy cannot broadcast (n_discrete,) to (n_discrete, 1)
        if isinstance(self.observation_space, spaces.Discrete):
            obs = obs.reshape((self.n_envs, *self.obs_shape))
            next_obs = next_obs.reshape((self.n_envs, *self.obs_shape))

        # Reshape to handle multi-dim and discrete action spaces, see GH #970 #1392
        action = action.reshape((self.n_envs, self.action_dim))

        # Copy to avoid modification by reference
        self.observations[self.pos] = np.array(obs)

        if self.optimize_memory_usage:
            self.observations[(self.pos + 1) % self.buffer_size] = np.array(next_obs)
        else:
            self.next_observations[self.pos] = np.array(next_obs)

        self.actions[self.pos] = np.array(action)
        self.rewards[self.pos] = np.array(reward)
        self.safescores[self.pos] = np.array(safescores)
        self.dones[self.pos] = np.array(done)

        if self.handle_timeout_termination:
            self.timeouts[self.pos] = np.array([info.get("TimeLimit.truncated", False) for info in infos])

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            self.pos = 0

    def sample_all(self, env: Optional[VecNormalize] = None,
                   safescore_normalizer: Optional[LogCNormalize] = None,) -> ReplayBufferLagSamples:
        if self.full:
            batch_idx = np.arange(self.buffer_size)
        else:
            batch_idx = np.arange(self.pos)

        return self.sample_idx(batch_idx, env=env, safescore_normalizer=safescore_normalizer)

    def sample_idx(self, batch_idx: np.array, env: Optional[VecNormalize] = None,
                   safescore_normalizer: Optional[LogCNormalize] = None,) -> ReplayBufferLagSamples:
        return self._get_samples(batch_idx, env=env, safescore_normalizer=safescore_normalizer)

    def sample(self, batch_size: int, env: Optional[VecNormalize] = None,
               safescore_normalizer: Optional[LogCNormalize] = None,) -> ReplayBufferLagSamples:
        """
        Sample elements from the replay buffer.
        Custom sampling when using memory efficient variant,
        as we should not sample the element with index `self.pos`
        See https://github.com/DLR-RM/stable-baselines3/pull/28#issuecomment-637559274

        :param batch_size: Number of element to sample
        :param env: associated gym VecEnv
            to normalize the observations/rewards when sampling
        :param safescore_normalizer: safescore normalizer used to normalize logCs
        :return:
        """
        if not self.optimize_memory_usage:
            upper_bound = self.buffer_size if self.full else self.pos
            batch_inds = np.random.randint(0, upper_bound, size=batch_size)
            return self._get_samples(batch_inds, env=env, safescore_normalizer=safescore_normalizer)
        # Do not sample the element with index `self.pos` as the transitions is invalid
        # (we use only one array to store `obs` and `next_obs`)
        if self.full:
            batch_inds = (np.random.randint(1, self.buffer_size, size=batch_size) + self.pos) % self.buffer_size
        else:
            batch_inds = np.random.randint(0, self.pos, size=batch_size)
        return self._get_samples(batch_inds, env=env, safescore_normalizer=safescore_normalizer)

    def _get_samples(  # type: ignore[override]
        self,
        batch_inds: np.ndarray,
        env: Optional[VecNormalize] = None,
        safescore_normalizer: Optional[LogCNormalize] = None,
    ) -> ReplayBufferLagSamples:
        # Sample randomly the env idx
        env_indices = np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))

        if self.optimize_memory_usage:
            next_obs = self._normalize_obs(self.observations[(batch_inds + 1) % self.buffer_size, env_indices, :], env)
        else:
            next_obs = self._normalize_obs(self.next_observations[batch_inds, env_indices, :], env)

        data = (
            self._normalize_obs(self.observations[batch_inds, env_indices, :], env),
            self.actions[batch_inds, env_indices, :],
            next_obs,
            # Only use dones that are not due to timeouts
            # deactivated by default (timeouts is initialized as an array of False)
            (self.dones[batch_inds, env_indices] * (1 - self.timeouts[batch_inds, env_indices])).reshape(-1, 1),
            self._normalize_reward(self.rewards[batch_inds, env_indices].reshape(-1, 1), env),
            self._normalize_safescore(self.safescores[batch_inds, env_indices].reshape(-1, 1), safescore_normalizer),
        )
        return ReplayBufferLagSamples(*tuple(map(self.to_torch, data)))

    @staticmethod
    def _normalize_safescore(safescore: np.ndarray, safescore_normalizer: Optional[LogCNormalize] = None) -> np.ndarray:
        if safescore_normalizer is not None:
            return safescore_normalizer.normalize_logC(safescore).astype(np.float32)
        return safescore
