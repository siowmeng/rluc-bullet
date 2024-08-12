from typing import Dict, NamedTuple, Optional, Protocol, Tuple, Union

import numpy as np
import torch as th

from nm_bullet.classify.classifier import TSGRU
from nm_bullet.common.policies import BaseHPolicy


class ReplayBufferHSamples(NamedTuple):
    observations: th.Tensor
    hidden_obs: th.Tensor
    full_hidden_obs: th.Tensor
    actions: th.Tensor
    next_observations: th.Tensor
    next_hidden_obs: th.Tensor
    dones: th.Tensor
    rewards: th.Tensor
    logCs: th.Tensor


class ReplayBufferLagSamples(NamedTuple):
    observations: th.Tensor
    actions: th.Tensor
    next_observations: th.Tensor
    dones: th.Tensor
    rewards: th.Tensor
    safescores: th.Tensor


class PolicyHPredictor(Protocol):
    classifier: TSGRU
    policy: BaseHPolicy
    device: th.device

    def predict(
            self,
            observation: Union[np.ndarray, Dict[str, np.ndarray]],
            hidden_obs: Union[np.ndarray, Dict[str, np.ndarray]],
            state: Optional[Tuple[np.ndarray, ...]] = None,
            episode_start: Optional[np.ndarray] = None,
            deterministic: bool = False,
    ) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, ...]]]:
        """
        Get the policy action from an observation (and optional hidden state).
        Includes sugar-coating to handle different observations (e.g. normalizing images).

        :param observation: the input observation
        :param hidden_obs: the input hidden observation
        :param state: The last hidden states (can be None, used in recurrent policies)
        :param episode_start: The last masks (can be None, used in recurrent policies)
            this correspond to beginning of episodes,
            where the hidden states of the RNN must be reset.
        :param deterministic: Whether or not to return deterministic actions.
        :return: the model's action and the next hidden state
            (used in recurrent policies)
        """
