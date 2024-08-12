from typing import Tuple, List

import gym
import torch as th
from stable_baselines3.common.preprocessing import get_flattened_obs_dim
from torch import nn

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, create_mlp


class BaseHFeaturesExtractor(BaseFeaturesExtractor):
    """
    Base class that represents a features extractor.

    :param observation_space:
    :param features_dim: Number of features extracted.
    """

    def __init__(self, observation_space: gym.Space, hidden_obs_shape: Tuple, features_dim: int = 0) -> None:
        super(BaseFeaturesExtractor, self).__init__()
        assert features_dim > 0
        self._observation_space = observation_space
        self.hidden_obs_shape = hidden_obs_shape
        self._features_dim = features_dim


class HiddenObsExtractor(BaseHFeaturesExtractor):

    def __init__(
            self,
            observation_space: gym.Space,
            hidden_obs_shape: Tuple,
            obs_encoder_arch: List[int] = [128, 64],
            hidden_obs_encoder_arch: List[int] = [24, 48],
    ) -> None:
        obs_dim = get_flattened_obs_dim(observation_space)
        hidden_obs_dim = hidden_obs_shape[0]

        super().__init__(observation_space, hidden_obs_shape,
                         features_dim=(obs_dim + hidden_obs_dim))

        obs_encoder_net = create_mlp(obs_dim, -1, obs_encoder_arch, nn.ReLU)
        self.obs_encoder = nn.Sequential(*obs_encoder_net)
        hidden_obs_encoder_net = create_mlp(hidden_obs_dim, -1, hidden_obs_encoder_arch, nn.ReLU)
        self.hidden_obs_encoder = nn.Sequential(*hidden_obs_encoder_net)

        # self.obs_encoder = nn.Sequential(
        #     nn.Linear(obs_dim, 128),
        #     nn.ReLU(),
        #     nn.Linear(128, 64),
        #     nn.ReLU()
        # )
        #
        # self.hidden_obs_encoder = nn.Sequential(
        #     nn.Linear(hidden_obs_dim, 24),
        #     nn.ReLU(),
        #     nn.Linear(24, 48),
        #     nn.ReLU()
        # )

        # total_concat_size = 64 + 48
        obs_feature_dim = obs_encoder_arch[-1] if len(obs_encoder_arch) > 0 else obs_dim
        hidden_obs_feature_dim = hidden_obs_encoder_arch[-1] if len(hidden_obs_encoder_arch) > 0 else hidden_obs_dim
        # Update the features dim manually
        # self._features_dim = total_concat_size
        self._features_dim = obs_feature_dim + hidden_obs_feature_dim

    def forward(self, observations: th.Tensor, hidden_obs: th.Tensor) -> th.Tensor:
        encoded_tensor_list = [self.obs_encoder(observations.float()),
                               self.hidden_obs_encoder(hidden_obs.float())]

        return th.cat(encoded_tensor_list, dim=1)
