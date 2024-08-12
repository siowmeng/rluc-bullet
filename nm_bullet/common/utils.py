#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pickle
from typing import Any, Dict

import numpy as np
import torch
from stable_baselines3.common.running_mean_std import RunningMeanStd

epsilon = 1e-8

device: str


def set_device(deviceno):
    global device
    if deviceno is None:
        deviceno = '0'
    device = 'cuda:' + str(deviceno) if torch.cuda.is_available() else 'cpu'


class LogCNormalize:
    """
    A moving average, normalizing class for logC in Safe-SACH.
    has support for saving/loading moving average,

    :param num_envs: Number of environments
    :param training: Whether to update or not the moving average
    :param clip_logC: Max value absolute for discounted reward
    :param gamma: discount factor
    :param eps: To avoid division by zero
    """

    def __init__(
            self,
            num_envs: int = 1,
            training: bool = True,
            clip_logC: float = 10.0,
            gamma: float = 0.99,
            eps: float = 1e-8,
    ):
        self.num_envs = num_envs
        self.logC_rms = RunningMeanStd(shape=())
        self.clip_logC = clip_logC
        # Returns: discounted rewards
        self.logC_returns = np.zeros(self.num_envs)
        self.gamma = gamma
        self.epsilon = eps
        self.training = training

    def __getstate__(self) -> Dict[str, Any]:
        """
        Gets state for pickling.
        """
        state = self.__dict__.copy()
        # these attributes are not pickleable
        # del state["class_attributes"]
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """
        Restores pickled state.

        :param state:"""
        self.__dict__.update(state)
        # self.class_attributes = dict(inspect.getmembers(self.__class__))

    def update_logC(self, logCs, dones) -> np.ndarray:
        """
        Apply sequence of actions to sequence of environments
        actions -> (observations, rewards, dones)

        where ``dones`` is a boolean vector indicating whether each element is new.
        """

        if self.training:
            self._update_logC(logCs)
        norm_logCs = self.normalize_logC(logCs)

        self.logC_returns[dones] = 0
        return norm_logCs

    def _update_logC(self, logC: np.ndarray) -> None:
        """Update reward normalization statistics."""
        self.logC_returns = self.logC_returns * self.gamma + logC
        self.logC_rms.update(self.logC_returns)

    def normalize_logC(self, logC: np.ndarray) -> np.ndarray:
        """
        Normalize rewards using this VecNormalize's rewards statistics.
        Calling this method does not update statistics.
        """
        logC = np.clip(logC / np.sqrt(self.logC_rms.var + self.epsilon), -self.clip_logC, self.clip_logC)
        return logC

    def unnormalize_logC(self, logC: np.ndarray) -> np.ndarray:
        return logC * np.sqrt(self.logC_rms.var + self.epsilon)

    def reset(self) -> None:
        """
        Reset logC_returns
        """
        self.logC_returns = np.zeros(self.num_envs)

    @staticmethod
    def load(load_path: str) -> "LogCNormalize":
        """
        Loads a saved LogCNormalize object.

        :param load_path: the path to load from.
        :return:
        """
        with open(load_path, "rb") as file_handler:
            logC_normalize = pickle.load(file_handler)
        return logC_normalize

    def save(self, save_path: str) -> None:
        """
        Save current LogCNormalize object with
        all running statistics and settings (e.g. clip_logC)

        :param save_path: The path to save to
        """
        with open(save_path, "wb") as file_handler:
            pickle.dump(self, file_handler)
