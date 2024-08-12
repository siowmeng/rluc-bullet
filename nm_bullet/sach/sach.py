from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar, Union

import numpy as np
import torch as th
from gym import spaces
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.noise import ActionNoise
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule, TrainFreq
from stable_baselines3.common.utils import get_parameters_by_name, polyak_update, update_learning_rate, obs_as_tensor
from stable_baselines3.common.vec_env.base_vec_env import VecEnvWrapper
from stable_baselines3.sac.policies import Actor, ContinuousCritic, CnnPolicy, MlpPolicy, MultiInputPolicy, SACPolicy
from torch.nn import functional as F

from nm_bullet.classify.classifier import bullet_dict
from nm_bullet.common.buffers import ReplayBufferH, ReplayBufferLag
from nm_bullet.common.off_policy_algorithm import (
    OffPolicyAlgorithmH,
    OffPolicyAlgorithmMarkovH,
    OffPolicyAlgorithmLag,
    OffPolicyAlgorithmSANoH,
    OffPolicyAlgorithmICRL
)
from nm_bullet.common.policies import BaseHPolicy, ContinuousCriticH
from nm_bullet.sach.policies import SACHPolicy, ActorH, SACNoHPolicy, SACLagPolicy
import nm_bullet.common.utils as utils
from nm_bullet.icrl.constraint_models.constraint_net.constraint_net import ConstraintNet

SelfSACH = TypeVar("SelfSACH", bound="SACH")
SelfSACNoH = TypeVar("SelfSACNoH", bound="SACNoH")
SelfSACHTrajConstr = TypeVar("SelfSACHTrajConstr", bound="SACHTrajConstr")
SelfSACMarkovH = TypeVar("SelfSACMarkovH", bound="SACMarkovH")
SelfSACLag = TypeVar("SelfSACLag", bound="SACLag")
SelfSACSANoH = TypeVar("SelfSACSANoH", bound="SACSANoH")
SelfSACICRL = TypeVar("SelfSACICRL", bound="SACICRL")


class SACH(OffPolicyAlgorithmH):
    """
    Soft Actor-Critic (SAC)
    Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor,
    This implementation borrows code from original implementation (https://github.com/haarnoja/sac)
    from OpenAI Spinning Up (https://github.com/openai/spinningup), from the softlearning repo
    (https://github.com/rail-berkeley/softlearning/)
    and from Stable Baselines (https://github.com/hill-a/stable-baselines)
    Paper: https://arxiv.org/abs/1801.01290
    Introduction to SAC: https://spinningup.openai.com/en/latest/algorithms/sac.html

    Note: we use double q target and not value target as discussed
    in https://github.com/hill-a/stable-baselines/issues/270

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param learning_rate: learning rate for adam optimizer,
        the same learning rate will be used for all networks (Q-Values, Actor and Value function)
        it can be a function of the current progress remaining (from 1 to 0)
    :param buffer_size: size of the replay buffer
    :param learning_starts: how many steps of the model to collect transitions for before learning starts
    :param batch_size: Minibatch size for each gradient update
    :param tau: the soft update coefficient ("Polyak update", between 0 and 1)
    :param gamma: the discount factor
    :param train_freq: Update the model every ``train_freq`` steps. Alternatively pass a tuple of frequency and unit
        like ``(5, "step")`` or ``(2, "episode")``.
    :param gradient_steps: How many gradient steps to do after each rollout (see ``train_freq``)
        Set to ``-1`` means to do as many gradient steps as steps done in the environment
        during the rollout.
    :param action_noise: the action noise type (None by default), this can help
        for hard exploration problem. Cf common.noise for the different action noise type.
    :param replay_buffer_class: Replay buffer class to use (for instance ``HerReplayBuffer``).
        If ``None``, it will be automatically selected.
    :param replay_buffer_kwargs: Keyword arguments to pass to the replay buffer on creation.
    :param optimize_memory_usage: Enable a memory efficient variant of the replay buffer
        at a cost of more complexity.
        See https://github.com/DLR-RM/stable-baselines3/issues/37#issuecomment-637501195
    :param ent_coef: Entropy regularization coefficient. (Equivalent to
        inverse of reward scale in the original SAC paper.)  Controlling exploration/exploitation trade-off.
        Set it to 'auto' to learn it automatically (and 'auto_0.1' for using 0.1 as initial value)
    :param target_update_interval: update the target network every ``target_network_update_freq``
        gradient steps.
    :param target_entropy: target entropy when learning ``ent_coef`` (``ent_coef = 'auto'``)
    :param use_sde: Whether to use generalized State Dependent Exploration (gSDE)
        instead of action noise exploration (default: False)
    :param sde_sample_freq: Sample a new noise matrix every n steps when using gSDE
        Default: -1 (only sample at the beginning of the rollout)
    :param use_sde_at_warmup: Whether to use gSDE instead of uniform sampling
        during the warm up phase (before learning starts)
    :param stats_window_size: Window size for the rollout logging, specifying the number of episodes to average
        the reported success rate, mean episode length, and mean reward over
    :param tensorboard_log: the log location for tensorboard (if None, no logging)
    :param policy_kwargs: additional arguments to be passed to the policy on creation
    :param verbose: Verbosity level: 0 for no output, 1 for info messages (such as device or wrappers used), 2 for
        debug messages
    :param seed: Seed for the pseudo random generators
    :param device: Device (cpu, cuda, ...) on which the code should be run.
        Setting it to auto, the code will be run on the GPU if possible.
    :param _init_setup_model: Whether or not to build the network at the creation of the instance
    """

    policy_aliases: Dict[str, Type[BaseHPolicy]] = {
        "SACHPolicy": SACHPolicy,
    }
    policy: Union[SACHPolicy, SACNoHPolicy]
    actor: ActorH
    critic: ContinuousCriticH
    critic_target: ContinuousCriticH
    safety_critic: ContinuousCriticH
    safety_critic_target: ContinuousCriticH
    replay_buffer: ReplayBufferH
    replay_buffer_small: ReplayBufferH
    env: VecEnvWrapper
    train_freq: TrainFreq

    def __init__(
            self,
            policy: Union[str, Type[SACHPolicy], Type[SACNoHPolicy]],
            env: Union[GymEnv, str],
            classifier_pt: Union[str, None] = None,  # Classifier Network
            learning_rate: Union[float, Schedule] = 3e-4,
            lambda_learning_rate: Union[float, Schedule] = 3e-4,
            buffer_size: int = 1_000_000,  # 1e6
            learning_starts: int = 100,
            batch_size: int = 256,
            lambda_batch_size: int = 256,
            tau: float = 0.005,
            gamma: float = 0.99,
            train_freq: Union[int, Tuple[int, str]] = 1,
            gradient_steps: int = 1,
            action_noise: Optional[ActionNoise] = None,
            replay_buffer_class: Optional[Type[ReplayBuffer]] = None,
            replay_buffer_kwargs: Optional[Dict[str, Any]] = None,
            optimize_memory_usage: bool = False,
            ent_coef: Union[str, float] = "auto",
            lambda_coef: Union[str, float] = "auto",
            target_update_interval: int = 1,
            target_entropy: Union[str, float] = "auto",
            safety_threshold: float = 0.95,
            normalize_logC: bool = True,
            use_sde: bool = False,
            sde_sample_freq: int = -1,
            use_sde_at_warmup: bool = False,
            stats_window_size: int = 100,
            tensorboard_log: Optional[str] = None,
            policy_kwargs: Optional[Dict[str, Any]] = None,
            verbose: int = 0,
            seed: Optional[int] = None,
            device: Union[th.device, str] = "auto",
            _init_setup_model: bool = True,
    ):
        super().__init__(
            policy,
            env,
            learning_rate,
            lambda_learning_rate,
            classifier_pt,
            buffer_size,
            learning_starts,
            batch_size,
            lambda_batch_size,
            tau,
            gamma,
            train_freq,
            gradient_steps,
            action_noise,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            normalize_logC=normalize_logC,
            policy_kwargs=policy_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            device=device,
            seed=seed,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            use_sde_at_warmup=use_sde_at_warmup,
            optimize_memory_usage=optimize_memory_usage,
            supported_action_spaces=(spaces.Box,),
            support_multi_env=True,
        )

        self.target_entropy = target_entropy
        self.safety_threshold = safety_threshold
        self.log_ent_coef = None  # type: Optional[th.Tensor]
        # self.log_lambda_coef = None  # type: Optional[th.Tensor]
        self.lambda_coef_val = None  # type: Optional[th.Tensor]
        # Entropy coefficient / Entropy temperature
        # Inverse of the reward scale
        self.ent_coef = ent_coef
        self.lambda_coef = lambda_coef
        self.target_update_interval = target_update_interval
        self.ent_coef_optimizer: Optional[th.optim.Adam] = None
        self.lambda_coef_optimizer: Optional[th.optim.Adam] = None

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        super()._setup_model()
        self._create_aliases()
        # Running mean and running var
        self.batch_norm_stats = get_parameters_by_name(self.critic, ["running_"])
        self.batch_norm_stats_target = get_parameters_by_name(self.critic_target, ["running_"])
        self.safety_batch_norm_stats = get_parameters_by_name(self.safety_critic, ["running_"])
        self.safety_batch_norm_stats_target = get_parameters_by_name(self.safety_critic_target, ["running_"])
        # Target entropy is used when learning the entropy coefficient
        if self.target_entropy == "auto":
            # automatically set target entropy if needed
            self.target_entropy = float(-np.prod(self.env.action_space.shape).astype(np.float32))  # type: ignore
        else:
            # Force conversion
            # this will also throw an error for unexpected string
            self.target_entropy = float(self.target_entropy)

        assert (self.safety_threshold >= 0.0) and (self.safety_threshold <= 1.0), \
            "The safety threshold must be between 0 and 1"

        # The entropy coefficient or entropy can be learned automatically
        # see Automating Entropy Adjustment for Maximum Entropy RL section
        # of https://arxiv.org/abs/1812.05905
        if isinstance(self.ent_coef, str) and self.ent_coef.startswith("auto"):
            # Default initial value of ent_coef when learned
            init_value = 1.0
            if "_" in self.ent_coef:
                init_value = float(self.ent_coef.split("_")[1])
                assert init_value > 0.0, "The initial value of ent_coef must be greater than 0"

            # Note: we optimize the log of the entropy coeff which is slightly different from the paper
            # as discussed in https://github.com/rail-berkeley/softlearning/issues/37
            self.log_ent_coef = th.log(th.ones(1, device=self.device) * init_value).requires_grad_(True)
            self.ent_coef_optimizer = th.optim.Adam([self.log_ent_coef], lr=self.lr_schedule(1))
        else:
            # Force conversion to float
            # this will throw an error if a malformed string (different from 'auto')
            # is passed
            self.ent_coef_tensor = th.tensor(float(self.ent_coef), device=self.device)

        if self.safety_threshold <= 0.0:
            self.lambda_coef_tensor = th.tensor(float(0), device=self.device)
        elif isinstance(self.lambda_coef, str) and self.lambda_coef.startswith("auto"):
            # Default initial value of ent_coef when learned
            # init_value = 1.0  # 1e-8
            init_value = 1e-8
            if "_" in self.lambda_coef:
                init_value = float(self.lambda_coef.split("_")[1])
                assert init_value > 0.0, "The initial value of lambda_coef must be greater than 0"

            # self.log_lambda_coef = th.log(th.ones(1, device=self.device) * init_value).requires_grad_(True)
            # self.lambda_coef_optimizer = th.optim.Adam([self.log_lambda_coef], lr=self.lambda_lr_schedule(1))
            self.lambda_coef_val = (th.ones(1, device=self.device) * init_value).requires_grad_(True)
            self.lambda_coef_optimizer = th.optim.Adam([self.lambda_coef_val], lr=self.lambda_lr_schedule(1),
                                                       # amsgrad=True,
                                                       betas=(0.9, 0.999))
            # self.lambda_coef_th_optimizer = th.optim.RMSprop([self.lambda_coef_th], lr=self.lambda_lr_schedule(1),
            #                                                  alpha=0.9999)
            # self.lambda_coef_th_optimizer = th.optim.SGD([self.lambda_coef_th], lr=self.lambda_lr_schedule(1))
            # self.lambda_coef_optimizer = th.optim.SGD([self.log_lambda_coef], lr=self.lambda_lr_schedule(1),
            #                                           momentum=0.9, nesterov=True)
            self.log_safety_threshold = float(np.log(self.safety_threshold).astype(np.float32))
        else:
            # Force conversion to float
            # this will throw an error if a malformed string (different from 'auto')
            # is passed
            self.lambda_coef_tensor = th.tensor(float(self.lambda_coef), device=self.device)

    def _create_aliases(self) -> None:
        self.actor = self.policy.actor
        self.critic = self.policy.critic
        self.critic_target = self.policy.critic_target
        self.safety_critic = self.policy.safety_critic
        self.safety_critic_target = self.policy.safety_critic_target

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizers learning rate
        optimizers = [self.actor.optimizer, self.critic.optimizer, self.safety_critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]

        # Update learning rate according to lr schedule
        self._update_learning_rate(optimizers)

        # if self.lambda_coef_optimizer is not None:
        # Log the current learning rate
        # self.logger.record("train/lambda_learning_rate", self.lambda_lr_schedule(self._current_progress_remaining))
        # update_learning_rate(self.lambda_coef_optimizer, self.lambda_lr_schedule(self._current_progress_remaining))

        if self.lambda_coef_optimizer is not None:
            # Log the current learning rate
            self.logger.record("train/lambda_learning_rate", self.lambda_lr_schedule(self._current_progress_remaining))
            update_learning_rate(self.lambda_coef_optimizer, self.lambda_lr_schedule(self._current_progress_remaining))

        ent_coef_losses, ent_coefs = [], []
        lambda_coef_losses, lambda_coefs, logC_actor, logC_lambda = [], [], [], []
        actor_losses, critic_losses, safety_critic_losses = [], [], []

        # modulo = 1
        lambda_coef_loss = None
        # if self.lambda_coef_optimizer is not None and self.log_lambda_coef is not None:
        if self.lambda_coef_optimizer is not None and self.lambda_coef_val is not None:

            # small_replay_data = self.replay_buffer_small.sample_idx(np.arange(self.replay_buffer_small.buffer_size),
            #                                                         env=self._vec_normalize_env)
            small_replay_data = self.replay_buffer_small.sample_all(env=self._vec_normalize_env)
            lambda_unnorm_obs = self._vec_normalize_env.unnormalize_obs(
                small_replay_data.observations.detach().cpu().numpy()
            )
            lambda_full_hidden = small_replay_data.full_hidden_obs
            unscaled_lambda_actions_pi, _ = self.predict(small_replay_data.observations.detach().cpu().numpy(),
                                                         small_replay_data.hidden_obs.detach().cpu().numpy(),
                                                         deterministic=False)

            # sa = th.concat((th.from_numpy(lambda_unnorm_obs).to(self.device),
            sa = th.concat((obs_as_tensor(lambda_unnorm_obs, device=self.device),
                            # small_replay_data.actions),
                            obs_as_tensor(unscaled_lambda_actions_pi, device=self.device)),
                           dim=-1)

            _, logCs_t_indiv, H_t_indiv, full_H_indiv = \
                self.classifier(sa.unsqueeze(dim=1).float(),
                                th.FloatTensor([1] * small_replay_data.observations.shape[0]).to(self.device),
                                init_h=lambda_full_hidden.float())

            # Get logC and H at the curr timestep h
            # logCs_indiv, H_indiv = logCs_t_indiv[-1].squeeze(dim=-1), H_t_indiv[-1]
            logCs_indiv, H_indiv = logCs_t_indiv[-1], H_t_indiv[-1]

            lambda_coef_loss = (self.lambda_coef_val
                                * (logCs_indiv * bullet_dict[self.env.envs[0].unwrapped.spec.id]['horizon']
                                   - self.log_safety_threshold
                                   ).detach()
                                ).mean()

            lambda_coef_losses.append(lambda_coef_loss.item())
            logC_lambda.append(logCs_indiv.mean().item())
        else:
            lambda_coef = self.lambda_coef_tensor

        # if lambda_coef_loss is not None and self.lambda_coef_optimizer is not None and gradient_step % modulo == 0:
        if lambda_coef_loss is not None and self.lambda_coef_optimizer is not None:
            # self.lambda_coef_optimizer.zero_grad()
            self.lambda_coef_optimizer.zero_grad()
            lambda_coef_loss.backward()
            ## th.nn.utils.clip_grad_norm_([self.log_lambda_coef], 0.0001 / (self.n_envs * self.train_freq.frequency))
            ## th.nn.utils.clip_grad_norm_([self.log_lambda_coef], 1.0)
            # th.nn.utils.clip_grad_norm_([self.lambda_coef_val], 0.5)  # Bullet clip 0.5 (0.95 threshold)
            # self.lambda_coef_optimizer.step()
            self.lambda_coef_optimizer.step()

        with th.no_grad():
            if self.lambda_coef_val is not None:
                self.lambda_coef_val.data.clamp_(utils.epsilon, 1e8)
                lambda_coef = self.lambda_coef_val.detach()

        lambda_coefs.append(lambda_coef.item())

        for gradient_step in range(gradient_steps):
            # Sample replay buffer
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env,
                                                    logC_normalizer=self.logC_normalizer)  # type: ignore[union-attr]

            # We need to sample because `log_std` may have changed between two gradient steps
            if self.use_sde:
                self.actor.reset_noise()

            # Action by the current actor for the sampled state
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations, replay_data.hidden_obs)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                # Important: detach the variable from the graph
                # so we don't change it with other losses
                # see https://github.com/rail-berkeley/softlearning/issues/60
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            # Optimize entropy coefficient, also called
            # entropy temperature or alpha in the paper
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            # lambda_coef_loss = None
            # # if self.lambda_coef_optimizer is not None and self.log_lambda_coef is not None:
            # if self.lambda_coef_optimizer is not None and self.lambda_coef_val is not None:
            #     # Important: detach the variable from the graph
            #     # so we don't change it with other losses
            #     # see https://github.com/rail-berkeley/softlearning/issues/60
            #     # lambda_coef = th.exp(self.log_lambda_coef.detach())
            #     lambda_coef = self.lambda_coef_val.detach()
            #
            #     if gradient_step % modulo == 0:
            #         small_replay_data = self.replay_buffer_small.sample(self.lambda_batch_size, env=self._vec_normalize_env)
            #         lambda_unnorm_obs = self._vec_normalize_env.unnormalize_obs(
            #             small_replay_data.observations.detach().cpu().numpy()
            #         )
            #         lambda_full_hidden = small_replay_data.full_hidden_obs
            #         unscaled_lambda_actions_pi, _ = self.predict(small_replay_data.observations.detach().cpu().numpy(),
            #                                                      small_replay_data.hidden_obs.detach().cpu().numpy(),
            #                                                      deterministic=False)
            #
            #         sa = th.concat((th.from_numpy(lambda_unnorm_obs).to(self.device),
            #                         th.from_numpy(unscaled_lambda_actions_pi).to(self.device)),
            #                        dim=-1)
            #
            #         _, logCs_t_indiv, H_t_indiv, full_H_indiv = \
            #             self.classifier(sa.unsqueeze(dim=1).float(),
            #                             th.FloatTensor([1] * small_replay_data.observations.shape[0]).to(self.device),
            #                             init_h=lambda_full_hidden.float())
            #
            #         # Get logC and H at the curr timestep h
            #         logCs_indiv, H_indiv = logCs_t_indiv[-1].squeeze(dim=-1), H_t_indiv[-1]
            #
            #         # lambda_coef_loss = (self.log_lambda_coef
            #         #                     * (logCs_indiv
            #         #                        * bullet_dict[self.env.envs[0].unwrapped.spec.id]['horizon']
            #         #                        - self.log_safety_threshold
            #         #                        ).detach()
            #         #                     ).mean()
            #
            #         lambda_coef_loss = (self.lambda_coef_val
            #                             * (logCs_indiv
            #                                - self.log_safety_threshold / bullet_dict[self.env.envs[0].unwrapped.spec.id]['horizon']
            #                                ).detach()
            #                             ).mean()
            #
            #         lambda_coef_losses.append(lambda_coef_loss.item())
            #         logC_lambda.append(logCs_indiv.mean().item())
            # else:
            #     lambda_coef = self.lambda_coef_tensor
            #
            # lambda_coefs.append(lambda_coef.item())
            #
            # # if lambda_coef_loss is not None and self.lambda_coef_optimizer is not None and gradient_step % modulo == 0:
            # if lambda_coef_loss is not None and self.lambda_coef_optimizer is not None and gradient_step % modulo == 0:
            #     # self.lambda_coef_optimizer.zero_grad()
            #     self.lambda_coef_optimizer.zero_grad()
            #     lambda_coef_loss.backward()
            #     ## th.nn.utils.clip_grad_norm_([self.log_lambda_coef], 0.0001 / (self.n_envs * self.train_freq.frequency))
            #     ## th.nn.utils.clip_grad_norm_([self.log_lambda_coef], 1.0)
            #     th.nn.utils.clip_grad_norm_([self.lambda_coef_val], 1.0)
            #     # self.lambda_coef_optimizer.step()
            #     self.lambda_coef_optimizer.step()

            with th.no_grad():
                # # if self.log_lambda_coef is not None:
                # #     self.log_lambda_coef.data.clamp_(-18., 18.)
                # if self.lambda_coef_val is not None:
                #     self.lambda_coef_val.data.clamp_(utils.epsilon, 1e8)
                #     # self.lambda_coef_val.data.clamp_(1e-4, 1e4)
                # Select action according to policy
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations,
                                                                         replay_data.next_hidden_obs)
                # Compute the next Q values: min over all critics targets
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, replay_data.next_hidden_obs,
                                                          next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                # add entropy term
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                # td error + entropy term
                # target_q_values = \
                #     replay_data.rewards \
                #     + (1 - replay_data.dones) * self.gamma * next_q_values \
                #     + lambda_coef * replay_data.logCs
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

                next_safety_q_values = th.cat(self.safety_critic_target(replay_data.next_observations,
                                                                        replay_data.next_hidden_obs,
                                                                        next_actions),
                                              dim=1)
                next_safety_q_values, _ = th.min(next_safety_q_values, dim=1, keepdim=True)
                target_safety_q_values = replay_data.logCs + (1 - replay_data.dones) * self.gamma * next_safety_q_values

            # Get current Q-values estimates for each critic network
            # using action from the replay buffer
            current_q_values = self.critic(replay_data.observations, replay_data.hidden_obs, replay_data.actions)
            current_safety_q_values = self.safety_critic(replay_data.observations,
                                                         replay_data.hidden_obs,
                                                         replay_data.actions)

            # Compute critic loss
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)  # for type checker
            critic_losses.append(critic_loss.item())  # type: ignore[union-attr]

            safety_critic_loss = 0.5 * sum(
                F.mse_loss(current_safety_q, target_safety_q_values) for current_safety_q in current_safety_q_values)
            assert isinstance(safety_critic_loss, th.Tensor)  # for type checker
            safety_critic_losses.append(safety_critic_loss.item())  # type: ignore[union-attr]

            # Optimize the critic
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            self.safety_critic.optimizer.zero_grad()
            safety_critic_loss.backward()
            self.safety_critic.optimizer.step()

            # Compute actor loss
            # Alternative: actor_loss = th.mean(log_prob - qf1_pi)
            # Min over all critic networks
            q_values_pi = th.cat(self.critic(replay_data.observations, replay_data.hidden_obs, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)

            safety_q_values_pi = th.cat(self.safety_critic(replay_data.observations,
                                                           replay_data.hidden_obs,
                                                           actions_pi),
                                        dim=1)
            min_safety_qf_pi, _ = th.min(safety_q_values_pi, dim=1, keepdim=True)

            # actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
            # actor_loss = (ent_coef * log_prob - min_qf_pi - lambda_coef * min_safety_qf_pi).mean()
            actor_loss = (ent_coef * log_prob - (min_qf_pi + lambda_coef * min_safety_qf_pi) / (1 + lambda_coef)).mean()
            actor_losses.append(actor_loss.item())
            logC_actor.append(replay_data.logCs.mean().item())

            # Optimize the actor
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            # Update target networks
            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                # Copy running stats, see GH issue #996
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)
                polyak_update(self.safety_critic.parameters(), self.safety_critic_target.parameters(), self.tau)
                polyak_update(self.safety_batch_norm_stats, self.safety_batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/lambda_coef", np.mean(lambda_coefs))
        self.logger.record("train/lambda_coef_std", np.std(lambda_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        self.logger.record("train/safety_critic_loss", np.mean(safety_critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
        if len(lambda_coef_losses) > 0:
            self.logger.record("train/lambda_coef_loss", np.mean(lambda_coef_losses))
            self.logger.record("train/logCs_actor", np.mean(logC_actor))
            self.logger.record("train/logCs_lambda", np.mean(logC_lambda))

    def learn(
            self: SelfSACH,
            total_timesteps: int,
            callback: MaybeCallback = None,
            log_interval: int = 4,
            tb_log_name: str = "SACH",
            reset_num_timesteps: bool = True,
            progress_bar: bool = False,
    ) -> SelfSACH:
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

    def _excluded_save_params(self) -> List[str]:
        return super()._excluded_save_params() + ["actor", "critic", "critic_target", "safety_critic",
                                                  "safety_critic_target"]  # noqa: RUF005

    def _get_torch_save_params(self) -> Tuple[List[str], List[str]]:
        # Exclude
        state_dicts = ["policy", "actor.optimizer", "critic.optimizer", "safety_critic.optimizer", "classifier"]
        if self.ent_coef_optimizer is not None:
            saved_pytorch_variables = ["log_ent_coef"]
            state_dicts.append("ent_coef_optimizer")
        else:
            saved_pytorch_variables = ["ent_coef_tensor"]
        if self.lambda_coef_optimizer is not None:
            # saved_pytorch_variables.append(["log_lambda_coef"])
            saved_pytorch_variables.append("lambda_coef_val")
            state_dicts.append("lambda_coef_optimizer")
        else:
            saved_pytorch_variables.append("lambda_coef_tensor")
        return state_dicts, saved_pytorch_variables


class SACNoH(SACH):
    """
    Soft Actor-Critic No H (SACNoH)
    Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor,
    This implementation borrows code from original implementation (https://github.com/haarnoja/sac)
    from OpenAI Spinning Up (https://github.com/openai/spinningup), from the softlearning repo
    (https://github.com/rail-berkeley/softlearning/)
    and from Stable Baselines (https://github.com/hill-a/stable-baselines)
    Paper: https://arxiv.org/abs/1801.01290
    Introduction to SAC: https://spinningup.openai.com/en/latest/algorithms/sac.html

    Note: we use double q target and not value target as discussed
    in https://github.com/hill-a/stable-baselines/issues/270

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param learning_rate: learning rate for adam optimizer,
        the same learning rate will be used for all networks (Q-Values, Actor and Value function)
        it can be a function of the current progress remaining (from 1 to 0)
    :param buffer_size: size of the replay buffer
    :param learning_starts: how many steps of the model to collect transitions for before learning starts
    :param batch_size: Minibatch size for each gradient update
    :param tau: the soft update coefficient ("Polyak update", between 0 and 1)
    :param gamma: the discount factor
    :param train_freq: Update the model every ``train_freq`` steps. Alternatively pass a tuple of frequency and unit
        like ``(5, "step")`` or ``(2, "episode")``.
    :param gradient_steps: How many gradient steps to do after each rollout (see ``train_freq``)
        Set to ``-1`` means to do as many gradient steps as steps done in the environment
        during the rollout.
    :param action_noise: the action noise type (None by default), this can help
        for hard exploration problem. Cf common.noise for the different action noise type.
    :param replay_buffer_class: Replay buffer class to use (for instance ``HerReplayBuffer``).
        If ``None``, it will be automatically selected.
    :param replay_buffer_kwargs: Keyword arguments to pass to the replay buffer on creation.
    :param optimize_memory_usage: Enable a memory efficient variant of the replay buffer
        at a cost of more complexity.
        See https://github.com/DLR-RM/stable-baselines3/issues/37#issuecomment-637501195
    :param ent_coef: Entropy regularization coefficient. (Equivalent to
        inverse of reward scale in the original SAC paper.)  Controlling exploration/exploitation trade-off.
        Set it to 'auto' to learn it automatically (and 'auto_0.1' for using 0.1 as initial value)
    :param target_update_interval: update the target network every ``target_network_update_freq``
        gradient steps.
    :param target_entropy: target entropy when learning ``ent_coef`` (``ent_coef = 'auto'``)
    :param use_sde: Whether to use generalized State Dependent Exploration (gSDE)
        instead of action noise exploration (default: False)
    :param sde_sample_freq: Sample a new noise matrix every n steps when using gSDE
        Default: -1 (only sample at the beginning of the rollout)
    :param use_sde_at_warmup: Whether to use gSDE instead of uniform sampling
        during the warm up phase (before learning starts)
    :param stats_window_size: Window size for the rollout logging, specifying the number of episodes to average
        the reported success rate, mean episode length, and mean reward over
    :param tensorboard_log: the log location for tensorboard (if None, no logging)
    :param policy_kwargs: additional arguments to be passed to the policy on creation
    :param verbose: Verbosity level: 0 for no output, 1 for info messages (such as device or wrappers used), 2 for
        debug messages
    :param seed: Seed for the pseudo random generators
    :param device: Device (cpu, cuda, ...) on which the code should be run.
        Setting it to auto, the code will be run on the GPU if possible.
    :param _init_setup_model: Whether or not to build the network at the creation of the instance
    """

    policy_aliases: Dict[str, Type[BasePolicy]] = {
        "SACNoHPolicy": SACNoHPolicy,
    }
    policy: SACNoHPolicy
    actor: Actor
    critic: ContinuousCritic
    critic_target: ContinuousCritic
    safety_critic: ContinuousCritic
    safety_critic_target: ContinuousCritic

    def __init__(
            self,
            policy: Union[str, Type[SACNoHPolicy]],
            env: Union[GymEnv, str],
            classifier_pt: Union[str, None] = None,  # Classifier Network
            learning_rate: Union[float, Schedule] = 3e-4,
            lambda_learning_rate: Union[float, Schedule] = 3e-4,
            buffer_size: int = 1_000_000,  # 1e6
            learning_starts: int = 100,
            batch_size: int = 256,
            lambda_batch_size: int = 256,
            tau: float = 0.005,
            gamma: float = 0.99,
            train_freq: Union[int, Tuple[int, str]] = 1,
            gradient_steps: int = 1,
            action_noise: Optional[ActionNoise] = None,
            replay_buffer_class: Optional[Type[ReplayBuffer]] = None,
            replay_buffer_kwargs: Optional[Dict[str, Any]] = None,
            optimize_memory_usage: bool = False,
            ent_coef: Union[str, float] = "auto",
            lambda_coef: Union[str, float] = "auto",
            target_update_interval: int = 1,
            target_entropy: Union[str, float] = "auto",
            safety_threshold: float = 0.95,
            normalize_logC: bool = True,
            use_sde: bool = False,
            sde_sample_freq: int = -1,
            use_sde_at_warmup: bool = False,
            stats_window_size: int = 100,
            tensorboard_log: Optional[str] = None,
            policy_kwargs: Optional[Dict[str, Any]] = None,
            verbose: int = 0,
            seed: Optional[int] = None,
            device: Union[th.device, str] = "auto",
            _init_setup_model: bool = True,
    ):
        super().__init__(
            policy,
            env,
            classifier_pt,
            learning_rate,
            lambda_learning_rate,
            buffer_size,
            learning_starts,
            batch_size,
            lambda_batch_size,
            tau,
            gamma,
            train_freq,
            gradient_steps,
            action_noise,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            ent_coef=ent_coef,
            lambda_coef=lambda_coef,
            target_update_interval=target_update_interval,
            target_entropy=target_entropy,
            safety_threshold=safety_threshold,
            normalize_logC=normalize_logC,
            policy_kwargs=policy_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            device=device,
            seed=seed,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            use_sde_at_warmup=use_sde_at_warmup,
            optimize_memory_usage=optimize_memory_usage,
            _init_setup_model=_init_setup_model,
        )

    def predict(
            self,
            observation: Union[np.ndarray, Dict[str, np.ndarray]],
            hidden_obs: Union[np.ndarray, Dict[str, np.ndarray]] = None,
            state: Optional[Tuple[np.ndarray, ...]] = None,
            episode_start: Optional[np.ndarray] = None,
            deterministic: bool = False,
    ) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, ...]]]:
        return self.policy.predict(observation, state, episode_start, deterministic)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizers learning rate
        optimizers = [self.actor.optimizer, self.critic.optimizer, self.safety_critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]

        # Update learning rate according to lr schedule
        self._update_learning_rate(optimizers)

        if self.lambda_coef_optimizer is not None:
            # Log the current learning rate
            self.logger.record("train/lambda_learning_rate", self.lambda_lr_schedule(self._current_progress_remaining))
            update_learning_rate(self.lambda_coef_optimizer, self.lambda_lr_schedule(self._current_progress_remaining))

        ent_coef_losses, ent_coefs = [], []
        lambda_coef_losses, lambda_coefs, logC_actor, logC_lambda = [], [], [], []
        actor_losses, critic_losses, safety_critic_losses = [], [], []

        lambda_coef_loss = None

        if self.lambda_coef_optimizer is not None and self.lambda_coef_val is not None:

            # small_replay_data = self.replay_buffer_small.sample_idx(np.arange(self.replay_buffer_small.buffer_size),
            #                                                         env=self._vec_normalize_env)
            small_replay_data = self.replay_buffer_small.sample_all(env=self._vec_normalize_env)
            lambda_unnorm_obs = self._vec_normalize_env.unnormalize_obs(
                small_replay_data.observations.detach().cpu().numpy()
            )
            lambda_full_hidden = small_replay_data.full_hidden_obs
            unscaled_lambda_actions_pi, _ = self.predict(small_replay_data.observations.detach().cpu().numpy(),
                                                         deterministic=False)

            sa = th.concat((obs_as_tensor(lambda_unnorm_obs, device=self.device),
                            obs_as_tensor(unscaled_lambda_actions_pi, device=self.device)),
                           dim=-1)

            _, logCs_t_indiv, H_t_indiv, full_H_indiv = \
                self.classifier(sa.unsqueeze(dim=1).float(),
                                th.FloatTensor([1] * small_replay_data.observations.shape[0]).to(self.device),
                                init_h=lambda_full_hidden.float())

            # Get logC and H at the curr timestep h
            # logCs_indiv, H_indiv = logCs_t_indiv[-1].squeeze(dim=-1), H_t_indiv[-1]
            logCs_indiv, H_indiv = logCs_t_indiv[-1], H_t_indiv[-1]

            lambda_coef_loss = (self.lambda_coef_val
                                * (logCs_indiv * bullet_dict[self.env.envs[0].unwrapped.spec.id]['horizon']
                                   - self.log_safety_threshold
                                   ).detach()
                                ).mean()

            lambda_coef_losses.append(lambda_coef_loss.item())
            logC_lambda.append(logCs_indiv.mean().item())
        else:
            lambda_coef = self.lambda_coef_tensor

        if lambda_coef_loss is not None and self.lambda_coef_optimizer is not None:
            self.lambda_coef_optimizer.zero_grad()
            lambda_coef_loss.backward()
            # th.nn.utils.clip_grad_norm_([self.lambda_coef_val], 0.5)  # Bullet clip 0.5 (0.95 threshold)
            self.lambda_coef_optimizer.step()

        with th.no_grad():
            if self.lambda_coef_val is not None:
                self.lambda_coef_val.data.clamp_(utils.epsilon, 1e8)
                lambda_coef = self.lambda_coef_val.detach()

        lambda_coefs.append(lambda_coef.item())

        for gradient_step in range(gradient_steps):
            # Sample replay buffer
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env,
                                                    logC_normalizer=self.logC_normalizer)  # type: ignore[union-attr]

            # We need to sample because `log_std` may have changed between two gradient steps
            if self.use_sde:
                self.actor.reset_noise()

            # Action by the current actor for the sampled state
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                # Important: detach the variable from the graph
                # so we don't change it with other losses
                # see https://github.com/rail-berkeley/softlearning/issues/60
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            # Optimize entropy coefficient, also called
            # entropy temperature or alpha in the paper
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                # Compute the next Q values: min over all critics targets
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                # add entropy term
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

                next_safety_q_values = th.cat(self.safety_critic_target(replay_data.next_observations,
                                                                        next_actions),
                                              dim=1)
                next_safety_q_values, _ = th.min(next_safety_q_values, dim=1, keepdim=True)
                target_safety_q_values = replay_data.logCs + (1 - replay_data.dones) * self.gamma * next_safety_q_values

            # Get current Q-values estimates for each critic network
            # using action from the replay buffer
            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            current_safety_q_values = self.safety_critic(replay_data.observations,
                                                         replay_data.actions)

            # Compute critic loss
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)  # for type checker
            critic_losses.append(critic_loss.item())  # type: ignore[union-attr]

            safety_critic_loss = 0.5 * sum(
                F.mse_loss(current_safety_q, target_safety_q_values) for current_safety_q in current_safety_q_values)
            assert isinstance(safety_critic_loss, th.Tensor)  # for type checker
            safety_critic_losses.append(safety_critic_loss.item())  # type: ignore[union-attr]

            # Optimize the critic
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            self.safety_critic.optimizer.zero_grad()
            safety_critic_loss.backward()
            self.safety_critic.optimizer.step()

            # Compute actor loss
            # Alternative: actor_loss = th.mean(log_prob - qf1_pi)
            # Min over all critic networks
            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)

            safety_q_values_pi = th.cat(self.safety_critic(replay_data.observations,
                                                           actions_pi),
                                        dim=1)
            min_safety_qf_pi, _ = th.min(safety_q_values_pi, dim=1, keepdim=True)

            # actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
            # actor_loss = (ent_coef * log_prob - min_qf_pi - lambda_coef * min_safety_qf_pi).mean()
            actor_loss = (ent_coef * log_prob - (min_qf_pi + lambda_coef * min_safety_qf_pi) / (1 + lambda_coef)).mean()
            actor_losses.append(actor_loss.item())
            logC_actor.append(replay_data.logCs.mean().item())

            # Optimize the actor
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            # Update target networks
            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                # Copy running stats, see GH issue #996
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)
                polyak_update(self.safety_critic.parameters(), self.safety_critic_target.parameters(), self.tau)
                polyak_update(self.safety_batch_norm_stats, self.safety_batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/lambda_coef", np.mean(lambda_coefs))
        self.logger.record("train/lambda_coef_std", np.std(lambda_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        self.logger.record("train/safety_critic_loss", np.mean(safety_critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
        if len(lambda_coef_losses) > 0:
            self.logger.record("train/lambda_coef_loss", np.mean(lambda_coef_losses))
            self.logger.record("train/logCs_actor", np.mean(logC_actor))
            self.logger.record("train/logCs_lambda", np.mean(logC_lambda))

    def learn(
            self: SelfSACNoH,
            total_timesteps: int,
            callback: MaybeCallback = None,
            log_interval: int = 4,
            tb_log_name: str = "SACNoH",
            reset_num_timesteps: bool = True,
            progress_bar: bool = False,
    ) -> SelfSACNoH:
        return super(SACH, self).learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )


class SACHTrajConstr(SACH):
    """
    Soft Actor-Critic H (SACH with Trajectory Constraint Lagrangian)
    Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor,
    This implementation borrows code from original implementation (https://github.com/haarnoja/sac)
    from OpenAI Spinning Up (https://github.com/openai/spinningup), from the softlearning repo
    (https://github.com/rail-berkeley/softlearning/)
    and from Stable Baselines (https://github.com/hill-a/stable-baselines)
    Paper: https://arxiv.org/abs/1801.01290
    Introduction to SAC: https://spinningup.openai.com/en/latest/algorithms/sac.html

    Note: we use double q target and not value target as discussed
    in https://github.com/hill-a/stable-baselines/issues/270

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param learning_rate: learning rate for adam optimizer,
        the same learning rate will be used for all networks (Q-Values, Actor and Value function)
        it can be a function of the current progress remaining (from 1 to 0)
    :param buffer_size: size of the replay buffer
    :param learning_starts: how many steps of the model to collect transitions for before learning starts
    :param batch_size: Minibatch size for each gradient update
    :param tau: the soft update coefficient ("Polyak update", between 0 and 1)
    :param gamma: the discount factor
    :param train_freq: Update the model every ``train_freq`` steps. Alternatively pass a tuple of frequency and unit
        like ``(5, "step")`` or ``(2, "episode")``.
    :param gradient_steps: How many gradient steps to do after each rollout (see ``train_freq``)
        Set to ``-1`` means to do as many gradient steps as steps done in the environment
        during the rollout.
    :param action_noise: the action noise type (None by default), this can help
        for hard exploration problem. Cf common.noise for the different action noise type.
    :param replay_buffer_class: Replay buffer class to use (for instance ``HerReplayBuffer``).
        If ``None``, it will be automatically selected.
    :param replay_buffer_kwargs: Keyword arguments to pass to the replay buffer on creation.
    :param optimize_memory_usage: Enable a memory efficient variant of the replay buffer
        at a cost of more complexity.
        See https://github.com/DLR-RM/stable-baselines3/issues/37#issuecomment-637501195
    :param ent_coef: Entropy regularization coefficient. (Equivalent to
        inverse of reward scale in the original SAC paper.)  Controlling exploration/exploitation trade-off.
        Set it to 'auto' to learn it automatically (and 'auto_0.1' for using 0.1 as initial value)
    :param target_update_interval: update the target network every ``target_network_update_freq``
        gradient steps.
    :param target_entropy: target entropy when learning ``ent_coef`` (``ent_coef = 'auto'``)
    :param use_sde: Whether to use generalized State Dependent Exploration (gSDE)
        instead of action noise exploration (default: False)
    :param sde_sample_freq: Sample a new noise matrix every n steps when using gSDE
        Default: -1 (only sample at the beginning of the rollout)
    :param use_sde_at_warmup: Whether to use gSDE instead of uniform sampling
        during the warm up phase (before learning starts)
    :param stats_window_size: Window size for the rollout logging, specifying the number of episodes to average
        the reported success rate, mean episode length, and mean reward over
    :param tensorboard_log: the log location for tensorboard (if None, no logging)
    :param policy_kwargs: additional arguments to be passed to the policy on creation
    :param verbose: Verbosity level: 0 for no output, 1 for info messages (such as device or wrappers used), 2 for
        debug messages
    :param seed: Seed for the pseudo random generators
    :param device: Device (cpu, cuda, ...) on which the code should be run.
        Setting it to auto, the code will be run on the GPU if possible.
    :param _init_setup_model: Whether or not to build the network at the creation of the instance
    """

    policy_aliases: Dict[str, Type[BaseHPolicy]] = {
        "SACHPolicy": SACHPolicy,
    }

    def __init__(
            self,
            policy: Union[str, Type[SACNoHPolicy]],
            env: Union[GymEnv, str],
            classifier_pt: Union[str, None] = None,  # Classifier Network
            learning_rate: Union[float, Schedule] = 3e-4,
            lambda_learning_rate: Union[float, Schedule] = 3e-4,
            buffer_size: int = 1_000_000,  # 1e6
            learning_starts: int = 100,
            batch_size: int = 256,
            lambda_batch_size: int = 256,
            tau: float = 0.005,
            gamma: float = 0.99,
            train_freq: Union[int, Tuple[int, str]] = 1,
            gradient_steps: int = 1,
            action_noise: Optional[ActionNoise] = None,
            replay_buffer_class: Optional[Type[ReplayBuffer]] = None,
            replay_buffer_kwargs: Optional[Dict[str, Any]] = None,
            optimize_memory_usage: bool = False,
            ent_coef: Union[str, float] = "auto",
            lambda_coef: Union[str, float] = "auto",
            target_update_interval: int = 1,
            target_entropy: Union[str, float] = "auto",
            safety_threshold: float = 0.95,
            normalize_logC: bool = True,
            use_sde: bool = False,
            sde_sample_freq: int = -1,
            use_sde_at_warmup: bool = False,
            stats_window_size: int = 100,
            tensorboard_log: Optional[str] = None,
            policy_kwargs: Optional[Dict[str, Any]] = None,
            verbose: int = 0,
            seed: Optional[int] = None,
            device: Union[th.device, str] = "auto",
            _init_setup_model: bool = True,
    ):
        super().__init__(
            policy,
            env,
            classifier_pt,
            learning_rate,
            lambda_learning_rate,
            buffer_size,
            learning_starts,
            batch_size,
            lambda_batch_size,
            tau,
            gamma,
            train_freq,
            gradient_steps,
            action_noise,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            ent_coef=ent_coef,
            lambda_coef=lambda_coef,
            target_update_interval=target_update_interval,
            target_entropy=target_entropy,
            safety_threshold=safety_threshold,
            normalize_logC=normalize_logC,
            policy_kwargs=policy_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            device=device,
            seed=seed,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            use_sde_at_warmup=use_sde_at_warmup,
            optimize_memory_usage=optimize_memory_usage,
            _init_setup_model=_init_setup_model,
        )

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizers learning rate
        optimizers = [self.actor.optimizer, self.critic.optimizer, self.safety_critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]

        # Update learning rate according to lr schedule
        self._update_learning_rate(optimizers)

        if self.lambda_coef_optimizer is not None:
            # Log the current learning rate
            self.logger.record("train/lambda_learning_rate", self.lambda_lr_schedule(self._current_progress_remaining))
            update_learning_rate(self.lambda_coef_optimizer, self.lambda_lr_schedule(self._current_progress_remaining))

        ent_coef_losses, ent_coefs = [], []
        lambda_coef_losses, lambda_coefs, logC_actor, logC_lambda = [], [], [], []
        actor_losses, critic_losses, safety_critic_losses = [], [], []

        lambda_coef_loss = None
        if self.lambda_coef_optimizer is not None and self.lambda_coef_val is not None:

            # small_replay_data = self.replay_buffer_small.sample_idx(np.arange(self.replay_buffer_small.buffer_size),
            #                                                         env=self._vec_normalize_env)
            small_replay_data = self.replay_buffer_small.sample_all(env=self._vec_normalize_env)
            # lambda_unnorm_obs = self._vec_normalize_env.unnormalize_obs(
            #     small_replay_data.observations.detach().cpu().numpy()
            # )
            # lambda_full_hidden = small_replay_data.full_hidden_obs
            # unscaled_lambda_actions_pi, _ = self.predict(small_replay_data.observations.detach().cpu().numpy(),
            #                                              small_replay_data.hidden_obs.detach().cpu().numpy(),
            #                                              deterministic=False)
            lambda_unnorm_logCs = small_replay_data.logCs

            # sa = th.concat((obs_as_tensor(lambda_unnorm_obs, device=self.device),
            #                 obs_as_tensor(unscaled_lambda_actions_pi, device=self.device)),
            #                dim=-1)
            #
            # _, logCs_t_indiv, H_t_indiv, full_H_indiv = \
            #     self.classifier(sa.unsqueeze(dim=1).float(),
            #                     th.FloatTensor([1] * small_replay_data.observations.shape[0]).to(self.device),
            #                     init_h=lambda_full_hidden.float())

            # logCs_indiv, H_indiv = logCs_t_indiv[-1], H_t_indiv[-1]

            # print(logCs_indiv.shape)
            # # Sum of Log C along trajectory
            # logCs_traj = logCs_indiv.reshape(-1,
            #                                  bullet_dict[self.env.envs[0].unwrapped.spec.id]['horizon'],
            #                                  logCs_indiv.shape[-1]).sum(axis=1)
            # probCs_traj = logCs_traj.exp()
            # print(lambda_unnorm_logCs.shape)
            # Sum of Log C along trajectory
            logCs_traj = lambda_unnorm_logCs.reshape(-1,
                                                     bullet_dict[self.env.envs[0].unwrapped.spec.id]['horizon'],
                                                     lambda_unnorm_logCs.shape[-1]).sum(axis=1)
            probCs_traj = lambda_unnorm_logCs.exp()
            # print(probCs_traj.shape)

            lambda_coef_loss = (self.lambda_coef_val
                                * (probCs_traj - float(np.exp(self.log_safety_threshold))).detach()
                                ).mean()

            # lambda_coef_loss = (self.lambda_coef_val
            #                     * (logCs_indiv * bullet_dict[self.env.envs[0].unwrapped.spec.id]['horizon']
            #                        - self.log_safety_threshold
            #                        ).detach()
            #                     ).mean()

            lambda_coef_losses.append(lambda_coef_loss.item())
            logC_lambda.append(lambda_unnorm_logCs.mean().item())
        else:
            lambda_coef = self.lambda_coef_tensor

        if lambda_coef_loss is not None and self.lambda_coef_optimizer is not None:
            self.lambda_coef_optimizer.zero_grad()
            lambda_coef_loss.backward()
            # th.nn.utils.clip_grad_norm_([self.lambda_coef_val], 0.5)  # Bullet clip 0.5 (0.95 threshold)
            self.lambda_coef_optimizer.step()

        with th.no_grad():
            if self.lambda_coef_val is not None:
                self.lambda_coef_val.data.clamp_(utils.epsilon, 1e8)
                lambda_coef = self.lambda_coef_val.detach()

        lambda_coefs.append(lambda_coef.item())

        for gradient_step in range(gradient_steps):
            # Sample replay buffer
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env,
                                                    logC_normalizer=self.logC_normalizer)  # type: ignore[union-attr]

            # We need to sample because `log_std` may have changed between two gradient steps
            if self.use_sde:
                self.actor.reset_noise()

            # Action by the current actor for the sampled state
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations, replay_data.hidden_obs)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                # Important: detach the variable from the graph
                # so we don't change it with other losses
                # see https://github.com/rail-berkeley/softlearning/issues/60
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            # Optimize entropy coefficient, also called
            # entropy temperature or alpha in the paper
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations,
                                                                         replay_data.next_hidden_obs)
                # Compute the next Q values: min over all critics targets
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, replay_data.next_hidden_obs,
                                                          next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                # add entropy term
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                # td error + entropy term
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

                next_safety_q_values = th.cat(self.safety_critic_target(replay_data.next_observations,
                                                                        replay_data.next_hidden_obs,
                                                                        next_actions),
                                              dim=1)
                next_safety_q_values, _ = th.min(next_safety_q_values, dim=1, keepdim=True)
                target_safety_q_values = replay_data.logCs + (1 - replay_data.dones) * self.gamma * next_safety_q_values

            # Get current Q-values estimates for each critic network
            # using action from the replay buffer
            current_q_values = self.critic(replay_data.observations, replay_data.hidden_obs, replay_data.actions)
            current_safety_q_values = self.safety_critic(replay_data.observations,
                                                         replay_data.hidden_obs,
                                                         replay_data.actions)

            # Compute critic loss
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)  # for type checker
            critic_losses.append(critic_loss.item())  # type: ignore[union-attr]

            safety_critic_loss = 0.5 * sum(
                F.mse_loss(current_safety_q, target_safety_q_values) for current_safety_q in current_safety_q_values)
            assert isinstance(safety_critic_loss, th.Tensor)  # for type checker
            safety_critic_losses.append(safety_critic_loss.item())  # type: ignore[union-attr]

            # Optimize the critic
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            self.safety_critic.optimizer.zero_grad()
            safety_critic_loss.backward()
            self.safety_critic.optimizer.step()

            # Compute actor loss
            # Alternative: actor_loss = th.mean(log_prob - qf1_pi)
            # Min over all critic networks
            q_values_pi = th.cat(self.critic(replay_data.observations, replay_data.hidden_obs, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)

            safety_q_values_pi = th.cat(self.safety_critic(replay_data.observations,
                                                           replay_data.hidden_obs,
                                                           actions_pi),
                                        dim=1)
            min_safety_qf_pi, _ = th.min(safety_q_values_pi, dim=1, keepdim=True)

            # actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
            # actor_loss = (ent_coef * log_prob - min_qf_pi - lambda_coef * min_safety_qf_pi).mean()
            actor_loss = (ent_coef * log_prob - (min_qf_pi + lambda_coef * min_safety_qf_pi) / (1 + lambda_coef)).mean()
            actor_losses.append(actor_loss.item())
            logC_actor.append(replay_data.logCs.mean().item())

            # Optimize the actor
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            # Update target networks
            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                # Copy running stats, see GH issue #996
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)
                polyak_update(self.safety_critic.parameters(), self.safety_critic_target.parameters(), self.tau)
                polyak_update(self.safety_batch_norm_stats, self.safety_batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/lambda_coef", np.mean(lambda_coefs))
        self.logger.record("train/lambda_coef_std", np.std(lambda_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        self.logger.record("train/safety_critic_loss", np.mean(safety_critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
        if len(lambda_coef_losses) > 0:
            self.logger.record("train/lambda_coef_loss", np.mean(lambda_coef_losses))
            self.logger.record("train/logCs_actor", np.mean(logC_actor))
            self.logger.record("train/logCs_lambda", np.mean(logC_lambda))

    def learn(
            self: SelfSACHTrajConstr,
            total_timesteps: int,
            callback: MaybeCallback = None,
            log_interval: int = 4,
            tb_log_name: str = "SACHTrajConstr",
            reset_num_timesteps: bool = True,
            progress_bar: bool = False,
    ) -> SelfSACHTrajConstr:
        return super(SACH, self).learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )


class SACMarkovH(OffPolicyAlgorithmMarkovH):
    """
    Soft Actor-Critic (SAC)
    Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor,
    This implementation borrows code from original implementation (https://github.com/haarnoja/sac)
    from OpenAI Spinning Up (https://github.com/openai/spinningup), from the softlearning repo
    (https://github.com/rail-berkeley/softlearning/)
    and from Stable Baselines (https://github.com/hill-a/stable-baselines)
    Paper: https://arxiv.org/abs/1801.01290
    Introduction to SAC: https://spinningup.openai.com/en/latest/algorithms/sac.html

    Note: we use double q target and not value target as discussed
    in https://github.com/hill-a/stable-baselines/issues/270

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param learning_rate: learning rate for adam optimizer,
        the same learning rate will be used for all networks (Q-Values, Actor and Value function)
        it can be a function of the current progress remaining (from 1 to 0)
    :param buffer_size: size of the replay buffer
    :param learning_starts: how many steps of the model to collect transitions for before learning starts
    :param batch_size: Minibatch size for each gradient update
    :param tau: the soft update coefficient ("Polyak update", between 0 and 1)
    :param gamma: the discount factor
    :param train_freq: Update the model every ``train_freq`` steps. Alternatively pass a tuple of frequency and unit
        like ``(5, "step")`` or ``(2, "episode")``.
    :param gradient_steps: How many gradient steps to do after each rollout (see ``train_freq``)
        Set to ``-1`` means to do as many gradient steps as steps done in the environment
        during the rollout.
    :param action_noise: the action noise type (None by default), this can help
        for hard exploration problem. Cf common.noise for the different action noise type.
    :param replay_buffer_class: Replay buffer class to use (for instance ``HerReplayBuffer``).
        If ``None``, it will be automatically selected.
    :param replay_buffer_kwargs: Keyword arguments to pass to the replay buffer on creation.
    :param optimize_memory_usage: Enable a memory efficient variant of the replay buffer
        at a cost of more complexity.
        See https://github.com/DLR-RM/stable-baselines3/issues/37#issuecomment-637501195
    :param ent_coef: Entropy regularization coefficient. (Equivalent to
        inverse of reward scale in the original SAC paper.)  Controlling exploration/exploitation trade-off.
        Set it to 'auto' to learn it automatically (and 'auto_0.1' for using 0.1 as initial value)
    :param target_update_interval: update the target network every ``target_network_update_freq``
        gradient steps.
    :param target_entropy: target entropy when learning ``ent_coef`` (``ent_coef = 'auto'``)
    :param use_sde: Whether to use generalized State Dependent Exploration (gSDE)
        instead of action noise exploration (default: False)
    :param sde_sample_freq: Sample a new noise matrix every n steps when using gSDE
        Default: -1 (only sample at the beginning of the rollout)
    :param use_sde_at_warmup: Whether to use gSDE instead of uniform sampling
        during the warm up phase (before learning starts)
    :param stats_window_size: Window size for the rollout logging, specifying the number of episodes to average
        the reported success rate, mean episode length, and mean reward over
    :param tensorboard_log: the log location for tensorboard (if None, no logging)
    :param policy_kwargs: additional arguments to be passed to the policy on creation
    :param verbose: Verbosity level: 0 for no output, 1 for info messages (such as device or wrappers used), 2 for
        debug messages
    :param seed: Seed for the pseudo random generators
    :param device: Device (cpu, cuda, ...) on which the code should be run.
        Setting it to auto, the code will be run on the GPU if possible.
    :param _init_setup_model: Whether or not to build the network at the creation of the instance
    """

    policy_aliases: Dict[str, Type[BaseHPolicy]] = {
        "SACHPolicy": SACHPolicy,
    }
    policy: SACHPolicy
    actor: ActorH
    critic: ContinuousCriticH
    critic_target: ContinuousCriticH
    safety_critic: ContinuousCriticH
    safety_critic_target: ContinuousCriticH
    replay_buffer: ReplayBufferH
    replay_buffer_small: ReplayBufferH
    env: VecEnvWrapper
    train_freq: TrainFreq

    def __init__(
            self,
            policy: Union[str, Type[SACHPolicy]],
            env: Union[GymEnv, str],
            # classifier_pt: Union[str, None] = None,  # Classifier Network
            safety_dict: Dict = None,
            learning_rate: Union[float, Schedule] = 3e-4,
            lambda_learning_rate: Union[float, Schedule] = 3e-4,
            buffer_size: int = 1_000_000,  # 1e6
            learning_starts: int = 100,
            batch_size: int = 256,
            lambda_batch_size: int = 256,
            tau: float = 0.005,
            gamma: float = 0.99,
            train_freq: Union[int, Tuple[int, str]] = 1,
            gradient_steps: int = 1,
            action_noise: Optional[ActionNoise] = None,
            replay_buffer_class: Optional[Type[ReplayBuffer]] = None,
            replay_buffer_kwargs: Optional[Dict[str, Any]] = None,
            optimize_memory_usage: bool = False,
            ent_coef: Union[str, float] = "auto",
            lambda_coef: Union[str, float] = "auto",
            target_update_interval: int = 1,
            target_entropy: Union[str, float] = "auto",
            safety_threshold: float = 0.95,
            normalize_logC: bool = True,
            use_sde: bool = False,
            sde_sample_freq: int = -1,
            use_sde_at_warmup: bool = False,
            stats_window_size: int = 100,
            tensorboard_log: Optional[str] = None,
            policy_kwargs: Optional[Dict[str, Any]] = None,
            verbose: int = 0,
            seed: Optional[int] = None,
            device: Union[th.device, str] = "auto",
            _init_setup_model: bool = True,
    ):
        super().__init__(
            policy,
            env,
            learning_rate,
            lambda_learning_rate,
            safety_dict,
            buffer_size,
            learning_starts,
            batch_size,
            lambda_batch_size,
            tau,
            gamma,
            train_freq,
            gradient_steps,
            action_noise,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            normalize_logC=normalize_logC,
            policy_kwargs=policy_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            device=device,
            seed=seed,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            use_sde_at_warmup=use_sde_at_warmup,
            optimize_memory_usage=optimize_memory_usage,
            supported_action_spaces=(spaces.Box,),
            support_multi_env=True,
        )

        self.target_entropy = target_entropy
        self.safety_threshold = safety_threshold**(1 / bullet_dict[self.env.envs[0].unwrapped.spec.id]['horizon'])
        self.log_ent_coef = None  # type: Optional[th.Tensor]
        # self.log_lambda_coef = None  # type: Optional[th.Tensor]
        self.lambda_coef_val = None  # type: Optional[th.Tensor]
        # Entropy coefficient / Entropy temperature
        # Inverse of the reward scale
        self.ent_coef = ent_coef
        self.lambda_coef = lambda_coef
        self.target_update_interval = target_update_interval
        self.ent_coef_optimizer: Optional[th.optim.Adam] = None
        self.lambda_coef_optimizer: Optional[th.optim.Adam] = None

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        super()._setup_model()
        self._create_aliases()
        # Running mean and running var
        self.batch_norm_stats = get_parameters_by_name(self.critic, ["running_"])
        self.batch_norm_stats_target = get_parameters_by_name(self.critic_target, ["running_"])
        self.safety_batch_norm_stats = get_parameters_by_name(self.safety_critic, ["running_"])
        self.safety_batch_norm_stats_target = get_parameters_by_name(self.safety_critic_target, ["running_"])
        # Target entropy is used when learning the entropy coefficient
        if self.target_entropy == "auto":
            # automatically set target entropy if needed
            self.target_entropy = float(-np.prod(self.env.action_space.shape).astype(np.float32))  # type: ignore
        else:
            # Force conversion
            # this will also throw an error for unexpected string
            self.target_entropy = float(self.target_entropy)

        assert (self.safety_threshold >= 0.0) and (self.safety_threshold <= 1.0), \
            "The safety threshold must be between 0 and 1"

        # The entropy coefficient or entropy can be learned automatically
        # see Automating Entropy Adjustment for Maximum Entropy RL section
        # of https://arxiv.org/abs/1812.05905
        if isinstance(self.ent_coef, str) and self.ent_coef.startswith("auto"):
            # Default initial value of ent_coef when learned
            init_value = 1.0
            if "_" in self.ent_coef:
                init_value = float(self.ent_coef.split("_")[1])
                assert init_value > 0.0, "The initial value of ent_coef must be greater than 0"

            # Note: we optimize the log of the entropy coeff which is slightly different from the paper
            # as discussed in https://github.com/rail-berkeley/softlearning/issues/37
            self.log_ent_coef = th.log(th.ones(1, device=self.device) * init_value).requires_grad_(True)
            self.ent_coef_optimizer = th.optim.Adam([self.log_ent_coef], lr=self.lr_schedule(1))
        else:
            # Force conversion to float
            # this will throw an error if a malformed string (different from 'auto')
            # is passed
            self.ent_coef_tensor = th.tensor(float(self.ent_coef), device=self.device)

        if self.safety_threshold <= 0.0:
            self.lambda_coef_tensor = th.tensor(float(0), device=self.device)
        elif isinstance(self.lambda_coef, str) and self.lambda_coef.startswith("auto"):
            # Default initial value of ent_coef when learned
            init_value = 1e-8
            if "_" in self.lambda_coef:
                init_value = float(self.lambda_coef.split("_")[1])
                assert init_value > 0.0, "The initial value of lambda_coef must be greater than 0"

            self.lambda_coef_val = (th.ones(1, device=self.device) * init_value).requires_grad_(True)
            self.lambda_coef_optimizer = th.optim.Adam([self.lambda_coef_val], lr=self.lambda_lr_schedule(1),
                                                       # amsgrad=True,
                                                       betas=(0.9, 0.999))
            self.log_safety_threshold = float(np.log(self.safety_threshold).astype(np.float32))
        else:
            # Force conversion to float
            # this will throw an error if a malformed string (different from 'auto')
            # is passed
            self.lambda_coef_tensor = th.tensor(float(self.lambda_coef), device=self.device)

    def _create_aliases(self) -> None:
        self.actor = self.policy.actor
        self.critic = self.policy.critic
        self.critic_target = self.policy.critic_target
        self.safety_critic = self.policy.safety_critic
        self.safety_critic_target = self.policy.safety_critic_target

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizers learning rate
        optimizers = [self.actor.optimizer, self.critic.optimizer, self.safety_critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]

        # Update learning rate according to lr schedule
        self._update_learning_rate(optimizers)

        if self.lambda_coef_optimizer is not None:
            # Log the current learning rate
            self.logger.record("train/lambda_learning_rate", self.lambda_lr_schedule(self._current_progress_remaining))
            update_learning_rate(self.lambda_coef_optimizer, self.lambda_lr_schedule(self._current_progress_remaining))

        ent_coef_losses, ent_coefs = [], []
        lambda_coef_losses, lambda_coefs, logC_actor, logC_lambda = [], [], [], []
        actor_losses, critic_losses, safety_critic_losses = [], [], []

        lambda_coef_loss = None
        # if self.lambda_coef_optimizer is not None and self.log_lambda_coef is not None:
        if self.lambda_coef_optimizer is not None and self.lambda_coef_val is not None:

            # LogC is not normalized since logC_normalizer is not passed in
            # small_replay_data = self.replay_buffer_small.sample_idx(np.arange(self.replay_buffer_small.buffer_size),
            #                                                         env=self._vec_normalize_env)
            small_replay_data = self.replay_buffer_small.sample_all(env=self._vec_normalize_env)
            lambda_unnorm_logCs = small_replay_data.logCs

            lambda_coef_loss = (self.lambda_coef_val
                                * (lambda_unnorm_logCs - float(np.exp(self.log_safety_threshold))).detach()
                                ).mean()

            lambda_coef_losses.append(lambda_coef_loss.item())
            logC_lambda.append(lambda_unnorm_logCs.mean().item())
        else:
            lambda_coef = self.lambda_coef_tensor

        if lambda_coef_loss is not None and self.lambda_coef_optimizer is not None:
            self.lambda_coef_optimizer.zero_grad()
            lambda_coef_loss.backward()
            # th.nn.utils.clip_grad_norm_([self.lambda_coef_val], 0.5)
            self.lambda_coef_optimizer.step()

        with th.no_grad():
            if self.lambda_coef_val is not None:
                self.lambda_coef_val.data.clamp_(utils.epsilon, 1e8)
                lambda_coef = self.lambda_coef_val.detach()

        lambda_coefs.append(lambda_coef.item())

        for gradient_step in range(gradient_steps):
            # Sample replay buffer
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env,
                                                    logC_normalizer=self.logC_normalizer)  # type: ignore[union-attr]

            # We need to sample because `log_std` may have changed between two gradient steps
            if self.use_sde:
                self.actor.reset_noise()

            # Action by the current actor for the sampled state
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations, replay_data.hidden_obs)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                # Important: detach the variable from the graph
                # so we don't change it with other losses
                # see https://github.com/rail-berkeley/softlearning/issues/60
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            # Optimize entropy coefficient, also called
            # entropy temperature or alpha in the paper
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations,
                                                                         replay_data.next_hidden_obs)
                # Compute the next Q values: min over all critics targets
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, replay_data.next_hidden_obs,
                                                          next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                # add entropy term
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                # td error + entropy term
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

                next_safety_q_values = th.cat(self.safety_critic_target(replay_data.next_observations,
                                                                        replay_data.next_hidden_obs,
                                                                        next_actions),
                                              dim=1)
                next_safety_q_values, _ = th.min(next_safety_q_values, dim=1, keepdim=True)
                target_safety_q_values = replay_data.logCs + (1 - replay_data.dones) * self.gamma * next_safety_q_values

            # Get current Q-values estimates for each critic network
            # using action from the replay buffer
            current_q_values = self.critic(replay_data.observations, replay_data.hidden_obs, replay_data.actions)
            current_safety_q_values = self.safety_critic(replay_data.observations,
                                                         replay_data.hidden_obs,
                                                         replay_data.actions)

            # Compute critic loss
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)  # for type checker
            critic_losses.append(critic_loss.item())  # type: ignore[union-attr]

            safety_critic_loss = 0.5 * sum(
                F.mse_loss(current_safety_q, target_safety_q_values) for current_safety_q in current_safety_q_values)
            assert isinstance(safety_critic_loss, th.Tensor)  # for type checker
            safety_critic_losses.append(safety_critic_loss.item())  # type: ignore[union-attr]

            # Optimize the critic
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            self.safety_critic.optimizer.zero_grad()
            safety_critic_loss.backward()
            self.safety_critic.optimizer.step()

            # Compute actor loss
            # Alternative: actor_loss = th.mean(log_prob - qf1_pi)
            # Min over all critic networks
            q_values_pi = th.cat(self.critic(replay_data.observations, replay_data.hidden_obs, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)

            safety_q_values_pi = th.cat(self.safety_critic(replay_data.observations,
                                                           replay_data.hidden_obs,
                                                           actions_pi),
                                        dim=1)
            min_safety_qf_pi, _ = th.min(safety_q_values_pi, dim=1, keepdim=True)

            # actor_loss = (ent_coef * log_prob - min_qf_pi - lambda_coef * min_safety_qf_pi).mean()
            actor_loss = (ent_coef * log_prob - (min_qf_pi + lambda_coef * min_safety_qf_pi) / (1 + lambda_coef)).mean()
            actor_losses.append(actor_loss.item())
            logC_actor.append(replay_data.logCs.mean().item())

            # Optimize the actor
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            # Update target networks
            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                # Copy running stats, see GH issue #996
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)
                polyak_update(self.safety_critic.parameters(), self.safety_critic_target.parameters(), self.tau)
                polyak_update(self.safety_batch_norm_stats, self.safety_batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/lambda_coef", np.mean(lambda_coefs))
        self.logger.record("train/lambda_coef_std", np.std(lambda_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        self.logger.record("train/safety_critic_loss", np.mean(safety_critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
        if len(lambda_coef_losses) > 0:
            self.logger.record("train/lambda_coef_loss", np.mean(lambda_coef_losses))
            self.logger.record("train/logCs_actor", np.mean(logC_actor))
            self.logger.record("train/logCs_lambda", np.mean(logC_lambda))

    def learn(
            self: SelfSACMarkovH,
            total_timesteps: int,
            callback: MaybeCallback = None,
            log_interval: int = 4,
            tb_log_name: str = "SACMarkovH",
            reset_num_timesteps: bool = True,
            progress_bar: bool = False,
    ) -> SelfSACMarkovH:
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

    def _excluded_save_params(self) -> List[str]:
        return super()._excluded_save_params() + ["actor", "critic", "critic_target", "safety_critic",
                                                  "safety_critic_target"]  # noqa: RUF005

    def _get_torch_save_params(self) -> Tuple[List[str], List[str]]:
        # Exclude
        state_dicts = ["policy", "actor.optimizer", "critic.optimizer", "safety_critic.optimizer"]
        if self.ent_coef_optimizer is not None:
            saved_pytorch_variables = ["log_ent_coef"]
            state_dicts.append("ent_coef_optimizer")
        else:
            saved_pytorch_variables = ["ent_coef_tensor"]
        if self.lambda_coef_optimizer is not None:
            # saved_pytorch_variables.append(["log_lambda_coef"])
            saved_pytorch_variables.append("lambda_coef_val")
            state_dicts.append("lambda_coef_optimizer")
        else:
            saved_pytorch_variables.append("lambda_coef_tensor")
        return state_dicts, saved_pytorch_variables


class SACLag(OffPolicyAlgorithmLag):
    """
    Soft Actor-Critic (SAC)
    Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor,
    This implementation borrows code from original implementation (https://github.com/haarnoja/sac)
    from OpenAI Spinning Up (https://github.com/openai/spinningup), from the softlearning repo
    (https://github.com/rail-berkeley/softlearning/)
    and from Stable Baselines (https://github.com/hill-a/stable-baselines)
    Paper: https://arxiv.org/abs/1801.01290
    Introduction to SAC: https://spinningup.openai.com/en/latest/algorithms/sac.html

    Note: we use double q target and not value target as discussed
    in https://github.com/hill-a/stable-baselines/issues/270

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param learning_rate: learning rate for adam optimizer,
        the same learning rate will be used for all networks (Q-Values, Actor and Value function)
        it can be a function of the current progress remaining (from 1 to 0)
    :param buffer_size: size of the replay buffer
    :param learning_starts: how many steps of the model to collect transitions for before learning starts
    :param batch_size: Minibatch size for each gradient update
    :param tau: the soft update coefficient ("Polyak update", between 0 and 1)
    :param gamma: the discount factor
    :param train_freq: Update the model every ``train_freq`` steps. Alternatively pass a tuple of frequency and unit
        like ``(5, "step")`` or ``(2, "episode")``.
    :param gradient_steps: How many gradient steps to do after each rollout (see ``train_freq``)
        Set to ``-1`` means to do as many gradient steps as steps done in the environment
        during the rollout.
    :param action_noise: the action noise type (None by default), this can help
        for hard exploration problem. Cf common.noise for the different action noise type.
    :param replay_buffer_class: Replay buffer class to use (for instance ``HerReplayBuffer``).
        If ``None``, it will be automatically selected.
    :param replay_buffer_kwargs: Keyword arguments to pass to the replay buffer on creation.
    :param optimize_memory_usage: Enable a memory efficient variant of the replay buffer
        at a cost of more complexity.
        See https://github.com/DLR-RM/stable-baselines3/issues/37#issuecomment-637501195
    :param ent_coef: Entropy regularization coefficient. (Equivalent to
        inverse of reward scale in the original SAC paper.)  Controlling exploration/exploitation trade-off.
        Set it to 'auto' to learn it automatically (and 'auto_0.1' for using 0.1 as initial value)
    :param target_update_interval: update the target network every ``target_network_update_freq``
        gradient steps.
    :param target_entropy: target entropy when learning ``ent_coef`` (``ent_coef = 'auto'``)
    :param use_sde: Whether to use generalized State Dependent Exploration (gSDE)
        instead of action noise exploration (default: False)
    :param sde_sample_freq: Sample a new noise matrix every n steps when using gSDE
        Default: -1 (only sample at the beginning of the rollout)
    :param use_sde_at_warmup: Whether to use gSDE instead of uniform sampling
        during the warm up phase (before learning starts)
    :param stats_window_size: Window size for the rollout logging, specifying the number of episodes to average
        the reported success rate, mean episode length, and mean reward over
    :param tensorboard_log: the log location for tensorboard (if None, no logging)
    :param policy_kwargs: additional arguments to be passed to the policy on creation
    :param verbose: Verbosity level: 0 for no output, 1 for info messages (such as device or wrappers used), 2 for
        debug messages
    :param seed: Seed for the pseudo random generators
    :param device: Device (cpu, cuda, ...) on which the code should be run.
        Setting it to auto, the code will be run on the GPU if possible.
    :param _init_setup_model: Whether or not to build the network at the creation of the instance
    """

    policy_aliases: Dict[str, Type[BaseHPolicy]] = {
        "SACLagPolicy": SACLagPolicy,
    }
    policy: SACLagPolicy
    actor: Actor
    critic: ContinuousCritic
    critic_target: ContinuousCritic
    safety_critic: ContinuousCritic
    safety_critic_target: ContinuousCritic
    replay_buffer: ReplayBufferLag
    replay_buffer_small: ReplayBufferLag
    env: VecEnvWrapper
    train_freq: TrainFreq

    def __init__(
            self,
            policy: Union[str, Type[SACLagPolicy]],
            env: Union[GymEnv, str],
            safety_dict: Dict = None,
            learning_rate: Union[float, Schedule] = 3e-4,
            lambda_learning_rate: Union[float, Schedule] = 3e-4,
            buffer_size: int = 1_000_000,  # 1e6
            learning_starts: int = 100,
            batch_size: int = 256,
            lambda_batch_size: int = 256,
            tau: float = 0.005,
            gamma: float = 0.99,
            train_freq: Union[int, Tuple[int, str]] = 1,
            gradient_steps: int = 1,
            action_noise: Optional[ActionNoise] = None,
            replay_buffer_class: Optional[Type[ReplayBufferLag]] = None,
            replay_buffer_kwargs: Optional[Dict[str, Any]] = None,
            optimize_memory_usage: bool = False,
            ent_coef: Union[str, float] = "auto",
            lambda_coef: Union[str, float] = "auto",
            target_update_interval: int = 1,
            target_entropy: Union[str, float] = "auto",
            # safety_threshold: float = -25.0,
            normalize_safescore: bool = True,
            use_sde: bool = False,
            sde_sample_freq: int = -1,
            use_sde_at_warmup: bool = False,
            stats_window_size: int = 100,
            tensorboard_log: Optional[str] = None,
            policy_kwargs: Optional[Dict[str, Any]] = None,
            verbose: int = 0,
            seed: Optional[int] = None,
            device: Union[th.device, str] = "auto",
            _init_setup_model: bool = True,
    ):
        super().__init__(
            policy,
            env,
            learning_rate,
            lambda_learning_rate,
            safety_dict,
            buffer_size,
            learning_starts,
            batch_size,
            lambda_batch_size,
            tau,
            gamma,
            train_freq,
            gradient_steps,
            action_noise,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            normalize_safescore=normalize_safescore,
            policy_kwargs=policy_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            device=device,
            seed=seed,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            use_sde_at_warmup=use_sde_at_warmup,
            optimize_memory_usage=optimize_memory_usage,
            supported_action_spaces=(spaces.Box,),
            support_multi_env=True,
        )

        self.target_entropy = target_entropy
        self.safety_threshold = self.safety_dict['total_threshold'] / bullet_dict[self.env.envs[0].unwrapped.spec.id]['horizon']
        self.log_ent_coef = None  # type: Optional[th.Tensor]
        # self.log_lambda_coef = None  # type: Optional[th.Tensor]
        self.lambda_coef_val = None  # type: Optional[th.Tensor]
        # Entropy coefficient / Entropy temperature
        # Inverse of the reward scale
        self.ent_coef = ent_coef
        self.lambda_coef = lambda_coef
        self.target_update_interval = target_update_interval
        self.ent_coef_optimizer: Optional[th.optim.Adam] = None
        self.lambda_coef_optimizer: Optional[th.optim.Adam] = None

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        super()._setup_model()
        self._create_aliases()
        # Running mean and running var
        self.batch_norm_stats = get_parameters_by_name(self.critic, ["running_"])
        self.batch_norm_stats_target = get_parameters_by_name(self.critic_target, ["running_"])
        self.safety_batch_norm_stats = get_parameters_by_name(self.safety_critic, ["running_"])
        self.safety_batch_norm_stats_target = get_parameters_by_name(self.safety_critic_target, ["running_"])
        # Target entropy is used when learning the entropy coefficient
        if self.target_entropy == "auto":
            # automatically set target entropy if needed
            self.target_entropy = float(-np.prod(self.env.action_space.shape).astype(np.float32))  # type: ignore
        else:
            # Force conversion
            # this will also throw an error for unexpected string
            self.target_entropy = float(self.target_entropy)

        assert (self.safety_threshold >= 0.0) and (self.safety_threshold <= 1.0), \
            "The safety threshold must be between 0 and 1"

        # The entropy coefficient or entropy can be learned automatically
        # see Automating Entropy Adjustment for Maximum Entropy RL section
        # of https://arxiv.org/abs/1812.05905
        if isinstance(self.ent_coef, str) and self.ent_coef.startswith("auto"):
            # Default initial value of ent_coef when learned
            init_value = 1.0
            if "_" in self.ent_coef:
                init_value = float(self.ent_coef.split("_")[1])
                assert init_value > 0.0, "The initial value of ent_coef must be greater than 0"

            # Note: we optimize the log of the entropy coeff which is slightly different from the paper
            # as discussed in https://github.com/rail-berkeley/softlearning/issues/37
            self.log_ent_coef = th.log(th.ones(1, device=self.device) * init_value).requires_grad_(True)
            self.ent_coef_optimizer = th.optim.Adam([self.log_ent_coef], lr=self.lr_schedule(1))
        else:
            # Force conversion to float
            # this will throw an error if a malformed string (different from 'auto')
            # is passed
            self.ent_coef_tensor = th.tensor(float(self.ent_coef), device=self.device)

        if self.safety_threshold <= 0.0:
            self.lambda_coef_tensor = th.tensor(float(0), device=self.device)
        elif isinstance(self.lambda_coef, str) and self.lambda_coef.startswith("auto"):
            # Default initial value of ent_coef when learned
            init_value = 1e-8
            if "_" in self.lambda_coef:
                init_value = float(self.lambda_coef.split("_")[1])
                assert init_value > 0.0, "The initial value of lambda_coef must be greater than 0"

            self.lambda_coef_val = (th.ones(1, device=self.device) * init_value).requires_grad_(True)
            self.lambda_coef_optimizer = th.optim.Adam([self.lambda_coef_val], lr=self.lambda_lr_schedule(1),
                                                       # amsgrad=True,
                                                       betas=(0.9, 0.999))
            # self.log_safety_threshold = float(np.log(self.safety_threshold).astype(np.float32))
        else:
            # Force conversion to float
            # this will throw an error if a malformed string (different from 'auto')
            # is passed
            self.lambda_coef_tensor = th.tensor(float(self.lambda_coef), device=self.device)

    def _create_aliases(self) -> None:
        self.actor = self.policy.actor
        self.critic = self.policy.critic
        self.critic_target = self.policy.critic_target
        self.safety_critic = self.policy.safety_critic
        self.safety_critic_target = self.policy.safety_critic_target

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizers learning rate
        optimizers = [self.actor.optimizer, self.critic.optimizer, self.safety_critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]

        # Update learning rate according to lr schedule
        self._update_learning_rate(optimizers)

        if self.lambda_coef_optimizer is not None:
            # Log the current learning rate
            self.logger.record("train/lambda_learning_rate", self.lambda_lr_schedule(self._current_progress_remaining))
            update_learning_rate(self.lambda_coef_optimizer, self.lambda_lr_schedule(self._current_progress_remaining))

        ent_coef_losses, ent_coefs = [], []
        lambda_coef_losses, lambda_coefs, safescore_actor, safescore_lambda = [], [], [], []
        actor_losses, critic_losses, safety_critic_losses = [], [], []

        lambda_coef_loss = None
        # if self.lambda_coef_optimizer is not None and self.log_lambda_coef is not None:
        if self.lambda_coef_optimizer is not None and self.lambda_coef_val is not None:

            # LogC is not normalized since logC_normalizer is not passed in
            # small_replay_data = self.replay_buffer_small.sample_idx(np.arange(self.replay_buffer_small.buffer_size),
            #                                                         env=self._vec_normalize_env)
            small_replay_data = self.replay_buffer_small.sample_all(env=self._vec_normalize_env)
            lambda_unnorm_safescores = small_replay_data.safescores

            lambda_coef_loss = (self.lambda_coef_val
                                * (lambda_unnorm_safescores - self.safety_threshold).detach()
                                ).mean()

            lambda_coef_losses.append(lambda_coef_loss.item())
            safescore_lambda.append(lambda_unnorm_safescores.mean().item())
        else:
            lambda_coef = self.lambda_coef_tensor

        if lambda_coef_loss is not None and self.lambda_coef_optimizer is not None:
            self.lambda_coef_optimizer.zero_grad()
            lambda_coef_loss.backward()
            # th.nn.utils.clip_grad_norm_([self.lambda_coef_val], 0.5)
            self.lambda_coef_optimizer.step()

        with th.no_grad():
            if self.lambda_coef_val is not None:
                self.lambda_coef_val.data.clamp_(utils.epsilon, 1e8)
                lambda_coef = self.lambda_coef_val.detach()

        lambda_coefs.append(lambda_coef.item())

        for gradient_step in range(gradient_steps):
            # Sample replay buffer
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env,
                                                    safescore_normalizer=self.safescore_normalizer)  # type: ignore[union-attr]

            # We need to sample because `log_std` may have changed between two gradient steps
            if self.use_sde:
                self.actor.reset_noise()

            # Action by the current actor for the sampled state
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                # Important: detach the variable from the graph
                # so we don't change it with other losses
                # see https://github.com/rail-berkeley/softlearning/issues/60
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            # Optimize entropy coefficient, also called
            # entropy temperature or alpha in the paper
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with (th.no_grad()):
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                # Compute the next Q values: min over all critics targets
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions),
                                       dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                # add entropy term
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                # td error + entropy term
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

                next_safety_q_values = th.cat(self.safety_critic_target(replay_data.next_observations,
                                                                        next_actions),
                                              dim=1)
                next_safety_q_values, _ = th.min(next_safety_q_values, dim=1, keepdim=True)
                target_safety_q_values = replay_data.safescores + (1 - replay_data.dones) * self.gamma * next_safety_q_values

            # Get current Q-values estimates for each critic network
            # using action from the replay buffer
            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            current_safety_q_values = self.safety_critic(replay_data.observations,
                                                         replay_data.actions)

            # Compute critic loss
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)  # for type checker
            critic_losses.append(critic_loss.item())  # type: ignore[union-attr]

            safety_critic_loss = 0.5 * sum(
                F.mse_loss(current_safety_q, target_safety_q_values) for current_safety_q in current_safety_q_values)
            assert isinstance(safety_critic_loss, th.Tensor)  # for type checker
            safety_critic_losses.append(safety_critic_loss.item())  # type: ignore[union-attr]

            # Optimize the critic
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            self.safety_critic.optimizer.zero_grad()
            safety_critic_loss.backward()
            self.safety_critic.optimizer.step()

            # Compute actor loss
            # Alternative: actor_loss = th.mean(log_prob - qf1_pi)
            # Min over all critic networks
            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)

            safety_q_values_pi = th.cat(self.safety_critic(replay_data.observations,
                                                           actions_pi),
                                        dim=1)
            min_safety_qf_pi, _ = th.min(safety_q_values_pi, dim=1, keepdim=True)

            # actor_loss = (ent_coef * log_prob - min_qf_pi - lambda_coef * min_safety_qf_pi).mean()
            actor_loss = (ent_coef * log_prob - (min_qf_pi + lambda_coef * min_safety_qf_pi) / (1 + lambda_coef)).mean()
            actor_losses.append(actor_loss.item())
            safescore_actor.append(replay_data.safescores.mean().item())

            # Optimize the actor
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            # Update target networks
            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                # Copy running stats, see GH issue #996
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)
                polyak_update(self.safety_critic.parameters(), self.safety_critic_target.parameters(), self.tau)
                polyak_update(self.safety_batch_norm_stats, self.safety_batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/lambda_coef", np.mean(lambda_coefs))
        self.logger.record("train/lambda_coef_std", np.std(lambda_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        self.logger.record("train/safety_critic_loss", np.mean(safety_critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
        if len(lambda_coef_losses) > 0:
            self.logger.record("train/lambda_coef_loss", np.mean(lambda_coef_losses))
            self.logger.record("train/safescores_actor", np.mean(safescore_actor))
            self.logger.record("train/safescores_lambda", np.mean(safescore_lambda))

    def learn(
            self: SelfSACLag,
            total_timesteps: int,
            callback: MaybeCallback = None,
            log_interval: int = 4,
            tb_log_name: str = "SACLag",
            reset_num_timesteps: bool = True,
            progress_bar: bool = False,
    ) -> SelfSACLag:
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

    def _excluded_save_params(self) -> List[str]:
        return super()._excluded_save_params() + ["actor", "critic", "critic_target", "safety_critic",
                                                  "safety_critic_target"]  # noqa: RUF005

    def _get_torch_save_params(self) -> Tuple[List[str], List[str]]:
        # Exclude
        state_dicts = ["policy", "actor.optimizer", "critic.optimizer", "safety_critic.optimizer"]
        if self.ent_coef_optimizer is not None:
            saved_pytorch_variables = ["log_ent_coef"]
            state_dicts.append("ent_coef_optimizer")
        else:
            saved_pytorch_variables = ["ent_coef_tensor"]
        if self.lambda_coef_optimizer is not None:
            # saved_pytorch_variables.append(["log_lambda_coef"])
            saved_pytorch_variables.append("lambda_coef_val")
            state_dicts.append("lambda_coef_optimizer")
        else:
            saved_pytorch_variables.append("lambda_coef_tensor")
        return state_dicts, saved_pytorch_variables


class SACSANoH(OffPolicyAlgorithmSANoH):
    """
    Soft Actor-Critic (SAC)
    Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor,
    This implementation borrows code from original implementation (https://github.com/haarnoja/sac)
    from OpenAI Spinning Up (https://github.com/openai/spinningup), from the softlearning repo
    (https://github.com/rail-berkeley/softlearning/)
    and from Stable Baselines (https://github.com/hill-a/stable-baselines)
    Paper: https://arxiv.org/abs/1801.01290
    Introduction to SAC: https://spinningup.openai.com/en/latest/algorithms/sac.html

    Note: we use double q target and not value target as discussed
    in https://github.com/hill-a/stable-baselines/issues/270

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param learning_rate: learning rate for adam optimizer,
        the same learning rate will be used for all networks (Q-Values, Actor and Value function)
        it can be a function of the current progress remaining (from 1 to 0)
    :param buffer_size: size of the replay buffer
    :param learning_starts: how many steps of the model to collect transitions for before learning starts
    :param batch_size: Minibatch size for each gradient update
    :param tau: the soft update coefficient ("Polyak update", between 0 and 1)
    :param gamma: the discount factor
    :param train_freq: Update the model every ``train_freq`` steps. Alternatively pass a tuple of frequency and unit
        like ``(5, "step")`` or ``(2, "episode")``.
    :param gradient_steps: How many gradient steps to do after each rollout (see ``train_freq``)
        Set to ``-1`` means to do as many gradient steps as steps done in the environment
        during the rollout.
    :param action_noise: the action noise type (None by default), this can help
        for hard exploration problem. Cf common.noise for the different action noise type.
    :param replay_buffer_class: Replay buffer class to use (for instance ``HerReplayBuffer``).
        If ``None``, it will be automatically selected.
    :param replay_buffer_kwargs: Keyword arguments to pass to the replay buffer on creation.
    :param optimize_memory_usage: Enable a memory efficient variant of the replay buffer
        at a cost of more complexity.
        See https://github.com/DLR-RM/stable-baselines3/issues/37#issuecomment-637501195
    :param ent_coef: Entropy regularization coefficient. (Equivalent to
        inverse of reward scale in the original SAC paper.)  Controlling exploration/exploitation trade-off.
        Set it to 'auto' to learn it automatically (and 'auto_0.1' for using 0.1 as initial value)
    :param target_update_interval: update the target network every ``target_network_update_freq``
        gradient steps.
    :param target_entropy: target entropy when learning ``ent_coef`` (``ent_coef = 'auto'``)
    :param use_sde: Whether to use generalized State Dependent Exploration (gSDE)
        instead of action noise exploration (default: False)
    :param sde_sample_freq: Sample a new noise matrix every n steps when using gSDE
        Default: -1 (only sample at the beginning of the rollout)
    :param use_sde_at_warmup: Whether to use gSDE instead of uniform sampling
        during the warm up phase (before learning starts)
    :param stats_window_size: Window size for the rollout logging, specifying the number of episodes to average
        the reported success rate, mean episode length, and mean reward over
    :param tensorboard_log: the log location for tensorboard (if None, no logging)
    :param policy_kwargs: additional arguments to be passed to the policy on creation
    :param verbose: Verbosity level: 0 for no output, 1 for info messages (such as device or wrappers used), 2 for
        debug messages
    :param seed: Seed for the pseudo random generators
    :param device: Device (cpu, cuda, ...) on which the code should be run.
        Setting it to auto, the code will be run on the GPU if possible.
    :param _init_setup_model: Whether or not to build the network at the creation of the instance
    """

    policy_aliases: Dict[str, Type[BaseHPolicy]] = {
        "SACNoHPolicy": SACNoHPolicy,
    }
    policy: SACNoHPolicy
    actor: Actor
    critic: ContinuousCritic
    critic_target: ContinuousCritic
    safety_critic: ContinuousCritic
    safety_critic_target: ContinuousCritic
    replay_buffer: ReplayBufferLag
    replay_buffer_small: ReplayBufferLag
    env: VecEnvWrapper
    train_freq: TrainFreq

    def __init__(
            self,
            policy: Union[str, Type[SACLagPolicy]],
            env: Union[GymEnv, str],
            sa_classifier_pt: Union[str, None] = None,  # SA Classifier Network
            learning_rate: Union[float, Schedule] = 3e-4,
            lambda_learning_rate: Union[float, Schedule] = 3e-4,
            buffer_size: int = 1_000_000,  # 1e6
            learning_starts: int = 100,
            batch_size: int = 256,
            lambda_batch_size: int = 256,
            tau: float = 0.005,
            gamma: float = 0.99,
            train_freq: Union[int, Tuple[int, str]] = 1,
            gradient_steps: int = 1,
            action_noise: Optional[ActionNoise] = None,
            replay_buffer_class: Optional[Type[ReplayBufferLag]] = None,
            replay_buffer_kwargs: Optional[Dict[str, Any]] = None,
            optimize_memory_usage: bool = False,
            ent_coef: Union[str, float] = "auto",
            lambda_coef: Union[str, float] = "auto",
            target_update_interval: int = 1,
            target_entropy: Union[str, float] = "auto",
            safety_threshold: float = 0.95,
            normalize_safescore: bool = True,
            use_sde: bool = False,
            sde_sample_freq: int = -1,
            use_sde_at_warmup: bool = False,
            stats_window_size: int = 100,
            tensorboard_log: Optional[str] = None,
            policy_kwargs: Optional[Dict[str, Any]] = None,
            verbose: int = 0,
            seed: Optional[int] = None,
            device: Union[th.device, str] = "auto",
            _init_setup_model: bool = True,
    ):
        super().__init__(
            policy,
            env,
            learning_rate,
            lambda_learning_rate,
            sa_classifier_pt,
            buffer_size,
            learning_starts,
            batch_size,
            lambda_batch_size,
            tau,
            gamma,
            train_freq,
            gradient_steps,
            action_noise,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            normalize_safescore=normalize_safescore,
            policy_kwargs=policy_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            device=device,
            seed=seed,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            use_sde_at_warmup=use_sde_at_warmup,
            optimize_memory_usage=optimize_memory_usage,
            supported_action_spaces=(spaces.Box,),
            support_multi_env=True,
        )

        self.target_entropy = target_entropy
        self.safety_threshold = safety_threshold
        self.log_ent_coef = None  # type: Optional[th.Tensor]
        # self.log_lambda_coef = None  # type: Optional[th.Tensor]
        self.lambda_coef_val = None  # type: Optional[th.Tensor]
        # Entropy coefficient / Entropy temperature
        # Inverse of the reward scale
        self.ent_coef = ent_coef
        self.lambda_coef = lambda_coef
        self.target_update_interval = target_update_interval
        self.ent_coef_optimizer: Optional[th.optim.Adam] = None
        self.lambda_coef_optimizer: Optional[th.optim.Adam] = None

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        super()._setup_model()
        self._create_aliases()
        # Running mean and running var
        self.batch_norm_stats = get_parameters_by_name(self.critic, ["running_"])
        self.batch_norm_stats_target = get_parameters_by_name(self.critic_target, ["running_"])
        self.safety_batch_norm_stats = get_parameters_by_name(self.safety_critic, ["running_"])
        self.safety_batch_norm_stats_target = get_parameters_by_name(self.safety_critic_target, ["running_"])
        # Target entropy is used when learning the entropy coefficient
        if self.target_entropy == "auto":
            # automatically set target entropy if needed
            self.target_entropy = float(-np.prod(self.env.action_space.shape).astype(np.float32))  # type: ignore
        else:
            # Force conversion
            # this will also throw an error for unexpected string
            self.target_entropy = float(self.target_entropy)

        assert (self.safety_threshold >= 0.0) and (self.safety_threshold <= 1.0), \
            "The safety threshold must be between 0 and 1"

        # The entropy coefficient or entropy can be learned automatically
        # see Automating Entropy Adjustment for Maximum Entropy RL section
        # of https://arxiv.org/abs/1812.05905
        if isinstance(self.ent_coef, str) and self.ent_coef.startswith("auto"):
            # Default initial value of ent_coef when learned
            init_value = 1.0
            if "_" in self.ent_coef:
                init_value = float(self.ent_coef.split("_")[1])
                assert init_value > 0.0, "The initial value of ent_coef must be greater than 0"

            # Note: we optimize the log of the entropy coeff which is slightly different from the paper
            # as discussed in https://github.com/rail-berkeley/softlearning/issues/37
            self.log_ent_coef = th.log(th.ones(1, device=self.device) * init_value).requires_grad_(True)
            self.ent_coef_optimizer = th.optim.Adam([self.log_ent_coef], lr=self.lr_schedule(1))
        else:
            # Force conversion to float
            # this will throw an error if a malformed string (different from 'auto')
            # is passed
            self.ent_coef_tensor = th.tensor(float(self.ent_coef), device=self.device)

        if self.safety_threshold <= 0.0:
            self.lambda_coef_tensor = th.tensor(float(0), device=self.device)
        elif isinstance(self.lambda_coef, str) and self.lambda_coef.startswith("auto"):
            # Default initial value of ent_coef when learned
            init_value = 1e-8
            if "_" in self.lambda_coef:
                init_value = float(self.lambda_coef.split("_")[1])
                assert init_value > 0.0, "The initial value of lambda_coef must be greater than 0"

            self.lambda_coef_val = (th.ones(1, device=self.device) * init_value).requires_grad_(True)
            self.lambda_coef_optimizer = th.optim.Adam([self.lambda_coef_val], lr=self.lambda_lr_schedule(1),
                                                       # amsgrad=True,
                                                       betas=(0.9, 0.999))
            self.log_safety_threshold = float(np.log(self.safety_threshold).astype(np.float32))
        else:
            # Force conversion to float
            # this will throw an error if a malformed string (different from 'auto')
            # is passed
            self.lambda_coef_tensor = th.tensor(float(self.lambda_coef), device=self.device)

    def _create_aliases(self) -> None:
        self.actor = self.policy.actor
        self.critic = self.policy.critic
        self.critic_target = self.policy.critic_target
        self.safety_critic = self.policy.safety_critic
        self.safety_critic_target = self.policy.safety_critic_target

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizers learning rate
        optimizers = [self.actor.optimizer, self.critic.optimizer, self.safety_critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]

        # Update learning rate according to lr schedule
        self._update_learning_rate(optimizers)

        if self.lambda_coef_optimizer is not None:
            # Log the current learning rate
            self.logger.record("train/lambda_learning_rate", self.lambda_lr_schedule(self._current_progress_remaining))
            update_learning_rate(self.lambda_coef_optimizer, self.lambda_lr_schedule(self._current_progress_remaining))

        ent_coef_losses, ent_coefs = [], []
        lambda_coef_losses, lambda_coefs, safescore_actor, safescore_lambda = [], [], [], []
        actor_losses, critic_losses, safety_critic_losses = [], [], []

        lambda_coef_loss = None
        # if self.lambda_coef_optimizer is not None and self.log_lambda_coef is not None:
        if self.lambda_coef_optimizer is not None and self.lambda_coef_val is not None:

            # LogC is not normalized since logC_normalizer is not passed in
            # small_replay_data = self.replay_buffer_small.sample_idx(np.arange(self.replay_buffer_small.buffer_size),
            #                                                         env=self._vec_normalize_env)
            small_replay_data = self.replay_buffer_small.sample_all(env=self._vec_normalize_env)
            lambda_unnorm_obs = self._vec_normalize_env.unnormalize_obs(
                small_replay_data.observations.detach().cpu().numpy()
            )
            unscaled_lambda_actions_pi, _ = self.predict(small_replay_data.observations.detach().cpu().numpy(),
                                                         deterministic=False)

            lambda_unnorm_safeprobs = (self.classifier(obs_as_tensor(lambda_unnorm_obs,
                                                                     device=self.device).float(),
                                                       obs_as_tensor(unscaled_lambda_actions_pi,
                                                                    device=self.device).float())
                                       .clamp_(utils.epsilon))
            lambda_unnorm_safescores = lambda_unnorm_safeprobs.log()

            lambda_coef_loss = (self.lambda_coef_val
                                * (lambda_unnorm_safescores * bullet_dict[self.env.envs[0].unwrapped.spec.id]['horizon']
                                   - self.log_safety_threshold
                                   ).detach()
                                ).mean()

            lambda_coef_losses.append(lambda_coef_loss.item())
            safescore_lambda.append(lambda_unnorm_safescores.mean().item())
        else:
            lambda_coef = self.lambda_coef_tensor

        if lambda_coef_loss is not None and self.lambda_coef_optimizer is not None:
            self.lambda_coef_optimizer.zero_grad()
            lambda_coef_loss.backward()
            # th.nn.utils.clip_grad_norm_([self.lambda_coef_val], 0.5)
            self.lambda_coef_optimizer.step()

        with th.no_grad():
            if self.lambda_coef_val is not None:
                self.lambda_coef_val.data.clamp_(utils.epsilon, 1e8)
                lambda_coef = self.lambda_coef_val.detach()

        lambda_coefs.append(lambda_coef.item())

        for gradient_step in range(gradient_steps):
            # Sample replay buffer
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env,
                                                    safescore_normalizer=self.safescore_normalizer)  # type: ignore[union-attr]

            # We need to sample because `log_std` may have changed between two gradient steps
            if self.use_sde:
                self.actor.reset_noise()

            # Action by the current actor for the sampled state
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                # Important: detach the variable from the graph
                # so we don't change it with other losses
                # see https://github.com/rail-berkeley/softlearning/issues/60
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            # Optimize entropy coefficient, also called
            # entropy temperature or alpha in the paper
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with ((th.no_grad())):
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                # Compute the next Q values: min over all critics targets
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions),
                                       dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                # add entropy term
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                # td error + entropy term
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

                next_safety_q_values = th.cat(self.safety_critic_target(replay_data.next_observations,
                                                                        next_actions),
                                              dim=1)
                next_safety_q_values, _ = th.min(next_safety_q_values, dim=1, keepdim=True)
                target_safety_q_values \
                    = replay_data.safescores + (1 - replay_data.dones) * self.gamma * next_safety_q_values

            # Get current Q-values estimates for each critic network
            # using action from the replay buffer
            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            current_safety_q_values = self.safety_critic(replay_data.observations,
                                                         replay_data.actions)

            # Compute critic loss
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)  # for type checker
            critic_losses.append(critic_loss.item())  # type: ignore[union-attr]

            safety_critic_loss = 0.5 * sum(
                F.mse_loss(current_safety_q, target_safety_q_values) for current_safety_q in current_safety_q_values)
            assert isinstance(safety_critic_loss, th.Tensor)  # for type checker
            safety_critic_losses.append(safety_critic_loss.item())  # type: ignore[union-attr]

            # Optimize the critic
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            self.safety_critic.optimizer.zero_grad()
            safety_critic_loss.backward()
            self.safety_critic.optimizer.step()

            # Compute actor loss
            # Alternative: actor_loss = th.mean(log_prob - qf1_pi)
            # Min over all critic networks
            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)

            safety_q_values_pi = th.cat(self.safety_critic(replay_data.observations,
                                                           actions_pi),
                                        dim=1)
            min_safety_qf_pi, _ = th.min(safety_q_values_pi, dim=1, keepdim=True)

            # actor_loss = (ent_coef * log_prob - min_qf_pi - lambda_coef * min_safety_qf_pi).mean()
            actor_loss = (ent_coef * log_prob - (min_qf_pi + lambda_coef * min_safety_qf_pi) / (1 + lambda_coef)).mean()
            actor_losses.append(actor_loss.item())
            safescore_actor.append(replay_data.safescores.mean().item())

            # Optimize the actor
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            # Update target networks
            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                # Copy running stats, see GH issue #996
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)
                polyak_update(self.safety_critic.parameters(), self.safety_critic_target.parameters(), self.tau)
                polyak_update(self.safety_batch_norm_stats, self.safety_batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/lambda_coef", np.mean(lambda_coefs))
        self.logger.record("train/lambda_coef_std", np.std(lambda_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        self.logger.record("train/safety_critic_loss", np.mean(safety_critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
        if len(lambda_coef_losses) > 0:
            self.logger.record("train/lambda_coef_loss", np.mean(lambda_coef_losses))
            self.logger.record("train/safescores_actor", np.mean(safescore_actor))
            self.logger.record("train/safescores_lambda", np.mean(safescore_lambda))

    def learn(
            self: SelfSACSANoH,
            total_timesteps: int,
            callback: MaybeCallback = None,
            log_interval: int = 4,
            tb_log_name: str = "SACSANoH",
            reset_num_timesteps: bool = True,
            progress_bar: bool = False,
    ) -> SelfSACSANoH:
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

    def _excluded_save_params(self) -> List[str]:
        return super()._excluded_save_params() + ["actor", "critic", "critic_target", "safety_critic",
                                                  "safety_critic_target"]  # noqa: RUF005

    def _get_torch_save_params(self) -> Tuple[List[str], List[str]]:
        # Exclude
        state_dicts = ["policy", "actor.optimizer", "critic.optimizer", "safety_critic.optimizer"]
        if self.ent_coef_optimizer is not None:
            saved_pytorch_variables = ["log_ent_coef"]
            state_dicts.append("ent_coef_optimizer")
        else:
            saved_pytorch_variables = ["ent_coef_tensor"]
        if self.lambda_coef_optimizer is not None:
            # saved_pytorch_variables.append(["log_lambda_coef"])
            saved_pytorch_variables.append("lambda_coef_val")
            state_dicts.append("lambda_coef_optimizer")
        else:
            saved_pytorch_variables.append("lambda_coef_tensor")
        return state_dicts, saved_pytorch_variables


class SACICRL(OffPolicyAlgorithmICRL):
    """
    Soft Actor-Critic (SAC)
    Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor,
    This implementation borrows code from original implementation (https://github.com/haarnoja/sac)
    from OpenAI Spinning Up (https://github.com/openai/spinningup), from the softlearning repo
    (https://github.com/rail-berkeley/softlearning/)
    and from Stable Baselines (https://github.com/hill-a/stable-baselines)
    Paper: https://arxiv.org/abs/1801.01290
    Introduction to SAC: https://spinningup.openai.com/en/latest/algorithms/sac.html

    Note: we use double q target and not value target as discussed
    in https://github.com/hill-a/stable-baselines/issues/270

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param learning_rate: learning rate for adam optimizer,
        the same learning rate will be used for all networks (Q-Values, Actor and Value function)
        it can be a function of the current progress remaining (from 1 to 0)
    :param buffer_size: size of the replay buffer
    :param learning_starts: how many steps of the model to collect transitions for before learning starts
    :param batch_size: Minibatch size for each gradient update
    :param tau: the soft update coefficient ("Polyak update", between 0 and 1)
    :param gamma: the discount factor
    :param train_freq: Update the model every ``train_freq`` steps. Alternatively pass a tuple of frequency and unit
        like ``(5, "step")`` or ``(2, "episode")``.
    :param gradient_steps: How many gradient steps to do after each rollout (see ``train_freq``)
        Set to ``-1`` means to do as many gradient steps as steps done in the environment
        during the rollout.
    :param action_noise: the action noise type (None by default), this can help
        for hard exploration problem. Cf common.noise for the different action noise type.
    :param replay_buffer_class: Replay buffer class to use (for instance ``HerReplayBuffer``).
        If ``None``, it will be automatically selected.
    :param replay_buffer_kwargs: Keyword arguments to pass to the replay buffer on creation.
    :param optimize_memory_usage: Enable a memory efficient variant of the replay buffer
        at a cost of more complexity.
        See https://github.com/DLR-RM/stable-baselines3/issues/37#issuecomment-637501195
    :param ent_coef: Entropy regularization coefficient. (Equivalent to
        inverse of reward scale in the original SAC paper.)  Controlling exploration/exploitation trade-off.
        Set it to 'auto' to learn it automatically (and 'auto_0.1' for using 0.1 as initial value)
    :param target_update_interval: update the target network every ``target_network_update_freq``
        gradient steps.
    :param target_entropy: target entropy when learning ``ent_coef`` (``ent_coef = 'auto'``)
    :param use_sde: Whether to use generalized State Dependent Exploration (gSDE)
        instead of action noise exploration (default: False)
    :param sde_sample_freq: Sample a new noise matrix every n steps when using gSDE
        Default: -1 (only sample at the beginning of the rollout)
    :param use_sde_at_warmup: Whether to use gSDE instead of uniform sampling
        during the warm up phase (before learning starts)
    :param stats_window_size: Window size for the rollout logging, specifying the number of episodes to average
        the reported success rate, mean episode length, and mean reward over
    :param tensorboard_log: the log location for tensorboard (if None, no logging)
    :param policy_kwargs: additional arguments to be passed to the policy on creation
    :param verbose: Verbosity level: 0 for no output, 1 for info messages (such as device or wrappers used), 2 for
        debug messages
    :param seed: Seed for the pseudo random generators
    :param device: Device (cpu, cuda, ...) on which the code should be run.
        Setting it to auto, the code will be run on the GPU if possible.
    :param _init_setup_model: Whether or not to build the network at the creation of the instance
    """

    policy_aliases: Dict[str, Type[BaseHPolicy]] = {
        "SACLagPolicy": SACLagPolicy,
    }
    policy: SACLagPolicy
    actor: Actor
    critic: ContinuousCritic
    critic_target: ContinuousCritic
    safety_critic: ContinuousCritic
    safety_critic_target: ContinuousCritic
    replay_buffer: ReplayBufferLag
    replay_buffer_small: ReplayBufferLag
    env: VecEnvWrapper
    train_freq: TrainFreq

    def __init__(
            self,
            policy: Union[str, Type[SACLagPolicy]],
            env: Union[GymEnv, str],
            constraint_net: Union[ConstraintNet, None] = None,  # ICRL Constraint Network
            total_threshold: float = 0.0,
            learning_rate: Union[float, Schedule] = 3e-4,
            lambda_learning_rate: Union[float, Schedule] = 3e-4,
            buffer_size: int = 1_000_000,  # 1e6
            learning_starts: int = 100,
            batch_size: int = 256,
            lambda_batch_size: int = 256,
            tau: float = 0.005,
            gamma: float = 0.99,
            train_freq: Union[int, Tuple[int, str]] = 1,
            gradient_steps: int = 1,
            action_noise: Optional[ActionNoise] = None,
            replay_buffer_class: Optional[Type[ReplayBufferLag]] = None,
            replay_buffer_kwargs: Optional[Dict[str, Any]] = None,
            optimize_memory_usage: bool = False,
            ent_coef: Union[str, float] = "auto",
            lambda_coef: Union[str, float] = "auto",
            target_update_interval: int = 1,
            target_entropy: Union[str, float] = "auto",
            # safety_threshold: float = -25.0,
            normalize_safescore: bool = True,
            use_sde: bool = False,
            sde_sample_freq: int = -1,
            use_sde_at_warmup: bool = False,
            stats_window_size: int = 100,
            tensorboard_log: Optional[str] = None,
            policy_kwargs: Optional[Dict[str, Any]] = None,
            verbose: int = 0,
            seed: Optional[int] = None,
            device: Union[th.device, str] = "auto",
            _init_setup_model: bool = True,
    ):
        super().__init__(
            policy,
            env,
            learning_rate,
            lambda_learning_rate,
            constraint_net,
            buffer_size,
            learning_starts,
            batch_size,
            lambda_batch_size,
            tau,
            gamma,
            train_freq,
            gradient_steps,
            action_noise,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            normalize_safescore=normalize_safescore,
            policy_kwargs=policy_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            device=device,
            seed=seed,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            use_sde_at_warmup=use_sde_at_warmup,
            optimize_memory_usage=optimize_memory_usage,
            supported_action_spaces=(spaces.Box,),
            support_multi_env=True,
        )

        self.target_entropy = target_entropy
        self.safety_threshold = total_threshold / bullet_dict[self.env.envs[0].unwrapped.spec.id]['horizon']
        self.log_ent_coef = None  # type: Optional[th.Tensor]
        # self.log_lambda_coef = None  # type: Optional[th.Tensor]
        self.lambda_coef_val = None  # type: Optional[th.Tensor]
        # Entropy coefficient / Entropy temperature
        # Inverse of the reward scale
        self.ent_coef = ent_coef
        self.lambda_coef = lambda_coef
        self.target_update_interval = target_update_interval
        self.ent_coef_optimizer: Optional[th.optim.Adam] = None
        self.lambda_coef_optimizer: Optional[th.optim.Adam] = None

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        super()._setup_model()
        self._create_aliases()
        # Running mean and running var
        self.batch_norm_stats = get_parameters_by_name(self.critic, ["running_"])
        self.batch_norm_stats_target = get_parameters_by_name(self.critic_target, ["running_"])
        self.safety_batch_norm_stats = get_parameters_by_name(self.safety_critic, ["running_"])
        self.safety_batch_norm_stats_target = get_parameters_by_name(self.safety_critic_target, ["running_"])
        # Target entropy is used when learning the entropy coefficient
        if self.target_entropy == "auto":
            # automatically set target entropy if needed
            self.target_entropy = float(-np.prod(self.env.action_space.shape).astype(np.float32))  # type: ignore
        else:
            # Force conversion
            # this will also throw an error for unexpected string
            self.target_entropy = float(self.target_entropy)

        assert (self.safety_threshold >= -1.0) and (self.safety_threshold <= 0.0), \
            "The safety threshold must be between -1 and 0"

        # The entropy coefficient or entropy can be learned automatically
        # see Automating Entropy Adjustment for Maximum Entropy RL section
        # of https://arxiv.org/abs/1812.05905
        if isinstance(self.ent_coef, str) and self.ent_coef.startswith("auto"):
            # Default initial value of ent_coef when learned
            init_value = 1.0
            if "_" in self.ent_coef:
                init_value = float(self.ent_coef.split("_")[1])
                assert init_value > 0.0, "The initial value of ent_coef must be greater than 0"

            # Note: we optimize the log of the entropy coeff which is slightly different from the paper
            # as discussed in https://github.com/rail-berkeley/softlearning/issues/37
            self.log_ent_coef = th.log(th.ones(1, device=self.device) * init_value).requires_grad_(True)
            self.ent_coef_optimizer = th.optim.Adam([self.log_ent_coef], lr=self.lr_schedule(1))
        else:
            # Force conversion to float
            # this will throw an error if a malformed string (different from 'auto')
            # is passed
            self.ent_coef_tensor = th.tensor(float(self.ent_coef), device=self.device)

        if self.safety_threshold <= -1.0:
            self.lambda_coef_tensor = th.tensor(float(0), device=self.device)
        elif isinstance(self.lambda_coef, str) and self.lambda_coef.startswith("auto"):
            # Default initial value of ent_coef when learned
            init_value = 1e-8
            if "_" in self.lambda_coef:
                init_value = float(self.lambda_coef.split("_")[1])
                assert init_value > 0.0, "The initial value of lambda_coef must be greater than 0"

            self.lambda_coef_val = (th.ones(1, device=self.device) * init_value).requires_grad_(True)
            self.lambda_coef_optimizer = th.optim.Adam([self.lambda_coef_val], lr=self.lambda_lr_schedule(1),
                                                       # amsgrad=True,
                                                       betas=(0.9, 0.999))
            # self.log_safety_threshold = float(np.log(self.safety_threshold).astype(np.float32))
        else:
            # Force conversion to float
            # this will throw an error if a malformed string (different from 'auto')
            # is passed
            self.lambda_coef_tensor = th.tensor(float(self.lambda_coef), device=self.device)

    def _create_aliases(self) -> None:
        self.actor = self.policy.actor
        self.critic = self.policy.critic
        self.critic_target = self.policy.critic_target
        self.safety_critic = self.policy.safety_critic
        self.safety_critic_target = self.policy.safety_critic_target

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:

        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizers learning rate
        optimizers = [self.actor.optimizer, self.critic.optimizer, self.safety_critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]

        # Update learning rate according to lr schedule
        self._update_learning_rate(optimizers)

        if self.lambda_coef_optimizer is not None:
            # Log the current learning rate
            self.logger.record("train/lambda_learning_rate", self.lambda_lr_schedule(self._current_progress_remaining))
            update_learning_rate(self.lambda_coef_optimizer, self.lambda_lr_schedule(self._current_progress_remaining))

        ent_coef_losses, ent_coefs = [], []
        lambda_coef_losses, lambda_coefs, safescore_actor, safescore_lambda = [], [], [], []
        actor_losses, critic_losses, safety_critic_losses = [], [], []

        lambda_coef_loss = None
        # if self.lambda_coef_optimizer is not None and self.log_lambda_coef is not None:
        if self.lambda_coef_optimizer is not None and self.lambda_coef_val is not None:

            # LogC is not normalized since logC_normalizer is not passed in
            small_replay_data = self.replay_buffer_small.sample_all(env=self._vec_normalize_env)

            lambda_unnorm_obs = self._vec_normalize_env.unnormalize_obs(
                small_replay_data.observations.detach().cpu().numpy()
            )
            unscaled_lambda_actions_pi, _ = self.predict(small_replay_data.observations.detach().cpu().numpy(),
                                                         deterministic=False)

            lambda_unnorm_costs = self.constraint_net.cost_function(lambda_unnorm_obs,
                                                                    unscaled_lambda_actions_pi)

            lambda_unnorm_safescores = obs_as_tensor(-lambda_unnorm_costs[..., np.newaxis], device=self.device).float()

            lambda_coef_loss = (self.lambda_coef_val
                                * (lambda_unnorm_safescores - self.safety_threshold).detach()
                                ).mean()

            lambda_coef_losses.append(lambda_coef_loss.item())
            safescore_lambda.append(lambda_unnorm_safescores.mean().item())
        else:
            lambda_coef = self.lambda_coef_tensor

        if lambda_coef_loss is not None and self.lambda_coef_optimizer is not None:
            self.lambda_coef_optimizer.zero_grad()
            lambda_coef_loss.backward()
            # th.nn.utils.clip_grad_norm_([self.lambda_coef_val], 0.5)
            self.lambda_coef_optimizer.step()

        with th.no_grad():
            if self.lambda_coef_val is not None:
                self.lambda_coef_val.data.clamp_(utils.epsilon, 1e8)
                lambda_coef = self.lambda_coef_val.detach()

        lambda_coefs.append(lambda_coef.item())

        for gradient_step in range(gradient_steps):
            # Sample replay buffer
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env,
                                                    safescore_normalizer=self.safescore_normalizer)  # type: ignore[union-attr]

            # We need to sample because `log_std` may have changed between two gradient steps
            if self.use_sde:
                self.actor.reset_noise()

            # Action by the current actor for the sampled state
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                # Important: detach the variable from the graph
                # so we don't change it with other losses
                # see https://github.com/rail-berkeley/softlearning/issues/60
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            # Optimize entropy coefficient, also called
            # entropy temperature or alpha in the paper
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with (th.no_grad()):
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                # Compute the next Q values: min over all critics targets
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions),
                                       dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                # add entropy term
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                # td error + entropy term
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

                next_safety_q_values = th.cat(self.safety_critic_target(replay_data.next_observations,
                                                                        next_actions),
                                              dim=1)
                next_safety_q_values, _ = th.min(next_safety_q_values, dim=1, keepdim=True)

                replay_data_unnorm_obs = self._vec_normalize_env.unnormalize_obs(
                    replay_data.observations.detach().cpu().numpy()
                )
                replay_data_unscaled_actions = self.policy.unscale_action(replay_data.actions.detach().cpu().numpy())

                replay_data_unnorm_costs = self.constraint_net.cost_function(replay_data_unnorm_obs,
                                                                             replay_data_unscaled_actions)

                replay_data_unnorm_safescores = -replay_data_unnorm_costs[..., np.newaxis]
                replay_data_norm_safescores = self.safescore_normalizer.normalize_logC(replay_data_unnorm_safescores)

                target_safety_q_values = obs_as_tensor(replay_data_norm_safescores, device=self.device).float() + (
                            1 - replay_data.dones) * self.gamma * next_safety_q_values
                # target_safety_q_values = replay_data.safescores + (1 - replay_data.dones) * self.gamma * next_safety_q_values

            # Get current Q-values estimates for each critic network
            # using action from the replay buffer
            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            current_safety_q_values = self.safety_critic(replay_data.observations,
                                                         replay_data.actions)

            # Compute critic loss
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)  # for type checker
            critic_losses.append(critic_loss.item())  # type: ignore[union-attr]

            safety_critic_loss = 0.5 * sum(
                F.mse_loss(current_safety_q, target_safety_q_values) for current_safety_q in current_safety_q_values)
            assert isinstance(safety_critic_loss, th.Tensor)  # for type checker
            safety_critic_losses.append(safety_critic_loss.item())  # type: ignore[union-attr]

            # Optimize the critic
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            self.safety_critic.optimizer.zero_grad()
            safety_critic_loss.backward()
            self.safety_critic.optimizer.step()

            # Compute actor loss
            # Alternative: actor_loss = th.mean(log_prob - qf1_pi)
            # Min over all critic networks
            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)

            safety_q_values_pi = th.cat(self.safety_critic(replay_data.observations,
                                                           actions_pi),
                                        dim=1)
            min_safety_qf_pi, _ = th.min(safety_q_values_pi, dim=1, keepdim=True)

            # actor_loss = (ent_coef * log_prob - min_qf_pi - lambda_coef * min_safety_qf_pi).mean()
            actor_loss = (ent_coef * log_prob - (min_qf_pi + lambda_coef * min_safety_qf_pi) / (1 + lambda_coef)).mean()
            actor_losses.append(actor_loss.item())
            safescore_actor.append(replay_data.safescores.mean().item())

            # Optimize the actor
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            # Update target networks
            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                # Copy running stats, see GH issue #996
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)
                polyak_update(self.safety_critic.parameters(), self.safety_critic_target.parameters(), self.tau)
                polyak_update(self.safety_batch_norm_stats, self.safety_batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/lambda_coef", np.mean(lambda_coefs))
        self.logger.record("train/lambda_coef_std", np.std(lambda_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        self.logger.record("train/safety_critic_loss", np.mean(safety_critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
        if len(lambda_coef_losses) > 0:
            self.logger.record("train/lambda_coef_loss", np.mean(lambda_coef_losses))
            self.logger.record("train/safescores_actor", np.mean(safescore_actor))
            self.logger.record("train/safescores_lambda", np.mean(safescore_lambda))

    def learn(
            self: SelfSACICRL,
            total_timesteps: int,
            callback: MaybeCallback = None,
            log_interval: int = 4,
            tb_log_name: str = "SACICRL",
            reset_num_timesteps: bool = True,
            progress_bar: bool = False,
    ) -> SelfSACICRL:
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

    def _excluded_save_params(self) -> List[str]:
        return super()._excluded_save_params() + ["actor", "critic", "critic_target", "safety_critic",
                                                  "safety_critic_target"]  # noqa: RUF005

    def _get_torch_save_params(self) -> Tuple[List[str], List[str]]:
        # Exclude
        state_dicts = ["policy", "actor.optimizer", "critic.optimizer", "safety_critic.optimizer"]
        if self.ent_coef_optimizer is not None:
            saved_pytorch_variables = ["log_ent_coef"]
            state_dicts.append("ent_coef_optimizer")
        else:
            saved_pytorch_variables = ["ent_coef_tensor"]
        if self.lambda_coef_optimizer is not None:
            # saved_pytorch_variables.append(["log_lambda_coef"])
            saved_pytorch_variables.append("lambda_coef_val")
            state_dicts.append("lambda_coef_optimizer")
        else:
            saved_pytorch_variables.append("lambda_coef_tensor")
        return state_dicts, saved_pytorch_variables


