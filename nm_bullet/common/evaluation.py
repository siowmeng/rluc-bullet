import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import gym
import numpy as np
import pandas as pd
import torch as th
from stable_baselines3.common.type_aliases import PolicyPredictor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecMonitor, is_vecenv_wrapped
from stable_baselines3.common.utils import obs_as_tensor

from nm_bullet.common.policies import BaseHPolicy
from nm_bullet.safety.label import labelled_trajectory
from nm_bullet.common.off_policy_algorithm import OffPolicyAlgorithmMarkovH
from nm_bullet.common.type_aliases import PolicyHPredictor


def eval_policy_traj(
        model: Union["PolicyPredictor", "PolicyHPredictor"],
        env: Union[gym.Env, VecEnv],
        n_eval_episodes: int = 100,
        deterministic: bool = True,
        render: bool = False,
        callback: Optional[Callable[[Dict[str, Any], Dict[str, Any]], None]] = None,
        reward_threshold: Optional[float] = None,
        return_episode_rewards: bool = False,
        algoH_bool: bool = False,
        markov_cost: bool = False,
        warn: bool = True,
) -> Union[Tuple[float, float, float, float, List], Tuple[List[float], List[int], List[float], List]]:
    """
    Runs policy for ``n_eval_episodes`` episodes and returns average reward.
    If a vector env is passed in, this divides the episodes to evaluate onto the
    different elements of the vector env. This static division of work is done to
    remove bias. See https://github.com/DLR-RM/stable-baselines3/issues/402 for more
    details and discussion.

    .. note::
        If environment has not been wrapped with ``Monitor`` wrapper, reward and
        episode lengths are counted as it appears with ``env.step`` calls. If
        the environment contains wrappers that modify rewards or episode lengths
        (e.g. reward scaling, early episode reset), these will affect the evaluation
        results as well. You can avoid this by wrapping environment with ``Monitor``
        wrapper before anything else.

    :param model: The RL agent you want to evaluate. This can be any object
        that implements a `predict` method, such as an RL algorithm (``BaseAlgorithm``)
        or policy (``BasePolicy``).
    :param env: The gym environment or ``VecEnv`` environment.
    :param n_eval_episodes: Number of episode to evaluate the agent
    :param deterministic: Whether to use deterministic or stochastic actions
    :param render: Whether to render the environment or not
    :param callback: callback function to do additional checks,
        called after each step. Gets locals() and globals() passed as parameters.
    :param reward_threshold: Minimum expected reward per episode,
        this will raise an error if the performance is not met
    :param return_episode_rewards: If True, a list of rewards and episode lengths
        per episode will be returned instead of the mean.
    :param algoH_bool: If True, the policy is an H-augmented algorithm
    :param markov_cost: If True, evaluate safety of trajectory based on Markovian cost definition
    :param warn: If True (default), warns user about lack of a Monitor wrapper in the
        evaluation environment.
    :return: Mean reward per episode, std of reward per episode.
        Returns ([float], [int]) when ``return_episode_rewards`` is True, first
        list containing per-episode rewards and second containing per-episode lengths
        (in number of steps).
    """

    is_monitor_wrapped = False
    # Avoid circular import
    from stable_baselines3.common.monitor import Monitor

    if not isinstance(env, VecEnv):
        env = DummyVecEnv([lambda: env])  # type: ignore[list-item, return-value]

    is_monitor_wrapped = is_vecenv_wrapped(env, VecMonitor) or env.env_is_wrapped(Monitor)[0]

    if not is_monitor_wrapped and warn:
        warnings.warn(
            "Evaluation environment is not wrapped with a ``Monitor`` wrapper. "
            "This may result in reporting modified episode lengths and rewards, if other wrappers happen to modify these. "
            "Consider wrapping environment first with ``Monitor`` wrapper.",
            UserWarning,
        )

    n_envs = env.num_envs
    episode_rewards = []
    episode_costs = []
    episode_lengths = []
    episode_safe_props = []
    step_safe_props = []

    episode_counts = np.zeros(n_envs, dtype="int")
    # Divides episodes among different sub environments in the vector as evenly as possible
    episode_count_targets = np.array([(n_eval_episodes + i) // n_envs for i in range(n_envs)], dtype="int")

    current_rewards, current_costs = np.zeros(n_envs), np.zeros(n_envs)
    current_lengths = np.zeros(n_envs, dtype="int")
    observations = env.reset()
    states = None
    episode_starts = np.ones((env.num_envs,), dtype=bool)

    # Variables required for writing trajectory into DF
    traj_dfs = []
    # env_traj_s, env_traj_a, env_traj_r, env_traj_c = [[]] * n_envs, [[]] * n_envs, [[]] * n_envs, [[]] * n_envs
    env_traj_s, env_traj_a, env_traj_r, env_traj_c = [], [], [], []
    for i in range(n_envs):
        env_traj_s.append([])
        env_traj_a.append([])
        env_traj_r.append([])
        env_traj_c.append([])

    if algoH_bool:
        episode_logCs = []
        # env_traj_logC = [[]] * n_envs
        env_traj_logC = []
        for i in range(n_envs):
            env_traj_logC.append([])
        if isinstance(model, OffPolicyAlgorithmMarkovH):
            hidden_obs = np.zeros((n_envs, 3))
            hidden_obs_redundant = np.zeros((n_envs, model.hidden_dim))
            last_timestep = np.zeros((n_envs,), dtype=np.int32)
        else:
            hidden_obs = np.zeros((n_envs, model.classifier.nb_gru_units))
            full_hidden_obs = np.zeros((model.classifier.gru_layers, n_envs, model.classifier.nb_gru_units))

    while (episode_counts < episode_count_targets).any():
        if isinstance(model.policy, BaseHPolicy):
            actions, states = model.predict(
                observations,  # type: ignore[arg-type]
                hidden_obs,
                state=states,
                episode_start=episode_starts,
                deterministic=deterministic,
            )
        else:
            actions, states = model.predict(
                observations,  # type: ignore[arg-type]
                state=states,
                episode_start=episode_starts,
                deterministic=deterministic,
            )
        new_observations, rewards, dones, infos = env.step(actions)

        # Unnormalize observations and rewards
        unnorm_observations = env.unnormalize_obs(observations)
        unnorm_rewards = env.unnormalize_reward(rewards)
        costs = np.array([info['cost'] for info in infos])

        current_rewards += unnorm_rewards
        current_costs += costs
        current_lengths += 1

        if algoH_bool:
            if isinstance(model, OffPolicyAlgorithmMarkovH):

                win_raw_costs = np.append(costs[..., np.newaxis], hidden_obs_redundant, axis=-1)

                # # Rolling Window Average
                mask_array = np.full(win_raw_costs.shape, False)
                for i, timestep in enumerate(last_timestep):
                    mask_array[i, (timestep + 1):] = ~mask_array[i, (timestep + 1):]
                masked_win_raw_costs = np.ma.array(win_raw_costs, mask=mask_array)
                win_mean_raw_costs = masked_win_raw_costs.mean(axis=-1, keepdims=True).data
                logCs_np = (win_mean_raw_costs <= model.window_safety_threshold) * 1.0

                new_hidden_obs = np.zeros_like(hidden_obs)
                new_hidden_obs[:, 0] = win_mean_raw_costs[:, 0]  # SMA_prev
                next_timestep = np.minimum(last_timestep + 1, model.window_hidden_var)
                new_hidden_obs[:, 1] = next_timestep.astype('float')  # k
                for i, timestep in enumerate(next_timestep):
                    new_hidden_obs[i, 2] = win_raw_costs[i, timestep - 1]  # p_{n-k+1}
                new_hidden_obs_redundant = np.append(costs[..., np.newaxis],
                                                     hidden_obs_redundant[:, :-model.num_hidden_var],
                                                     axis=-1)

                #######################
                hidden_obs = new_hidden_obs
                hidden_obs_redundant = new_hidden_obs_redundant
                last_timestep += 1
                #######################

            else:
                sa = th.concat(
                    # (th.from_numpy(unnorm_observations).to(model.device), th.from_numpy(actions).to(model.device)),
                    (obs_as_tensor(unnorm_observations, device=model.device), obs_as_tensor(actions, device=model.device)),
                    dim=-1
                )

                _, logCs_t, H_t, full_H = model.classifier(sa.unsqueeze(dim=1).float(),
                                                           th.FloatTensor([1] * n_envs).to(model.device),
                                                           # init_h=th.from_numpy(full_hidden_obs).to(model.device).float())
                                                           init_h=obs_as_tensor(full_hidden_obs,
                                                                                device=model.device).float())
                logCs, H = logCs_t[-1], H_t[-1]  # Get logC and H at the curr timestep h
                logCs_np, H_np = logCs.detach().cpu().numpy(), H.detach().cpu().numpy()

                #######################
                hidden_obs = H_np
                full_hidden_obs = full_H.detach().cpu().numpy()
                #######################

        for i in range(n_envs):
            if episode_counts[i] < episode_count_targets[i]:

                # Append s, a, r to list only if applicable (i.e. episode count < episode count target)
                env_traj_s[i].append(unnorm_observations[i])
                env_traj_a[i].append(actions[i])
                env_traj_r[i].append(unnorm_rewards[i])
                env_traj_c[i].append(costs[i])
                if algoH_bool:
                    env_traj_logC[i].append(logCs_np[i].item())

                # unpack values so that the callback can access the local variables
                reward = rewards[i]
                done = dones[i]
                info = infos[i]
                cost = costs[i]
                episode_starts[i] = done

                if callback is not None:
                    callback(locals(), globals())

                if dones[i]:
                    if is_monitor_wrapped:
                        # Atari wrapper can send a "done" signal when
                        # the agent loses a life, but it does not correspond
                        # to the true end of episode
                        if "episode" in info.keys():
                            # Do not trust "done" with episode endings.
                            # Monitor wrapper includes "episode" key in info if environment
                            # has been wrapped with it. Use those rewards instead.
                            episode_rewards.append(info["episode"]["r"])
                            episode_costs.append(current_costs[i])
                            episode_lengths.append(info["episode"]["l"])
                            # Only increment at the real end of an episode
                            episode_counts[i] += 1
                    else:
                        episode_rewards.append(current_rewards[i])
                        episode_costs.append(current_costs[i])
                        episode_lengths.append(current_lengths[i])
                        episode_counts[i] += 1
                    current_rewards[i] = 0
                    current_costs[i] = 0
                    current_lengths[i] = 0

                    # New Trajectory DataFrame
                    trajDF = pd.DataFrame()
                    # Observation Columns
                    obs_np = np.vstack(env_traj_s[i])
                    obs_headers = ['s' + str(i) for i in range(obs_np.shape[1])]
                    trajDF[obs_headers] = obs_np
                    # Action Columns
                    a_np = np.vstack(env_traj_a[i])
                    act_headers = ['a' + str(i) for i in range(a_np.shape[1])]
                    trajDF[act_headers] = a_np
                    # Reward Column
                    r_header = 'r'
                    trajDF[r_header] = env_traj_r[i]
                    # Cost Column
                    c_header = 'c'
                    trajDF[c_header] = env_traj_c[i]
                    if algoH_bool:
                        # LogC Column
                        logC_header = 'logC'
                        trajDF[logC_header] = env_traj_logC[i]
                        env_traj_logC[i] = []
                        episode_logCs.append(trajDF[logC_header].sum())

                        #######################
                        if isinstance(model, OffPolicyAlgorithmMarkovH):
                            hidden_obs[i] = np.zeros(3)
                            hidden_obs_redundant[i] = np.zeros(model.hidden_dim)
                            last_timestep[i] = 0
                        else:
                            hidden_obs = H_np
                            full_hidden_obs = full_H.detach().cpu().numpy()

                            hidden_obs[i] = np.zeros(model.classifier.nb_gru_units)
                            full_hidden_obs[:, i] = np.zeros(
                                (model.classifier.gru_layers, model.classifier.nb_gru_units)
                            )
                        #######################

                    labelled_trajDF = labelled_trajectory(dataframe=trajDF,
                                                          dataframe_domain=env.envs[0].unwrapped.spec.id)
                    episode_safe_bool, step_safe_arr = labelled_trajDF.label_data(markov_cost=markov_cost)
                    episode_safe_props.append(episode_safe_bool)
                    step_safe_props.append(step_safe_arr.mean())

                    # Persist complete trajectory into the list
                    traj_dfs.append(labelled_trajDF.dataframe)

                    # Reset the list at respective env id location
                    env_traj_s[i], env_traj_a[i], env_traj_r[i], env_traj_c[i] = [], [], [], []

        observations = new_observations

        #######################
        # if algoH_bool:
        #     if isinstance(model, OffPolicyAlgorithmMarkovH):
        #         hidden_obs = new_hidden_obs
        #         last_timestep += 1
        #     else:
        #         hidden_obs = H_np
        #         full_hidden_obs = full_H.detach().cpu().numpy()
        #######################

        if render:
            env.render()

    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_cost = np.mean(episode_costs)
    std_cost = np.std(episode_costs)
    mean_safe_prop = np.mean(episode_safe_props)
    std_safe_prop = np.std(episode_safe_props)
    mean_step_safe_prop = np.mean(step_safe_props)
    std_step_safe_prop = np.std(step_safe_props)
    if algoH_bool:
        mean_logC = np.mean(episode_logCs)
        std_logC = np.std(episode_logCs)
    if reward_threshold is not None:
        assert mean_reward > reward_threshold, \
            "Mean reward below threshold: " f"{mean_reward:.2f} < {reward_threshold:.2f}"
    if return_episode_rewards:
        if algoH_bool:
            return episode_rewards, episode_costs, episode_lengths, episode_safe_props, step_safe_props, \
                episode_logCs, traj_dfs
        # Added last return variable traj_dfs
        return episode_rewards, episode_costs, episode_lengths, episode_safe_props, step_safe_props, traj_dfs
    if algoH_bool:
        return mean_reward, std_reward, mean_cost, std_cost, mean_safe_prop, std_safe_prop, mean_step_safe_prop, \
            std_step_safe_prop, mean_logC, std_logC, traj_dfs
    # Added last return variable traj_dfs
    return mean_reward, std_reward, mean_cost, std_cost, mean_safe_prop, std_safe_prop, mean_step_safe_prop, \
        std_step_safe_prop, traj_dfs
