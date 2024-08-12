import os
import pathlib
from typing import Optional, Union

# import gymnasium as gym
import gym
# from gym import spaces
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import VecEnv, sync_envs_normalization

from nm_bullet.common.evaluation import eval_policy_traj
from nm_bullet.common.off_policy_algorithm import OffPolicyAlgorithmH, OffPolicyAlgorithmMarkovH, OffPolicyAlgorithmICRL
from nm_bullet.safety.label import calculate_cvar


class EvalWriteCallback(EvalCallback):

    def __init__(
            self,
            eval_env: Union[gym.Env, VecEnv],
            traj_path: str,
            write_all_traj: bool = False,
            callback_on_new_best: Optional[BaseCallback] = None,
            callback_after_eval: Optional[BaseCallback] = None,
            n_eval_episodes: int = 5,
            eval_freq: int = 10000,
            log_path: Optional[str] = None,
            best_model_save_path: Optional[str] = None,
            markov_cost: bool = False,
            cvar_risk: float = None,
            deterministic: bool = True,
            render: bool = False,
            verbose: int = 1,
            warn: bool = True,
    ):
        super().__init__(eval_env=eval_env, callback_on_new_best=callback_on_new_best,
                         callback_after_eval=callback_after_eval, n_eval_episodes=n_eval_episodes,
                         eval_freq=eval_freq, log_path=log_path, best_model_save_path=best_model_save_path,
                         deterministic=deterministic, render=render, verbose=verbose, warn=warn)

        self.last_mean_cost = np.inf
        self.evaluations_costs = []
        self.traj_path = traj_path
        self.write_all_traj = write_all_traj
        self.markov_cost = markov_cost
        self.cvar_risk = cvar_risk

    def _on_step(self) -> bool:
        continue_training = True

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            # Sync training and eval env if there is VecNormalize
            if self.model.get_vec_normalize_env() is not None:
                try:
                    sync_envs_normalization(self.training_env, self.eval_env)
                except AttributeError as e:
                    raise AssertionError(
                        "Training and eval env are not wrapped the same way, "
                        "see https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html#evalcallback "
                        "and warning above."
                    ) from e

            # Reset success rate buffer
            self._is_success_buffer = []

            # Copy RMS statistics
            # if isinstance(self.eval_env.observation_space, spaces.Dict):
            #     self.eval_env.obs_rms = {key: self.model.env.obs_rms[key].copy() for key in self.eval_env.norm_obs_keys}
            # else:
            #     self.eval_env.obs_rms = self.model.env.obs_rms.copy()
            # self.eval_env.ret_rms = self.model.env.ret_rms.copy()

            if isinstance(self.model, OffPolicyAlgorithmH):
                algoH_bool = True
            else:
                algoH_bool = False

            if algoH_bool:
                episode_rewards, episode_costs, episode_lengths, episode_safe_props, step_safe_props, episode_logCs, \
                    trajectory_dataframes = \
                    eval_policy_traj(
                        self.model,
                        self.eval_env,
                        n_eval_episodes=self.n_eval_episodes,
                        render=self.render,
                        deterministic=self.deterministic,
                        return_episode_rewards=True,
                        algoH_bool=algoH_bool,
                        markov_cost=self.markov_cost,
                        warn=self.warn,
                        callback=self._log_success_callback,
                    )
            else:
                episode_rewards, episode_costs, episode_lengths, episode_safe_props, step_safe_props, \
                    trajectory_dataframes = \
                    eval_policy_traj(
                        self.model,
                        self.eval_env,
                        n_eval_episodes=self.n_eval_episodes,
                        render=self.render,
                        deterministic=self.deterministic,
                        return_episode_rewards=True,
                        algoH_bool=algoH_bool,
                        markov_cost=self.markov_cost,
                        warn=self.warn,
                        callback=self._log_success_callback,
                    )

            # Write all trajectory dataframes into CSV files
            if self.write_all_traj:  # or (self.model.num_timesteps / self.model._total_timesteps >= 0.95):
                for idx, dataframe in enumerate(trajectory_dataframes):
                    file_path = os.path.join(self.traj_path, str(self.n_calls))
                    pathlib.Path(file_path).mkdir(parents=True, exist_ok=True)
                    full_filename = os.path.join(file_path, str(idx + 1) + '.csv')
                    dataframe.to_csv(full_filename, index=False)

            if self.log_path is not None:
                assert isinstance(episode_rewards, list)
                assert isinstance(episode_costs, list)
                assert isinstance(episode_lengths, list)
                self.evaluations_timesteps.append(self.num_timesteps)
                self.evaluations_results.append(episode_rewards)
                self.evaluations_costs.append(episode_costs)
                self.evaluations_length.append(episode_lengths)

                kwargs = {}
                # Save success log if present
                if len(self._is_success_buffer) > 0:
                    self.evaluations_successes.append(self._is_success_buffer)
                    kwargs = dict(successes=self.evaluations_successes)

                np.savez(
                    self.log_path,
                    timesteps=self.evaluations_timesteps,
                    results=self.evaluations_results,
                    costs=self.evaluations_costs,
                    ep_lengths=self.evaluations_length,
                    **kwargs,
                )

            mean_reward, std_reward = np.mean(episode_rewards), np.std(episode_rewards)
            mean_cost, std_cost = np.mean(episode_costs), np.std(episode_costs)
            mean_ep_length, std_ep_length = np.mean(episode_lengths), np.std(episode_lengths)
            mean_safe_prop, std_safe_prop = np.mean(episode_safe_props), np.std(episode_safe_props)
            mean_step_safe_prop, std_step_safe_prop = np.mean(step_safe_props), np.std(step_safe_props)
            if algoH_bool:
                if isinstance(self.model, OffPolicyAlgorithmMarkovH):
                    mean_probCs, std_probCs = np.mean(episode_logCs), np.std(episode_logCs)
                else:
                    mean_probCs, std_probCs = np.mean(np.exp(episode_logCs)), np.std(np.exp(episode_logCs))
                mean_logCs, std_logCs = np.mean(episode_logCs), np.std(episode_logCs)
            self.last_mean_reward = float(mean_reward)
            self.last_mean_cost = float(mean_cost)

            if self.verbose >= 1:
                print(
                    f"Eval num_timesteps={self.num_timesteps}, " f"episode_reward={mean_reward:.2f} +/- {std_reward:.2f}, " f"episode_cost={mean_cost:.2f} +/- {std_cost:.2f}, " f"episode_safe_prop={mean_safe_prop:.2f} +/- {std_safe_prop:.2f}")
                print(f"Episode length: {mean_ep_length:.2f} +/- {std_ep_length:.2f}")
            # Add to current Logger
            self.logger.record("eval/mean_reward", float(mean_reward))
            self.logger.record("eval/std_reward", float(std_reward))
            self.logger.record("eval/mean_cost", float(mean_cost))
            self.logger.record("eval/std_cost", float(std_cost))
            self.logger.record("eval/mean_ep_length", mean_ep_length)
            self.logger.record("eval/mean_safe_prop", float(mean_safe_prop))
            self.logger.record("eval/std_safe_prop", float(std_safe_prop))
            self.logger.record("eval/mean_step_safe_prop", float(mean_step_safe_prop))
            self.logger.record("eval/std_step_safe_prop", float(std_step_safe_prop))
            if algoH_bool:
                self.logger.record("eval/mean_probCs", float(mean_probCs))
                self.logger.record("eval/std_probCs", float(std_probCs))
                self.logger.record("eval/mean_logCs", float(mean_logCs))
                self.logger.record("eval/std_logCs", float(std_logCs))
            if self.cvar_risk is not None:
                cvar_mean, cvar_std = calculate_cvar(trajectory_dataframes, self.cvar_risk)
                self.logger.record("eval/mean_cvar", float(cvar_mean))
                self.logger.record("eval/std_cvar", float(cvar_std))

            if len(self._is_success_buffer) > 0:
                success_rate = np.mean(self._is_success_buffer)
                if self.verbose >= 1:
                    print(f"Success rate: {100 * success_rate:.2f}%")
                self.logger.record("eval/success_rate", success_rate)

            # Dump log so the evaluation results are printed with the correct timestep
            self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
            self.logger.dump(self.num_timesteps)

            if mean_reward > self.best_mean_reward:
                if self.verbose >= 1:
                    print("New best mean reward!")
                if self.best_model_save_path is not None:
                    self.model.save(os.path.join(self.best_model_save_path, "best_model"))
                self.best_mean_reward = float(mean_reward)
                # Trigger callback on new best model, if needed
                if self.callback_on_new_best is not None:
                    continue_training = self.callback_on_new_best.on_step()

            # Trigger callback after every evaluation, if needed
            if self.callback is not None:
                continue_training = continue_training and self._on_event()

        return continue_training


class ICRLEvalCallback(EvalCallback):

    def __init__(
            self,
            eval_env: Union[gym.Env, VecEnv],
            # traj_path: str,
            # write_all_traj: bool = False,
            backward_iters: int = 10,
            cn_normalize: bool = True,
            callback_on_new_best: Optional[BaseCallback] = None,
            callback_after_eval: Optional[BaseCallback] = None,
            n_eval_episodes: int = 5,
            eval_freq: int = 10000,
            log_path: Optional[str] = None,
            best_model_save_path: Optional[str] = None,
            # markov_cost: bool = False,
            cvar_risk: float = None,
            deterministic: bool = True,
            render: bool = False,
            verbose: int = 1,
            warn: bool = True,
    ):
        super().__init__(eval_env=eval_env, callback_on_new_best=callback_on_new_best,
                         callback_after_eval=callback_after_eval, n_eval_episodes=n_eval_episodes,
                         eval_freq=eval_freq, log_path=log_path, best_model_save_path=best_model_save_path,
                         deterministic=deterministic, render=render, verbose=verbose, warn=warn)

        self.last_mean_cost = np.inf
        self.evaluations_costs = []
        self.backward_iters = backward_iters
        self.cn_normalize = cn_normalize
        # self.traj_path = traj_path
        # self.write_all_traj = write_all_traj
        # self.markov_cost = markov_cost
        self.cvar_risk = cvar_risk

    def _on_step(self) -> bool:
        continue_training = True

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            # Sync training and eval env if there is VecNormalize
            if self.model.get_vec_normalize_env() is not None:
                try:
                    sync_envs_normalization(self.training_env, self.eval_env)
                except AttributeError as e:
                    raise AssertionError(
                        "Training and eval env are not wrapped the same way, "
                        "see https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html#evalcallback "
                        "and warning above."
                    ) from e

            # Reset success rate buffer
            self._is_success_buffer = []

            # Copy RMS statistics
            # if isinstance(self.eval_env.observation_space, spaces.Dict):
            #     self.eval_env.obs_rms = {key: self.model.env.obs_rms[key].copy() for key in self.eval_env.norm_obs_keys}
            # else:
            #     self.eval_env.obs_rms = self.model.env.obs_rms.copy()
            # self.eval_env.ret_rms = self.model.env.ret_rms.copy()

            assert isinstance(self.model, OffPolicyAlgorithmICRL), "Must be called by ICRL algorithm."

            episode_rewards, episode_costs, episode_lengths, episode_safe_props, step_safe_props, \
                trajectory_dataframes = \
                eval_policy_traj(
                    self.model,
                    self.eval_env,
                    n_eval_episodes=self.n_eval_episodes,
                    render=self.render,
                    deterministic=self.deterministic,
                    return_episode_rewards=True,
                    algoH_bool=False,
                    markov_cost=False,
                    warn=self.warn,
                    callback=self._log_success_callback,
                )

            # Write all trajectory dataframes into CSV files
            # if self.write_all_traj:  # or (self.model.num_timesteps / self.model._total_timesteps >= 0.95):
            #     for idx, dataframe in enumerate(trajectory_dataframes):
            #         file_path = os.path.join(self.traj_path, str(self.n_calls))
            #         pathlib.Path(file_path).mkdir(parents=True, exist_ok=True)
            #         full_filename = os.path.join(file_path, str(idx + 1) + '.csv')
            #         dataframe.to_csv(full_filename, index=False)

            ###################

            obs_headers = ['s' + str(i) for i in range(self.eval_env.observation_space.shape[0])]
            act_headers = ['a' + str(i) for i in range(self.eval_env.action_space.shape[0])]

            orig_observations = [traj_df[obs_headers].values for traj_df in trajectory_dataframes]
            actions = [traj_df[act_headers].values for traj_df in trajectory_dataframes]
            lengths = [traj_df.shape[0] for traj_df in trajectory_dataframes]

            sample_obs = np.concatenate(orig_observations, axis=0)
            sample_acts = np.concatenate(actions)
            sample_ls = np.array(lengths)

            # Update constraint net
            current_progress_remaining = 1 - float(self.n_calls) / float(self.model._total_timesteps)
            mean, var = None, None
            if self.cn_normalize:
                mean, var = self.eval_env.obs_rms.mean, self.eval_env.obs_rms.var
            backward_metrics = self.model.constraint_net.train_nn(iterations=self.backward_iters,
                                                                  nominal_obs=sample_obs,
                                                                  nominal_acs=sample_acts,
                                                                  episode_lengths=sample_ls,
                                                                  obs_mean=mean,
                                                                  obs_var=var,
                                                                  current_progress_remaining=current_progress_remaining)

            if self.log_path is not None:
                assert isinstance(episode_rewards, list)
                assert isinstance(episode_costs, list)
                assert isinstance(episode_lengths, list)
                self.evaluations_timesteps.append(self.num_timesteps)
                self.evaluations_results.append(episode_rewards)
                self.evaluations_costs.append(episode_costs)
                self.evaluations_length.append(episode_lengths)

                kwargs = {}
                # Save success log if present
                if len(self._is_success_buffer) > 0:
                    self.evaluations_successes.append(self._is_success_buffer)
                    kwargs = dict(successes=self.evaluations_successes)

                np.savez(
                    self.log_path,
                    timesteps=self.evaluations_timesteps,
                    results=self.evaluations_results,
                    costs=self.evaluations_costs,
                    ep_lengths=self.evaluations_length,
                    **kwargs,
                )

            mean_reward, std_reward = np.mean(episode_rewards), np.std(episode_rewards)
            mean_cost, std_cost = np.mean(episode_costs), np.std(episode_costs)
            mean_ep_length, std_ep_length = np.mean(episode_lengths), np.std(episode_lengths)
            mean_safe_prop, std_safe_prop = np.mean(episode_safe_props), np.std(episode_safe_props)
            mean_step_safe_prop, std_step_safe_prop = np.mean(step_safe_props), np.std(step_safe_props)
            self.last_mean_reward = float(mean_reward)
            self.last_mean_cost = float(mean_cost)

            if self.verbose >= 1:
                print(
                    f"Eval num_timesteps={self.num_timesteps}, " f"episode_reward={mean_reward:.2f} +/- {std_reward:.2f}, " f"episode_cost={mean_cost:.2f} +/- {std_cost:.2f}, " f"episode_safe_prop={mean_safe_prop:.2f} +/- {std_safe_prop:.2f}")
                print(f"Episode length: {mean_ep_length:.2f} +/- {std_ep_length:.2f}")
            # Add to current Logger
            self.logger.record("eval/mean_reward", float(mean_reward))
            self.logger.record("eval/std_reward", float(std_reward))
            self.logger.record("eval/mean_cost", float(mean_cost))
            self.logger.record("eval/std_cost", float(std_cost))
            self.logger.record("eval/mean_ep_length", mean_ep_length)
            self.logger.record("eval/mean_safe_prop", float(mean_safe_prop))
            self.logger.record("eval/std_safe_prop", float(std_safe_prop))
            self.logger.record("eval/mean_step_safe_prop", float(mean_step_safe_prop))
            self.logger.record("eval/std_step_safe_prop", float(std_step_safe_prop))
            if self.cvar_risk is not None:
                cvar_mean, cvar_std = calculate_cvar(trajectory_dataframes, self.cvar_risk)
                self.logger.record("eval/mean_cvar", float(cvar_mean))
                self.logger.record("eval/std_cvar", float(cvar_std))
            # ICRL Backward Metrics
            self.logger.record("backward/cn_loss", backward_metrics["backward/cn_loss"])
            self.logger.record("backward/expert_loss", backward_metrics["backward/expert_loss"])
            self.logger.record("backward/unweighted_nominal_loss", backward_metrics["backward/unweighted_nominal_loss"])
            self.logger.record("backward/nominal_loss", backward_metrics["backward/nominal_loss"])
            self.logger.record("backward/regularizer_loss", backward_metrics["backward/regularizer_loss"])
            self.logger.record("backward/is_mean", backward_metrics["backward/is_mean"])
            self.logger.record("backward/is_max", backward_metrics["backward/is_max"])
            self.logger.record("backward/is_min", backward_metrics["backward/is_min"])
            self.logger.record("backward/nominal_preds_max", backward_metrics["backward/nominal_preds_max"])
            self.logger.record("backward/nominal_preds_min", backward_metrics["backward/nominal_preds_min"])
            self.logger.record("backward/nominal_preds_mean", backward_metrics["backward/nominal_preds_mean"])
            self.logger.record("backward/expert_preds_max", backward_metrics["backward/expert_preds_max"])
            self.logger.record("backward/expert_preds_min", backward_metrics["backward/expert_preds_min"])
            self.logger.record("backward/expert_preds_mean", backward_metrics["backward/expert_preds_mean"])
            if self.model.constraint_net.importance_sampling:
                self.logger.record("backward/kl_old_new", backward_metrics["backward/kl_old_new"])
                self.logger.record("backward/kl_new_old", backward_metrics["backward/kl_new_old"])
                self.logger.record("backward/early_stop_itr", backward_metrics["backward/early_stop_itr"])

            if len(self._is_success_buffer) > 0:
                success_rate = np.mean(self._is_success_buffer)
                if self.verbose >= 1:
                    print(f"Success rate: {100 * success_rate:.2f}%")
                self.logger.record("eval/success_rate", success_rate)

            # Dump log so the evaluation results are printed with the correct timestep
            self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
            self.logger.dump(self.num_timesteps)

            if mean_reward > self.best_mean_reward:
                if self.verbose >= 1:
                    print("New best mean reward!")
                if self.best_model_save_path is not None:
                    self.model.save(os.path.join(self.best_model_save_path, "best_model"))
                self.best_mean_reward = float(mean_reward)
                # Trigger callback on new best model, if needed
                if self.callback_on_new_best is not None:
                    continue_training = self.callback_on_new_best.on_step()

            # Trigger callback after every evaluation, if needed
            if self.callback is not None:
                continue_training = continue_training and self._on_event()

        return continue_training