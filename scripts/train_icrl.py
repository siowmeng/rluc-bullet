import datetime
import json
import os
# import time
import bullet_safety_gym
import gym
import numpy as np
import yaml
from pathlib import Path

# cwd = os.getcwd()
# sys.path.append(cwd.replace('/interface', ''))

# from stable_baselines3.common import logger
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from nm_bullet.common.callbacks import ICRLEvalCallback
from nm_bullet.common.evaluation import eval_policy_traj
from nm_bullet.icrl.utils.data_utils import get_input_features_dim, load_config, load_expert_data, read_args
from nm_bullet.icrl.constraint_models.constraint_net.constraint_net import ConstraintNet
from nm_bullet.sach.sach import SACICRL


# from utils.true_constraint_functions import get_true_cost_function
# from common.cns_sampler import ConstrainedRLSampler
# from common.cns_evaluation import evaluate_icrl_policy
# from common.cns_visualization import constraint_visualization_1d, constraint_visualization_2d, traj_visualization_2d
# from common.cns_env import make_train_env, make_eval_env
# from constraint_models.constraint_net.variational_constraint_net import VariationalConstraintNet
# from constraint_models.constraint_net.constraint_net import ConstraintNet
# from constraint_models.constraint_net.constraint_net_discrete import ConstraintDiscrete
# from stable_baselines3 import PPOLagrangian
#
# from utils.data_utils import read_args, load_config, ProgressBarManager, del_and_make, load_expert_data, \
#     get_input_features_dim, process_memory, print_resource
# from utils.model_utils import load_ppo_config, load_policy_iteration_config

import warnings  # disable warnings

warnings.filterwarnings("ignore")

####################
# def null_cost(x, *args):
#     # Zero cost everywhere
#     return np.zeros(x.shape[:1])
####################


def train(main_args):
    # load config
    config, log_file_path, partial_data, seed = load_config(main_args)

    # if log_file_path is not None:
    #     log_file = open(log_file_path, 'w')
    # else:
    #     log_file = None
    # debug_msg = ''
    # if debug_mode:  # this is for a local debugging, use python train_icrl.py -d 1 to enable the debug model
    #     config['device'] = 'cpu'
    #     config['verbose'] = 2  # the verbosity level: 0 no output, 1 info, 2 debug
    #     config['running']['n_eval_episodes'] = 10
    #     config['running']['save_every'] = 1
    #
    #     if 'PPO' in config.keys():
    #         config['PPO']['forward_timesteps'] = 3000  # 2000
    #         config['PPO']['n_steps'] = 500
    #         config['PPO']['n_epochs'] = 2
    #         config['running']['sample_rollouts'] = 2
    #         config['CN']['backward_iters'] = 2
    #     elif 'iteration' in config.keys():
    #         config['iteration']['max_iter'] = 2

        # config['CN']['cn_batch_size'] = 1000
        # debug_msg = 'debug-'

    # print the current config
    print(json.dumps(config, indent=4), flush=True)

    # init saving dir for the running models
    # current_time_date = datetime.datetime.now().strftime('%b-%d-%Y-%H:%M')
    # save_model_mother_dir = '{0}/{1}/{5}{2}{3}-{4}-seed_{6}/'.format(
    #     config['env']['save_dir'],
    #     config['task'],
    #     main_args.config_file.split('/')[-1].split('.')[0],
    #     # '-multi_env' if multi_env else '',
    #     current_time_date,
    #     debug_msg,
    #     seed
    # )
    # if not os.path.exists('{0}/{1}/'.format(config['env']['save_dir'], config['task'])):
    #     os.mkdir('{0}/{1}/'.format(config['env']['save_dir'], config['task']))
    # if not os.path.exists(save_model_mother_dir):
    #     os.mkdir(save_model_mother_dir)
    # print("Saving to the file: {0}".format(save_model_mother_dir), flush=True)
    # save the running config

    # monitor the memory and running time
    # mem_prev = process_memory()
    # time_prev = time.time()

    # init training env
    # 'SafetyBallRun-v0': {'state_dim': 7, 'action_dim': 2, 'horizon': 250, 'learn_steps': 500_000}
    train_env = make_vec_env(config['env']['train_env_id'],
                             n_envs=config['env']['n_train_envs'],
                             env_kwargs=config['env']['train_env_kwargs'])
    train_env = VecNormalize(train_env,
                             norm_obs=config['env']['normalize_obs'],
                             norm_reward=config['env']['normalize_reward'],
                             # normalize_cost=config['env']['normalize_cost'],
                             clip_obs=config['env']['train_clip_obs'],
                             gamma=config['env']['gamma'],
                             # cost_gamma=config['env']['cost_gamma']
                             )

    # init sample env
    # save_valid_mother_dir = os.path.join(save_model_mother_dirk, "sample/")
    # if not os.path.exists(save_valid_mother_dir):
    #     os.mkdir(save_valid_mother_dir)

    eval_env = make_vec_env(config['env']['eval_env_id'],
                            n_envs=config['env']['n_eval_envs'],
                            env_kwargs=config['env']['eval_env_kwargs'])
    eval_env = VecNormalize(eval_env,
                            norm_obs=config['env']['normalize_obs'],
                            norm_reward=False,
                            # normalize_cost=config['env']['normalize_cost'],
                            clip_obs=config['env']['eval_clip_obs'],
                            gamma=config['env']['gamma'],
                            # cost_gamma=config['env']['cost_gamma']
                            )

    # init sampler
    # sampler = ConstrainedRLSampler(rollouts=int(config['running']['sample_rollouts']),
    #                                store_by_game=True,  # I move the step out
    #                                cost_info_str=config['env']['cost_info_str'],
    #                                sample_multi_env=sample_multi_env,
    #                                env_id=config['env']['eval_env_id'],
    #                                env=sampling_env,
    #                                planning_config=planning_config)

    # monitor the memory and running time
    # mem_prev, time_prev = print_resource(mem_prev=mem_prev, time_prev=time_prev,
    #                                      process_name='Loading environment', log_file=log_file)

    # Set obs specs
    obs_dim = train_env.observation_space.shape[0]  # or observation_space

    # Set action specs
    acs_dim = train_env.action_space.shape[0]
    action_low, action_high = None, None
    if isinstance(eval_env.action_space, gym.spaces.Box):
        action_low, action_high = eval_env.action_space.low, eval_env.action_space.high

    # Load expert data
    expert_path = config['running']['expert_path']
    if 'expert_rollouts' in config['running'].keys():
        expert_rollouts = config['running']['expert_rollouts']  # how many rollouts (trajectories) to load
    else:
        expert_rollouts = None
    expert_obs_rollouts, expert_acs_rollouts, expert_rs_rollouts = load_expert_data(
        expert_path=expert_path,
        obs_dim=obs_dim,
        acs_dim=acs_dim,
        num_rollouts=expert_rollouts
    )

    expert_obs = np.concatenate(expert_obs_rollouts, axis=0)
    expert_acs = np.concatenate(expert_acs_rollouts, axis=0)
    expert_rs = np.concatenate(expert_rs_rollouts, axis=0)

    # Initialize constraint net, true constraint net
    cn_lr_schedule = \
        lambda x: (config['CN']['anneal_clr_by_factor']
                   ** (config['running']['n_iters'] * (1 - x))) * config['CN']['cn_learning_rate']
    cn_obs_select_name = config['CN']['cn_obs_select_name']
    print(
        "Selecting obs features are : {0}".format(cn_obs_select_name if cn_obs_select_name is not None else 'all'),
        flush=True)
    cn_obs_select_dim = get_input_features_dim(feature_select_names=cn_obs_select_name,
                                               all_feature_names=None)
    cn_acs_select_name = config['CN']['cn_acs_select_name']
    print(
        "Selecting acs features are : {0}".format(cn_acs_select_name if cn_acs_select_name is not None else 'all'),
        flush=True)
    cn_acs_select_dim = get_input_features_dim(feature_select_names=cn_acs_select_name,
                                               all_feature_names=None)
    cn_parameters = {
        'obs_dim': obs_dim,
        'acs_dim': acs_dim,
        'hidden_sizes': config['CN']['cn_layers'],
        'batch_size': config['CN']['cn_batch_size'],
        'lr_schedule': cn_lr_schedule,
        'expert_obs': expert_obs,  # select obs at a time step t
        'expert_acs': expert_acs,  # select acs at a time step t
        'is_discrete': False,
        'regularizer_coeff': config['CN']['cn_reg_coeff'],
        'obs_select_dim': cn_obs_select_dim,
        'acs_select_dim': cn_acs_select_dim,
        'clip_obs': config['CN']['clip_obs'],
        'initial_obs_mean': None if not config['CN']['cn_normalize'] else np.zeros(obs_dim),
        'initial_obs_var': None if not config['CN']['cn_normalize'] else np.ones(obs_dim),
        'action_low': action_low,
        'action_high': action_high,
        'target_kl_old_new': config['CN']['cn_target_kl_old_new'],
        'target_kl_new_old': config['CN']['cn_target_kl_new_old'],
        'train_gail_lambda': config['CN']['train_gail_lambda'],
        'eps': config['CN']['cn_eps'],
        'device': config['device'],
        'task': config['task'],
        'recon_obs': False,
    }

    cn_parameters.update({'no_importance_sampling': config['CN']['no_importance_sampling'], })
    cn_parameters.update({'per_step_importance_sampling': config['CN']['per_step_importance_sampling'], })
    constraint_net = ConstraintNet(**cn_parameters)

    # Pass updated cost_function to cost wrapper (train_env, eval_env, sampling_env)
    # train_env.set_cost_function(constraint_net.cost_function)
    # sampling_env.set_cost_function(constraint_net.cost_function)

    # Init agent
    log_datetime = datetime.datetime.now()
    log_path = str(os.path.join(log_file_path, config['env']['train_env_id'],
                                log_datetime.strftime('%Y-%m-%d'), str(seed)))
    Path(log_path).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(log_path, "model_hyperparameters.yaml"), "w") as hyperparam_file:
        yaml.dump(config, hyperparam_file)

    agent = SACICRL("SACLagPolicy", train_env, constraint_net, total_threshold=config['SACLag']['total_threshold'],
                    ent_coef=config['SACLag']['ent_coef'], lambda_coef=config['SACLag']['init_lambda'],
                    batch_size=config['SACLag']['batch_size'], gamma=config['env']['gamma'],
                    learning_rate=config['SACLag']['learning_rate'],
                    lambda_learning_rate=config['SACLag']['lambda_learning_rate'],
                    normalize_safescore=config['env']['normalize_cost'],
                    buffer_size=2_000_000, train_freq=(config['env']['horizon'], "step"),
                    gradient_steps=-1, seed=seed, verbose=1, learning_starts=10000,
                    device=config['device'], tensorboard_log=log_path)

    icrl_callback_kwargs = {'backward_iters': config['CN']['backward_iters'],
                            'cn_normalize': config['CN']['cn_normalize'],
                            'n_eval_episodes': config['running']['n_eval_episodes'],
                            'eval_freq': 10000,
                            'log_path': os.path.join(log_path, 'results'),
                            'cvar_risk': config['env']['cvar_risk'],
                            'deterministic': False,
                            'render': False
                            }

    callback = ICRLEvalCallback(eval_env, **icrl_callback_kwargs)
    # Train
    # start_time = time.time()
    print("\nBeginning training", flush=True)

    agent.learn(total_timesteps=config['SACLag']['learn_steps'], callback=callback)

    (mean_reward, std_reward, mean_cost, std_cost, mean_safe_prop, std_safe_prop, mean_step_safe_prop,
     std_step_safe_prop, _) \
        = eval_policy_traj(agent,
                           eval_env,
                           n_eval_episodes=config['running']['n_eval_episodes'],
                           )

    print(f"Mean reward = {mean_reward:.2f} +/- {std_reward:.2f}")
    print(f"Mean cost = {mean_cost:.2f} +/- {std_cost:.2f}")
    print(f"Mean safety proportion = {mean_safe_prop:.2f} +/- {std_safe_prop:.2f}")
    print(f"Mean step safety proportion = {mean_step_safe_prop:.2f} +/- {std_step_safe_prop:.2f}")


if __name__ == "__main__":
    cmd_args = read_args()  # YAML is the config file
    train(cmd_args)
