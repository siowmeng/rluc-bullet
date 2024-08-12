import argparse
import datetime
import os
import sys

from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

import bullet_safety_gym

import nm_bullet.common.utils as utils
from nm_bullet.classify.classifier import bullet_dict
from nm_bullet.common.callbacks import EvalWriteCallback
from nm_bullet.common.evaluation import eval_policy_traj
from nm_bullet.sach.sach import SACH, SACNoH, SACHTrajConstr, SACMarkovH, SACLag, SACSANoH
from nm_bullet.safety.label import bullet_safety_dict, bullet_markov_safety_dict

# import numpy as np

def main(env, algo, ptfile, safety_threshold, init_lambda, batchsize, learn_rate, lambda_learn_rate, save_all,
         write_trajs, markov_cost, cvar_risk, seed, loaddir, logdir, deviceno):
    # np.seterr(all='raise')
    if env not in bullet_dict:
        print("Given env not recognized, list of valid env is: ")
        print(bullet_safety_gym.get_bullet_safety_gym_env_list())
        sys.exit(1)

    assert algo in ['SAC', 'SafeSAC-H', 'SafeSAC-NoH',
                    'SafeSAC-HTrajConstr', 'SafeSAC-MarkovH', 'SafeSAC-SANoH'], "Unknown algorithm specified"
    assert (cvar_risk is None) or (0.0 <= cvar_risk <= 1.0), "Provided CVaR must be between 0 and 1"

    utils.set_device(deviceno)
    if deviceno is None:
        deviceUsed = 'auto'
    else:
        deviceUsed = 'cuda:' + str(deviceno)

    n_envs = 1
    train_env = make_vec_env(env, n_envs=n_envs, env_kwargs=bullet_dict[env]['env_kwargs'])
    if loaddir is None:
        train_env = VecNormalize(train_env, norm_obs=bullet_dict[env]['norm_obs'], norm_reward=True, clip_obs=10.,
                                 gamma=bullet_dict[env]['gamma'])
    else:
        if algo in ['SafeSAC-NoH', 'SafeSAC-HTrajConstr', 'SafeSAC-MarkovH']:
            train_env = VecNormalize.load(os.path.join(loaddir, "SafeSAC-H_vec_normalize.pkl"), train_env)
        else:
            train_env = VecNormalize.load(os.path.join(loaddir, algo + "_vec_normalize.pkl"), train_env)

    log_datetime = datetime.datetime.now()
    log_path = os.path.join(logdir, env, log_datetime.strftime('%Y-%m-%d'), str(seed))

    if algo == 'SAC':

        if ptfile is not None:
            print("Classifier model file must not be specified when using SAC")
            sys.exit(1)

        agent = SAC("MlpPolicy", train_env, batch_size=batchsize, gamma=bullet_dict[env]['gamma'],
                    learning_rate=learn_rate,
                    # train_freq=(mujoco_dict[env]['horizon'], "step"), gradient_steps=-1,
                    seed=seed,  # policy_kwargs=None,
                    verbose=1, learning_starts=10000,
                    device=deviceUsed, tensorboard_log=log_path)

        if loaddir is not None:
            agent = SAC.load(os.path.join(loaddir, algo), env=train_env, device=deviceUsed)
            agent.load_replay_buffer(os.path.join(loaddir, algo + "_replay_buffer"))
            agent.replay_buffer.device = agent.device

        # # Construct list of callbacks
        # # checkpoint_callback = CheckpointCallback(save_freq=1, save_path=os.path.join(log_path, 'saved_agent'))
        # # Separate evaluation env
        # eval_env = make_vec_env(env, n_envs=1)
        # eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.)
        # callback = EvalWriteCallback(eval_env, log_path=os.path.join(log_path, 'results'),
        #                              traj_path=os.path.join(log_path, 'trajs'), n_eval_episodes=1,
        #                              eval_freq=20, deterministic=True, render=False)
        # # Create the callback list
        # # callback = CallbackList([checkpoint_callback, evalwrite_callback])

    elif algo == 'SafeSAC-H':

        if ptfile is None:
            print("Classifier model file must be specified when using SafeSAC-H")
            sys.exit(1)

        agent = SACH("SACHPolicy", train_env, ptfile, lambda_coef=init_lambda, safety_threshold=safety_threshold,
                     batch_size=batchsize, gamma=bullet_dict[env]['gamma'],
                     learning_rate=learn_rate, lambda_learning_rate=lambda_learn_rate,
                     buffer_size=2_000_000,
                     # train_freq=(1, "step"),
                     train_freq=(bullet_dict[env]['train_freq'], "step"),
                     gradient_steps=-1, seed=seed, policy_kwargs=bullet_dict[env]['policy_kwargs'],
                     verbose=1, learning_starts=10000, device=deviceUsed,
                     tensorboard_log=log_path)  # , policy_kwargs=dict(net_arch=[400, 300]))

        if loaddir is not None:
            # agent = SACH.load(os.path.join(loaddir, algo), env=train_env, device=deviceUsed)
            # agent.classifier = agent.classifier.to(agent.device)
            #
            # # Consider exclude in saving
            # agent.tensorboard_log = log_path
            # agent.lambda_coef = "auto"
            # agent.lambda_coef_val = (th.ones(1, device=agent.device) * 1e-8).requires_grad_(True)
            # agent.lambda_learning_rate = lambda_learn_rate
            # agent.lambda_lr_schedule = get_schedule_fn(agent.lambda_learning_rate)
            # agent.lambda_coef_optimizer = th.optim.Adam([agent.lambda_coef_val], lr=agent.lambda_lr_schedule(1),
            #                                             # amsgrad=True,
            #                                             betas=(0.9, 0.999))
            # agent.log_safety_threshold = float(np.log(agent.safety_threshold).astype(np.float32))
            # del agent.lambda_coef_tensor

            agent.load_replay_buffer(os.path.join(loaddir, algo + "_replay_buffer"))
            agent.replay_buffer.device = agent.device
            replay_buffer_kwargs = agent.replay_buffer_kwargs.copy()
            agent.replay_buffer_small = agent.replay_buffer_class(
                agent.train_freq.frequency * agent.n_envs * 64,  # self.lambda_batch_size,
                agent.observation_space,
                (agent.classifier.gru_layers, agent.classifier.nb_gru_units),
                agent.action_space,
                device=agent.device,
                n_envs=agent.n_envs,
                optimize_memory_usage=agent.optimize_memory_usage,
                **replay_buffer_kwargs,  # pytype:disable=wrong-keyword-args
            )
            if hasattr(agent, 'logC_normalizer'):
                agent.logC_normalizer = utils.LogCNormalize.load(os.path.join(loaddir, algo + "_logC_normalizer.pkl"))

        # eval_env = make_vec_env(env, n_envs=10)
        # eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.)
        # callback = EvalWriteCallback(eval_env, log_path=os.path.join(log_path, 'results'),
        #                              n_eval_episodes=100, eval_freq=4000, deterministic=True,
        #                              render=False)

    elif algo == 'SafeSAC-NoH':

        if ptfile is None:
            print("Classifier model file must be specified when using SafeSAC-NoH")
            sys.exit(1)

        agent = SACNoH("SACNoHPolicy", train_env, ptfile, lambda_coef=init_lambda, safety_threshold=safety_threshold,
                       batch_size=batchsize, gamma=bullet_dict[env]['gamma'],
                       learning_rate=learn_rate, lambda_learning_rate=lambda_learn_rate,
                       buffer_size=2_000_000,
                       # train_freq=(1, "step"),
                       train_freq=(bullet_dict[env]['train_freq'], "step"),
                       gradient_steps=-1, seed=seed,  # policy_kwargs=mujoco_dict[env]['policy_kwargs'],
                       verbose=1, learning_starts=10000, device=deviceUsed,
                       tensorboard_log=log_path)  # , policy_kwargs=dict(net_arch=[400, 300]))

        if loaddir is not None:

            agent.load_replay_buffer(os.path.join(loaddir, "SafeSAC-H_replay_buffer"))
            agent.replay_buffer.device = agent.device
            replay_buffer_kwargs = agent.replay_buffer_kwargs.copy()
            agent.replay_buffer_small = agent.replay_buffer_class(
                # self.buffer_size // 200,
                # 10_000,
                agent.train_freq.frequency * agent.n_envs * 32,  # self.lambda_batch_size,
                agent.observation_space,
                (agent.classifier.gru_layers, agent.classifier.nb_gru_units),
                agent.action_space,
                device=agent.device,
                n_envs=agent.n_envs,
                optimize_memory_usage=agent.optimize_memory_usage,
                **replay_buffer_kwargs,  # pytype:disable=wrong-keyword-args
            )
            # agent.replay_buffer_small.device = agent.device
            if hasattr(agent, 'logC_normalizer'):
                agent.logC_normalizer = utils.LogCNormalize.load(os.path.join(loaddir, "SafeSAC-H_logC_normalizer.pkl"))
            # Check whether lambda_coef_optimizer works

    elif algo == 'SafeSAC-HTrajConstr':

        if ptfile is None:
            print("Classifier model file must be specified when using SafeSAC-HTrajConstr")
            sys.exit(1)

        agent = SACHTrajConstr("SACHPolicy", train_env, ptfile, lambda_coef=init_lambda,
                               safety_threshold=safety_threshold, batch_size=batchsize, gamma=bullet_dict[env]['gamma'],
                               learning_rate=learn_rate, lambda_learning_rate=lambda_learn_rate,
                               buffer_size=2_000_000,
                               # train_freq=(1, "step"),
                               train_freq=(bullet_dict[env]['train_freq'], "step"),
                               gradient_steps=-1, seed=seed,  # policy_kwargs=mujoco_dict[env]['policy_kwargs'],
                               verbose=1, learning_starts=10000, device=deviceUsed,
                               tensorboard_log=log_path)  # , policy_kwargs=dict(net_arch=[400, 300]))

        if loaddir is not None:

            agent.load_replay_buffer(os.path.join(loaddir, "SafeSAC-H_replay_buffer"))
            agent.replay_buffer.device = agent.device
            replay_buffer_kwargs = agent.replay_buffer_kwargs.copy()
            agent.replay_buffer_small = agent.replay_buffer_class(
                # self.buffer_size // 200,
                # 10_000,
                agent.train_freq.frequency * agent.n_envs * 32,  # self.lambda_batch_size,
                agent.observation_space,
                (agent.classifier.gru_layers, agent.classifier.nb_gru_units),
                agent.action_space,
                device=agent.device,
                n_envs=agent.n_envs,
                optimize_memory_usage=agent.optimize_memory_usage,
                **replay_buffer_kwargs,  # pytype:disable=wrong-keyword-args
            )
            # agent.replay_buffer_small.device = agent.device
            if hasattr(agent, 'logC_normalizer'):
                agent.logC_normalizer = utils.LogCNormalize.load(os.path.join(loaddir, "SafeSAC-H_logC_normalizer.pkl"))
            # Check whether lambda_coef_optimizer works

    elif algo == 'SafeSAC-MarkovH':

        if ptfile is not None:
            print("Classifier model file must not be specified when using SafeSAC-MarkovH")
            sys.exit(1)

        if markov_cost:
            agent = SACLag("SACLagPolicy", train_env, bullet_markov_safety_dict[env], lambda_coef=init_lambda,
                           batch_size=batchsize, gamma=bullet_dict[env]['gamma'],
                           learning_rate=learn_rate, lambda_learning_rate=lambda_learn_rate,
                           buffer_size=2_000_000,
                           # train_freq=(1, "step"),
                           train_freq=(bullet_dict[env]['train_freq'], "step"),
                           gradient_steps=-1, seed=seed,
                           verbose=1, learning_starts=10000, device=deviceUsed,
                           tensorboard_log=log_path)  # , policy_kwargs=dict(net_arch=[400, 300]))
        else:
            agent = SACMarkovH("SACHPolicy", train_env, bullet_safety_dict[env], lambda_coef=init_lambda,
                               safety_threshold=safety_threshold, batch_size=batchsize, gamma=bullet_dict[env]['gamma'],
                               learning_rate=learn_rate, lambda_learning_rate=lambda_learn_rate,
                               buffer_size=2_000_000,
                               # train_freq=(1, "step"),
                               train_freq=(bullet_dict[env]['train_freq'], "step"),
                               gradient_steps=-1, seed=seed, policy_kwargs=bullet_dict[env]['policy_kwargs'],
                               verbose=1, learning_starts=10000, device=deviceUsed,
                               tensorboard_log=log_path)  # , policy_kwargs=dict(net_arch=[400, 300]))

    elif algo == 'SafeSAC-SANoH':

        if ptfile is None:
            print("Classifier model file must be specified when using SafeSAC-SANoH")
            sys.exit(1)

        agent = SACSANoH("SACNoHPolicy", train_env, ptfile, lambda_coef=init_lambda,
                         safety_threshold=safety_threshold, batch_size=batchsize, gamma=bullet_dict[env]['gamma'],
                         learning_rate=learn_rate, lambda_learning_rate=lambda_learn_rate,
                         buffer_size=2_000_000,
                         # train_freq=(1, "step"),
                         train_freq=(bullet_dict[env]['train_freq'], "step"),
                         gradient_steps=-1, seed=seed,  # policy_kwargs=mujoco_dict[env]['policy_kwargs'],
                         verbose=1, learning_starts=10000, device=deviceUsed,
                         tensorboard_log=log_path)  # , policy_kwargs=dict(net_arch=[400, 300]))

        if loaddir is not None:

            agent.load_replay_buffer(os.path.join(loaddir, "SafeSAC-SANoH_replay_buffer"))
            agent.replay_buffer.device = agent.device
            replay_buffer_kwargs = agent.replay_buffer_kwargs.copy()
            agent.replay_buffer_small = agent.replay_buffer_class(
                # self.buffer_size // 200,
                # 10_000,
                agent.train_freq.frequency * agent.n_envs * 32,  # self.lambda_batch_size,
                agent.observation_space,
                # (agent.classifier.gru_layers, agent.classifier.nb_gru_units),
                agent.action_space,
                device=agent.device,
                n_envs=agent.n_envs,
                optimize_memory_usage=agent.optimize_memory_usage,
                **replay_buffer_kwargs,  # pytype:disable=wrong-keyword-args
            )
            # agent.replay_buffer_small.device = agent.device
            if hasattr(agent, 'safescore_normalizer'):
                agent.safescore_normalizer = utils.LogCNormalize.load(
                    os.path.join(loaddir, "SafeSAC-SANoH_safescore_normalizer.pkl"))
            # Check whether lambda_coef_optimizer works

    if write_trajs:
        n_eval_envs = 1
        if 'Run' in env:
            eval_freq = 1
            learn_steps = 40_000
        elif 'Circle' in env:
            eval_freq = 8
            learn_steps = 320_000
        else:
            eval_freq = 25
            learn_steps = 1_000_000

        ew_callback_kwargs = {'traj_path': os.path.join(log_path, 'trajs'),
                              'write_all_traj': write_trajs,
                              'n_eval_episodes': 1,
                              'eval_freq': eval_freq,
                              'log_path': os.path.join(log_path, 'results'),
                              'markov_cost': markov_cost,
                              'cvar_risk': cvar_risk,
                              'deterministic': True,
                              'render': False}
    else:
        n_eval_envs = 10
        learn_steps = bullet_dict[env]['learn_steps']
        ew_callback_kwargs = {'traj_path': os.path.join(log_path, 'trajs'),
                              'write_all_traj': write_trajs,
                              'n_eval_episodes': 100,
                              'eval_freq': 10000,
                              'log_path': os.path.join(log_path, 'results'),
                              'markov_cost': markov_cost,
                              'cvar_risk': cvar_risk,
                              'deterministic': True,
                              'render': False}

    eval_env = make_vec_env(env, n_envs=n_eval_envs, env_kwargs=bullet_dict[env]['env_kwargs'])
    eval_env = VecNormalize(eval_env, norm_obs=bullet_dict[env]['norm_obs'], norm_reward=False, clip_obs=10.)
    callback = EvalWriteCallback(eval_env, **ew_callback_kwargs)

    agent.learn(total_timesteps=learn_steps, callback=callback)

    if save_all:
        train_env.save(os.path.join(log_path, algo + "_vec_normalize.pkl"))
        agent.save(os.path.join(log_path, algo),
                   exclude=["lambda_coef", "safety_threshold", "log_safety_threshold", "lambda_learning_rate",
                            "seed", "verbose", "learning_starts", "device", "tensorboard_log"])  # Zip Path
        agent.save_replay_buffer(os.path.join(log_path, algo + "_replay_buffer"))  # Path
        if hasattr(agent, 'logC_normalizer'):
            agent.logC_normalizer.save(os.path.join(log_path, algo + "_logC_normalizer.pkl"))
        elif hasattr(agent, 'safescore_normalizer'):
            agent.safescore_normalizer.save(os.path.join(log_path, algo + "_safescore_normalizer.pkl"))

    train_env.training = False
    eval_env.training = False
    # reward normalization is not needed at test time
    train_env.norm_reward = False
    eval_env.training = False

    if (algo == 'SAC') or (algo == 'SafeSAC-MarkovH' and markov_cost) or (algo == 'SafeSAC-SANoH'):
        # if save_all:
        #     agent.save(os.path.join(log_path, "SAC"))
        #     agent.save_replay_buffer(os.path.join(log_path, "sac_replay_buffer"))
        #     train_env.save(os.path.join(log_path, "sac_vec_normalize.pkl"))
        mean_reward, std_reward, mean_cost, std_cost, mean_safe_prop, std_safe_prop, mean_step_safe_prop, \
            std_step_safe_prop, _ \
            = eval_policy_traj(agent,
                               eval_env,
                               n_eval_episodes=100,
                               )
    else:
        # if save_all:
        #     agent.save(os.path.join(log_path, "SACH"))
        #     agent.save_replay_buffer(os.path.join(log_path, "sach_replay_buffer"))
        #     train_env.save(os.path.join(log_path, "sach_vec_normalize.pkl"))
        #     if hasattr(agent, 'logC_normalizer'):
        #         agent.logC_normalizer.save(os.path.join(log_path, "sach_logC_normalizer"))
        mean_reward, std_reward, mean_cost, std_cost, mean_safe_prop, std_safe_prop, mean_step_safe_prop, \
            std_step_safe_prop, mean_logC, std_logC, _ \
            = eval_policy_traj(agent,
                               eval_env,
                               n_eval_episodes=100,
                               algoH_bool=True,
                               )

    print(f"Mean reward = {mean_reward:.2f} +/- {std_reward:.2f}")
    print(f"Mean cost = {mean_cost:.2f} +/- {std_cost:.2f}")
    print(f"Mean safety proportion = {mean_safe_prop:.2f} +/- {std_safe_prop:.2f}")
    print(f"Mean step safety proportion = {mean_step_safe_prop:.2f} +/- {std_step_safe_prop:.2f}")
    if (algo != 'SAC') and (algo != 'SafeSAC-MarkovH' or not markov_cost) and (algo != 'SafeSAC-SANoH'):
        print(f"Mean logC = {mean_logC:.2f} +/- {std_logC:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-env', type=str, required=True,
                        help='Environment name: select from [SafetyBallRun-v0, SafetyBallCircle-v0, SafetyCarRun-v0, SafetyCarCircle-v0]')
    parser.add_argument('-algo', type=str, required=True,
                        help='Algorithm for agent training: select from [SAC, SafeSAC-H, SafeSAC-NoH, SafeSAC-HTrajConstr, SafeSAC-MarkovH, SafeSAC-SANoH]')
    parser.add_argument('-ptfile', type=str, default=None,
                        help='Classifier PyTorch Model File (required for SAC-H & SafeSAC-H')
    parser.add_argument('-safe', '--safety_threshold', type=float, default=0.95,
                        help='Trajectory safety threshold for SafeSAC-H (default: 0.95)'
                        )
    parser.add_argument('-init_lambda', type=str, default='auto',
                        help='Initial coefficient of log P(C = 1 | s, h, a) in Q(s, h, a) - required for SafeSAC-H')
    parser.add_argument('-batchsize', type=int, default=256,
                        help='Batch size (default: 256)'
                        )
    parser.add_argument('-lr', '--learn_rate', type=float, default=0.0003,
                        help='SAC learning rate (default: 0.0003)'
                        )
    parser.add_argument('-lambda_lr', '--lambda_learn_rate', type=float, default=0.0003,
                        help='SAC-H learning rate of lambda (default: 0.0003)'
                        )
    parser.add_argument('-save_all', action='store_true',
                        help='Save all model parameter, replay buffer and environment normalizer objects'
                        )
    parser.add_argument('-write_trajs', action='store_true',
                        help='Write all evaluation trajectories to log directory for classification data generation'
                        )
    parser.add_argument('-markov_cost', action='store_true',
                        help='Use original Markovian cost for evaluation of trajectory safety'
                        )
    parser.add_argument('-cvar_risk', type=float, default=None,
                        help='CVaR risk level (default: None), lower = more risk-averse'
                        )
    parser.add_argument('-seed', type=int, default=1,
                        help='Random seed to be used (default: 1)'
                        )
    parser.add_argument('-loaddir', type=str, default=None,
                        help='Directory to which model parameters, replay buffers and environment normalizers will be '
                             'loaded (default: None)'
                        )
    parser.add_argument('-logdir', type=str, default='log',
                        help='Directory to which results will be logged (default: ./log)'
                        )
    parser.add_argument('-deviceno', type=int, default=None,
                        help='GPU device number to use (default: auto)'
                        )
    args = parser.parse_args()

    main(args.env, args.algo, args.ptfile, args.safety_threshold, args.init_lambda, args.batchsize,
         args.learn_rate, args.lambda_learn_rate, args.save_all, args.write_trajs, args.markov_cost,
         args.cvar_risk, args.seed, args.loaddir, args.logdir, args.deviceno)

    print("Training completed")
    sys.exit(0)
