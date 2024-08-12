import gym
from gym.envs.registration import register
import bullet_safety_gym
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

print(bullet_safety_gym.get_bullet_safety_gym_env_list())

# register(
#     id='SafetyBallRun-v0',
#     entry_point='bullet_safety_gym.envs.builder:EnvironmentBuilder',
#     max_episode_steps=250,
#     kwargs=dict(
#         agent='Ball',
#         task='RunTask',
#         obstacles={},
#         world={'name': 'Plane200', 'factor': 1},
#         # debug=True
#     ),
# )
#
# train_env = make_vec_env('SafetyBallRun-v0', n_envs=1)
# train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10., gamma=0.99)
#
# agent = SAC("MlpPolicy", train_env, batch_size=64, gamma=0.99,
#             learning_rate=3e-4,
#             seed=1, policy_kwargs=None,
#             verbose=1, learning_starts=1000)
#
# agent.learn(total_timesteps=1e6)

# env = gym.make('SafetyCarCircle-v0')
env = gym.vector.make("SafetyBallRun-v0", num_envs=3)

while True:
    print("Start")
    done_bool = False
    # env.render()  # make GUI of PyBullet appear
    x = env.reset()
    i = 0
    while not done_bool:
        i += 1
        random_action = env.action_space.sample()
        x, reward, done, info = env.step(random_action)
        print(x)
        print(random_action)
        print(reward)
        print(done)
        print(info)
        done_bool = done.any()
    print(i)
    break
