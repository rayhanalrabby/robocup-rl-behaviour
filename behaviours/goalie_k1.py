from behaviours import goalie
from envs.goalie_k1_env import GoalieK1Env

# The goalie task in the K1 world. Same scripted goalies as goalie.py, without the stance output.

ENV = GoalieK1Env
EVAL_EPISODES = goalie.EVAL_EPISODES

# Training settings used unless the command line says otherwise
TRAINING = {"gamma": 0.99, "n_envs": 16, "n_steps": 256, "batch_size": 512}
# Goalie x, y, cos, sin, forward, sideways, turn, ball x, y, velocity x, y, seen, time since, stance, crossing (coming, where, when), 4 spare
INPUT_SCALE = [1, 3, 1, 1, 1.5, 1.5, 1, 2, 5, 1, 1.5, 1, 1, 1, 1, 4, 2, 1, 1, 1, 1]
SCRIPTED = {name: (lambda obs, policy=policy: policy(obs)[:3]) for name, policy in goalie.SCRIPTED.items()}


def evaluate(policy, episodes=EVAL_EPISODES, env_config=None, first_seed=0):
    return goalie.evaluate(policy, episodes, env_config, env_class=ENV, first_seed=first_seed)
