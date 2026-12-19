from behaviours import goalie
from envs.goalie_k1_env import GoalieK1Env

# The goalie task in the K1 world. Same scripted goalies as goalie.py, without the stance output.

ENV = GoalieK1Env
EVAL_EPISODES = goalie.EVAL_EPISODES
SCRIPTED = {name: (lambda obs, policy=policy: policy(obs)[:3]) for name, policy in goalie.SCRIPTED.items()}


def evaluate(policy, episodes=EVAL_EPISODES, env_config=None):
    return goalie.evaluate(policy, episodes, env_config, env_class=ENV)
