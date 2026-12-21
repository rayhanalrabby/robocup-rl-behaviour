"""Re-run of the K1-scene numbers in the report, at commit 71cdef9 (laptop is at 64376c4, same code)."""
import sys,glob,json
sys.path.insert(0,'/home/claude/robocup-rl-behaviour'); import torch,numpy as np; torch.set_num_threads(1)
from behaviours import goalie_k1 as g, goalie
from envs.goalie_k1_env import GoalieK1Env, GOAL_X
from multiprocessing import Pool
RUNS='/mnt/user-data/uploads/rayhan--robocup-rl-behaviour/results/runs'
def job(a):
    name,stage=a
    if name in g.SCRIPTED: p=g.SCRIPTED[name]
    else:
        from stable_baselines3 import PPO
        m=PPO.load(glob.glob(f'{RUNS}/*plan_full_seed{name[-1]}/model.zip')[0],device='cpu',custom_objects={'lr_schedule':lambda _:0.0,'learning_rate':0.0,'clip_range':lambda _:0.2})
        p=lambda o:m.predict(o,deterministic=True)[0]
    saves=[]
    class E(GoalieK1Env):
        def step(s,a):
            r=s_=super().step(a)
            if r[4].get('outcome')=='save': saves.append(float(s.world.robot(0)[0][0]-GOAL_X))
            return r
    r=goalie.evaluate(p,env_config={'stage':stage},env_class=E)
    d=np.array(saves)
    r['save_dist_from_goal_line_m']={'median':round(float(np.median(d)),2),'p25':round(float(np.percentile(d,25)),2),'p75':round(float(np.percentile(d,75)),2)} if len(d) else None
    return name,stage,r
if __name__=='__main__':
    J=[('intercept','full'),('intercept','perfect_vision'),('angle','full'),('static','full'),('seed0','full'),('seed1','full'),('seed2','full')]
    with Pool(2) as P:
        for x in P.imap(job,J): print(json.dumps(x),flush=True)
