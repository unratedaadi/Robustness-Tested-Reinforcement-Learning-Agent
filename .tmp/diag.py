import sys, numpy as np, collections
from stable_baselines3 import PPO
from scheduler_env import SchedulerConfig, ServerSchedulerEnv
from heuristic import edf_action
cfg = SchedulerConfig(); env = ServerSchedulerEnv(cfg)
model = PPO.load(sys.argv[1], device="cpu")
rews, miss, acts = [], [], collections.Counter()
for ep in range(10):
    obs, _ = env.reset(seed=5000+ep); total = 0.0
    while True:
        a = int(model.predict(obs, deterministic=True)[0]); acts[a] += 1
        obs, r, t, tr, info = env.step(a); total += r
        if t or tr: break
    rews.append(total); miss.append(info["missed"]/max(info["arrived"],1))
print(f"reward {np.mean(rews):.1f} miss {np.mean(miss):.3f} actions {dict(sorted(acts.items()))}")
