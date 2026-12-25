"""OPTIONAL STEP B - PPO baseline (B2). pip install stable-baselines3 gymnasium
Daily action = irrigation depth. Same crop model as the other methods, without
the hourly energy limits, so report it separately from the main table."""
import gymnasium as gym, numpy as np
from stable_baselines3 import PPO
import config as C, models as M
from climate import make_season

class Farm(gym.Env):
    observation_space = gym.spaces.Box(-5, 5, (3,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (1,), np.float32)
    def _obs(self):
        d = self.wx[self.i]
        return np.array([self.dep/M.TAW, d["et0"]/10, self.i/C.DAYS], np.float32)
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        s = options["season"] if options else int(self.np_random.integers(100, 10000))
        self.wx, self.i, self.dep, self.water = make_season(s), 0, 0.3*M.RAW, 0.0
        return self._obs(), {}
    def step(self, a):
        depth = (float(a[0]) + 1) / 2 * C.MAX_DEPTH_MM
        d = self.wx[self.i]
        self.water += depth * C.AREA_M2 / 1000 / C.DRIP_EFF
        self.dep -= depth
        etc = M.kc(self.i) * d["et0"]
        eta = M.stress(self.dep) * etc
        self.dep = max(0.0, self.dep + eta - d["rain"])
        reward = -0.05*depth - 1.0*max(0, self.dep - M.RAW)
        self.i += 1
        done = self.i == C.DAYS
        if done: self.i -= 1
        return self._obs(), reward, done, False, {}

if __name__ == "__main__":
    for train_seed in range(3):
        model = PPO("MlpPolicy", Farm(), seed=train_seed, verbose=0).learn(500 * C.DAYS)
        env, water = Farm(), []
        for s in C.SEEDS:                       # evaluation seasons unseen in training
            obs, _ = env.reset(options={"season": s}); done = False
            while not done:
                obs, _, done, _, _ = env.step(model.predict(obs, deterministic=True)[0])
            water.append(env.water)
        print(f"train seed {train_seed}: {np.mean(water):.1f} m3")
