"""CPU policy training on simulated stock-day episodes."""

import cma
import gymnasium as gym
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from stable_baselines3 import A2C, PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv


class StockDay(gym.Env):
    def __init__(self, features, rewards, fills, final_entry, days, continuous, cycle_days=False):
        self.features, self.rewards, self.fills = features, rewards, fills
        self.final_entry, self.days = final_entry, days
        self.continuous = continuous
        self.cycle_days = cycle_days
        self.episodes_started = 0
        self.observation_space = gym.spaces.Box(-8., 8., shape=(features.shape[1],), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., shape=(1,), dtype=np.float32) if continuous else gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.cycle_days:
            if self.episodes_started % len(self.days) == 0:
                self.order = self.np_random.permutation(len(self.days))
            index = self.order[self.episodes_started % len(self.days)]
        else:
            index = self.np_random.integers(len(self.days))
        self.day = self.days[index]
        self.episodes_started += 1
        self.position = 0
        return self.features[self.day[0]], {}

    def step(self, action):
        row = self.day[self.position]
        trade = bool(action[0] > 0) if self.continuous else bool(action)
        executed = bool((trade or self.final_entry[row]) and self.fills[row])
        self.position += 1
        done = executed or self.position == len(self.day)
        observation = np.zeros(self.features.shape[1], np.float32) if done else self.features[self.day[self.position]]
        return observation, float(self.rewards[row] if executed else 0), done, False, {}


class FullHistoryPass(BaseCallback):
    def _on_step(self):
        return any(env.episodes_started <= len(env.days) for env in self.training_env.envs)


def fit_advanced(x_train, train, reward, filled, x_eval=None, *, refit=None, model_path=None):
    scaler = StandardScaler().fit(x_train)
    features = scaler.transform(x_train).clip(-8, 8).astype(np.float32)
    days = list(train.groupby(["ticker", "session"], sort=False).indices.values())
    final_entry = train.next_bar_start.dt.hour.eq(14).to_numpy()
    rewards = reward / 100
    scores = {}
    torch.set_num_threads(2)
    for cls, options in (
        (PPO, {"n_steps": 256, "batch_size": 64, "n_epochs": 4}),
        (A2C, {"n_steps": 32}),
        (SAC, {"learning_starts": 256, "train_freq": 8, "gradient_steps": 2, "batch_size": 64}),
    ):
        if refit is not None and cls.__name__ != refit:
            continue
        if refit is None:
            env = StockDay(features, rewards, filled, final_entry, days, cls is SAC)
            steps = 12_288
            coverage = None
        else:
            shards = min(16, len(days))
            env = DummyVecEnv([
                lambda batch=days[i::shards]: StockDay(
                    features, rewards, filled, final_entry, batch, cls is SAC, cycle_days=True)
                for i in range(shards)
            ])
            steps = shards * (max(len(part.days) for part in env.envs) + 1) * max(map(len, days))
            coverage = FullHistoryPass()
        model = cls("MlpPolicy", env, seed=42, device="cpu", policy_kwargs={"net_arch": [24, 24]}, **options)
        model.learn(total_timesteps=steps, callback=coverage)
        if refit is not None:
            import joblib

            model.save(model_path)
            joblib.dump(scaler, model_path.with_suffix(".scaler.joblib"))
            assert all(part.episodes_started > len(part.days) for part in env.envs)
            return len(days), model.num_timesteps
        evaluation = scaler.transform(x_eval).clip(-8, 8).astype(np.float32)
        if cls is SAC:
            action, _ = model.predict(evaluation, deterministic=True)
            scores[cls.__name__] = action[:, 0]
        else:
            with torch.no_grad():
                distribution = model.policy.get_distribution(torch.as_tensor(evaluation)).distribution
                logits = distribution.logits
                scores[cls.__name__] = (logits[:, 1] - logits[:, 0]).numpy()
        print(f"  {cls.__name__} trained on CPU", flush=True)

    features = np.column_stack((features, np.ones(len(features))))
    evaluation = scaler.transform(x_eval).clip(-8, 8).astype(np.float32)
    evaluation = np.column_stack((evaluation, np.ones(len(evaluation))))
    day_rows = np.full((len(days), max(map(len, days))), -1)
    for i, day in enumerate(days):
        day_rows[i, :len(day)] = day
    valid = (day_rows >= 0) & filled[day_rows]
    forced = final_entry[day_rows]

    def objective(weights):
        signal = (features @ weights)[day_rows]
        enters = valid & ((signal > 0) | forced)
        chosen = day_rows[np.arange(len(days)), enters.argmax(axis=1)]
        return -np.where(enters.any(axis=1), rewards[chosen], 0).mean()

    rng = np.random.default_rng(42)
    center, spread = np.zeros(features.shape[1]), np.ones(features.shape[1])
    best = center.copy()
    for _ in range(20):
        batch = rng.normal(center, spread, size=(24, len(center)))
        elite = batch[np.argsort([objective(point) for point in batch])[:6]]
        center, spread = elite.mean(axis=0), elite.std(axis=0).clip(.05)
        best = min((best, elite[0]), key=objective)
    scores["CEM"] = evaluation @ best
    search = cma.CMAEvolutionStrategy(np.zeros(features.shape[1]), .65,
                                      {"seed": 42, "maxiter": 20, "popsize": 24, "verbose": -9})
    while not search.stop():
        population = search.ask()
        search.tell(population, [objective(point) for point in population])
    scores["CMA-ES"] = evaluation @ search.result.xbest
    return scores
