"""On-policy contextual bandit. Replace the reward function with your environment."""

import numpy as np

from macfit import Client


def reward(obs, actions):
    return np.where((obs[:, 0] > 0) == np.asarray(actions), 1.0, -1.0)


rng = np.random.default_rng(101)
w = rng.normal(0, 0.02, (2, 16)).astype("f")
client = Client.from_features(w, lr=0.01, rank=4, seed=42)
test = rng.normal(size=(1024, 16)).astype("f")


def score():
    print("Greedy reward", reward(test, client.probabilities(test).argmax(1)).mean())


score()
for i in range(128):
    obs = rng.normal(size=(64, 16)).astype("f")
    actions = client.sample(obs, seed=i)
    client.reinforce(obs, actions, reward(obs, actions))
score()
