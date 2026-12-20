"""A complete fork-to-update example with no simulator or model downloads."""

from forkrl import Engine, aligned_returns, export, scalar
from forkrl.demo import Inventory
from macfit import Client
import numpy as np


def main():
    sim = Inventory()
    engine = Engine(sim, scalar(lambda decision: 1), policy_id="sell-v1")
    inputs = np.eye(2, dtype="f")
    rewards = []
    for demand in (0, 3):
        root = sim.start(demand)
        outcomes = engine.run(root)
        row, _ = export(root, outcomes, group=demand, policy_id=engine.policy_id)
        rewards.append(aligned_returns(row, [0, 1]))
    # The fixed columns mean save and buy. No labels or returns enter inputs.
    np.testing.assert_equal(rewards, [[0, -1], [0, 2]])
    model = Client.from_features(np.zeros((2, 2)), lr=0.04, seed=77)
    before = model.probabilities(inputs)
    model.rl(inputs, rewards, steps=40)
    after = model.probabilities(inputs)
    np.testing.assert_array_equal(after.argmax(1), [0, 1])
    if not np.all(((after - before) * rewards).sum(1) > 0):
        raise ValueError("Expected higher return in both contexts")
    print("Probability of buying for low and high demand:", after[:, 1])


if __name__ == "__main__":
    main()
