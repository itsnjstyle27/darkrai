"""Contextual-bandit policy and off-policy evaluation."""

import numpy as np
import pytest

from ml.policy.bandit import CONTEXT_DIM, PROJECTION_DIM, LinUCBPolicy, arm_context
from ml.policy.ope import LoggedDecision, direct_method, doubly_robust, effective_sample_size, ips, snips


def _context(cluster: int, rng, similarity=0.3, deterministic=True) -> np.ndarray:
    vector = np.zeros(PROJECTION_DIM)
    vector[cluster] = 1.0
    vector += rng.normal(0, 0.05, PROJECTION_DIM)
    return arm_context(vector / np.linalg.norm(vector), similarity, deterministic, False, 0.5)


def test_prior_reproduces_zero_shot_ranking():
    policy = LinUCBPolicy(persist=False, alpha=0.0)
    rng = np.random.default_rng(0)
    contexts = {"a": _context(0, rng, similarity=0.5), "b": _context(0, rng, similarity=0.1)}
    scores = policy.scores(contexts)
    assert scores["a"][0] > scores["b"][0]
    assert sum(policy.distribution(scores).values()) == pytest.approx(1.0)


def test_policy_learns_which_tool_fits_which_task_cluster():
    """Semantic similarity is misleading; rewards reveal that cluster 1 needs tool b."""
    rng = np.random.default_rng(1)
    policy = LinUCBPolicy(persist=False, alpha=0.2)

    def choose(cluster):
        contexts = {"a": _context(cluster, rng, 0.45), "b": _context(cluster, rng, 0.30)}
        scores = policy.scores(contexts)
        return max(scores, key=lambda tool: sum(scores[tool])), contexts

    def accuracy(n=40):
        hits = 0
        for i in range(n):
            cluster = i % 2
            chosen, _ = choose(cluster)
            hits += chosen == ("a" if cluster == 0 else "b")
        return hits / n

    before = accuracy()
    for i in range(60):
        cluster = i % 2
        contexts = {"a": _context(cluster, rng, 0.45), "b": _context(cluster, rng, 0.30)}
        best = "a" if cluster == 0 else "b"
        for tool, x in contexts.items():
            policy.update(tool, x, 1.0 if tool == best else 0.0)
    after = accuracy()
    assert before == pytest.approx(0.5, abs=0.05)
    assert after >= 0.95


def test_policy_state_round_trips_to_disk(tmp_path):
    path = str(tmp_path / "policy.json")
    policy = LinUCBPolicy(filepath=path)
    x = np.ones(CONTEXT_DIM) / CONTEXT_DIM
    policy.update("calculator", x, 1.0)
    reloaded = LinUCBPolicy(filepath=path)
    assert reloaded.arms["calculator"].updates == 1
    assert np.allclose(reloaded.arms["calculator"].A, policy.arms["calculator"].A)
    assert reloaded.stats()["calculator"]["observed_success_rate"] == 1.0


def test_ope_estimators_recover_target_policy_value():
    """Uniform logging over two arms; target always picks the arm whose context[0] is larger."""
    rng = np.random.default_rng(3)
    records = []
    true_rewards = []
    for _ in range(4000):
        contexts = {"a": [rng.random()], "b": [rng.random()]}
        action = "a" if rng.random() < 0.5 else "b"
        reward = float(rng.random() < contexts[action][0])
        records.append(LoggedDecision(contexts, action, 0.5, reward))
        target_arm = max(contexts, key=lambda arm: contexts[arm][0])
        true_rewards.append(contexts[target_arm][0])

    def target(contexts):
        best = max(contexts, key=lambda arm: contexts[arm][0])
        return {arm: 1.0 if arm == best else 0.0 for arm in contexts}

    def model(arm, x):
        return x[0]

    truth = float(np.mean(true_rewards))  # ≈ 2/3
    assert ips(records, target) == pytest.approx(truth, abs=0.03)
    assert snips(records, target) == pytest.approx(truth, abs=0.03)
    assert direct_method(records, target, model) == pytest.approx(truth, abs=0.01)
    assert doubly_robust(records, target, model) == pytest.approx(truth, abs=0.02)
    assert 1500 < effective_sample_size(records, target) < 2500
