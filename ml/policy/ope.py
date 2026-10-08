"""Off-policy evaluation (OPE) for logged bandit decisions.

Given decisions logged by a behaviour policy — context, chosen action, the
probability the behaviour policy gave that action (propensity), and the
observed reward — these estimators predict how a *different* target policy
would have performed without deploying it:

* IPS   — inverse propensity scoring: unbiased, high variance.
* SNIPS — self-normalized IPS: small bias, much lower variance.
* DM    — direct method: average of a reward model's predictions for the
          target policy's choices (biased if the model is wrong).
* DR    — doubly robust: DM plus an IPS correction of the model's residual;
          unbiased if either the propensities or the reward model are correct.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List

TargetPolicy = Callable[[Dict[str, List[float]]], Dict[str, float]]
RewardModel = Callable[[str, List[float]], float]


@dataclass
class LoggedDecision:
    contexts: Dict[str, List[float]]  # per-arm context vectors
    action: str
    propensity: float
    reward: float


def _target_probability(policy: TargetPolicy, record: LoggedDecision) -> float:
    return float(policy(record.contexts).get(record.action, 0.0))


def ips(records: List[LoggedDecision], policy: TargetPolicy) -> float:
    if not records:
        return math.nan
    return sum(_target_probability(policy, r) / r.propensity * r.reward for r in records) / len(records)


def snips(records: List[LoggedDecision], policy: TargetPolicy) -> float:
    weights = [_target_probability(policy, r) / r.propensity for r in records]
    total = sum(weights)
    if total == 0:
        return math.nan
    return sum(w * r.reward for w, r in zip(weights, records, strict=True)) / total


def direct_method(records: List[LoggedDecision], policy: TargetPolicy, model: RewardModel) -> float:
    if not records:
        return math.nan
    values = []
    for record in records:
        target = policy(record.contexts)
        values.append(sum(p * model(arm, record.contexts[arm]) for arm, p in target.items()))
    return sum(values) / len(values)


def doubly_robust(records: List[LoggedDecision], policy: TargetPolicy, model: RewardModel) -> float:
    if not records:
        return math.nan
    values = []
    for record in records:
        target = policy(record.contexts)
        baseline = sum(p * model(arm, record.contexts[arm]) for arm, p in target.items())
        weight = target.get(record.action, 0.0) / record.propensity
        residual = record.reward - model(record.action, record.contexts[record.action])
        values.append(baseline + weight * residual)
    return sum(values) / len(values)


def effective_sample_size(records: List[LoggedDecision], policy: TargetPolicy) -> float:
    """Kish's effective sample size of the importance weights (low = unreliable estimate)."""
    weights = [_target_probability(policy, r) / r.propensity for r in records]
    squares = sum(w * w for w in weights)
    return (sum(weights) ** 2 / squares) if squares else 0.0
