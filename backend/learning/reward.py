from typing import Any, Dict


def calculate_reward(evaluation: Dict[str, Any], attempts: int, execution_time: float) -> float:
    """
    Determines the RL reward for a task execution (Section 15).
    Optimizes for Success + Quality + Efficiency.
    """
    if evaluation.get("complete", False):
        base = 1.0 * evaluation.get("quality_score", 1.0)
        penalty = 0.1 * (attempts - 1)
        time_penalty = min(0.2, execution_time * 0.01)
        return max(0.1, base - penalty - time_penalty)
    else:
        return -1.0
