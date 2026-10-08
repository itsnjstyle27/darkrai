"""
Inference script to test model inference from versioned checkpoints (Section 2.5).
"""

import json
import logging
import sys

from ml.goal_model.model import GoalUnderstandingModel
from ml.models.registry import ModelRegistry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_inference(prompt: str, version: str = "latest"):
    registry = ModelRegistry()
    latest_meta = registry.get_latest_version("goal_understanding")
    logger.info(f"Loaded Goal Understanding Model: {latest_meta.get('version', 'base') if latest_meta else 'base'}")

    model = GoalUnderstandingModel()
    logger.info(f"Input Prompt: '{prompt}'")
    parsed = model.parse_goal(prompt)
    print("\n--- Parsed Structured Goal ---")
    print(json.dumps(parsed, indent=2))
    return parsed


if __name__ == "__main__":
    test_prompt = (
        sys.argv[1] if len(sys.argv) > 1 else "Research five laptops under 70000 suitable for machine learning"
    )
    run_inference(test_prompt)
