"""Run every test against a throwaway data directory.

This must execute before any backend module is imported: the database engine
and the default memory/replay/reliability paths are resolved from
DARKRAI_DATA_DIR, so production data under ./data is never touched by tests.
"""

import os
import shutil
import tempfile

_TEST_DATA_DIR = tempfile.mkdtemp(prefix="darkrai-tests-")
os.environ["DARKRAI_DATA_DIR"] = _TEST_DATA_DIR
for variable in (
    "DATABASE_URL",
    "VECTOR_DATABASE_URL",
    "DARKRAI_GOAL_MODEL_PATH",
    "DARKRAI_PLANNER_MODEL_PATH",
    "DARKRAI_EVALUATOR_MODEL_PATH",
):
    os.environ.pop(variable, None)


def pytest_sessionfinish(session, exitstatus):
    try:
        from backend.database.db import engine

        engine.dispose()
    except Exception:
        pass
    shutil.rmtree(_TEST_DATA_DIR, ignore_errors=True)
