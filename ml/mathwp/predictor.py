"""Runtime access to Darkrai's trained maths model (cached and thread-safe)."""

from __future__ import annotations

import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, List, Optional, Tuple

from ml.mathwp.expression import masked_text

logger = logging.getLogger(__name__)
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "models" / "checkpoints" / "darkrai-math"
CACHE_SIZE = 512

MathPrediction = Tuple[str, float, List[Tuple[str, float]]]


class MathPredictor:
    def __init__(self, backend: Any, name: str):
        self.backend = backend
        self.name = name
        self._cache: OrderedDict[str, MathPrediction] = OrderedDict()
        self._lock = threading.Lock()

    def predict(self, text: str) -> MathPrediction:
        with self._lock:
            if text in self._cache:
                self._cache.move_to_end(text)
                return self._cache[text]
            labels, confidences, alternatives = self.backend.predict([masked_text(text)])
            result = (labels[0], confidences[0], alternatives[0])
            self._cache[text] = result
            if len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
            return result


def load_math_predictor(directory: Optional[str] = None, kind: Optional[str] = None) -> Optional[MathPredictor]:
    """The fine-tuned maths model if present, else its baseline, else None.

    ``DARKRAI_MATH_PATH`` points at a checkpoint directory; ``DARKRAI_MATH_MODEL``
    is ``auto`` (default), ``minilm``, ``baseline``, or ``off``.
    """
    path = Path(directory or os.getenv("DARKRAI_MATH_PATH") or DEFAULT_DIR)
    kind = (kind or os.getenv("DARKRAI_MATH_MODEL") or "auto").lower()
    if kind == "off":
        return None
    try:
        if kind in ("auto", "minilm") and (path / "minilm" / "config.json").exists():
            from ml.mathwp.model import NeuralMath

            return MathPredictor(NeuralMath.load(path / "minilm"), NeuralMath.name)
        if kind in ("auto", "baseline") and (path / "baseline.pkl").exists():
            from ml.mathwp.model import BaselineMath

            return MathPredictor(BaselineMath.load(path / "baseline.pkl"), BaselineMath.name)
    except Exception as exc:  # a broken checkpoint must not take the agent down
        logger.warning("Could not load the maths model from %s: %s", path, exc)
    return None
