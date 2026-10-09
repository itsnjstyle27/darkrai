"""Runtime access to a trained Darkrai language model (cached and thread-safe)."""

from __future__ import annotations

import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional, Tuple

from backend.agent.text_rules import normalize
from ml.nlu.schema import Frame, spans_from_tags, words

logger = logging.getLogger(__name__)
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "models" / "checkpoints" / "darkrai-nlu"
CACHE_SIZE = 512


class NLUPredictor:
    def __init__(self, backend: Any, name: str):
        self.backend = backend
        self.name = name
        self._cache: OrderedDict[Tuple[str, str], Frame] = OrderedDict()
        self._lock = threading.Lock()

    def predict(self, text: str, context: str) -> Frame:
        key = (text, context)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            tokens = words(normalize(text))
            frames, confidences, tags, alternatives = self.backend.predict([tokens], [context])
            frame = Frame(
                frames[0], confidences[0], tokens, spans_from_tags(tokens, tags[0]), alternatives[0], source=self.name
            )
            self._cache[key] = frame
            if len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
            return frame


def load_predictor(directory: Optional[str] = None, kind: Optional[str] = None) -> Optional[NLUPredictor]:
    """The fine-tuned model if present, else the baseline, else None (rules only).

    ``DARKRAI_NLU_PATH`` points at a checkpoint directory; ``DARKRAI_NLU_MODEL``
    is ``auto`` (default), ``minilm``, or ``baseline``.
    """
    path = Path(directory or os.getenv("DARKRAI_NLU_PATH") or DEFAULT_DIR)
    kind = (kind or os.getenv("DARKRAI_NLU_MODEL") or "auto").lower()
    try:
        if kind in ("auto", "minilm") and (path / "minilm" / "config.json").exists():
            from ml.nlu.model import NeuralNLU

            model = NeuralNLU.load(path / "minilm")
            return NLUPredictor(model, model.name)
        if kind in ("auto", "baseline") and (path / "baseline.pkl").exists():
            from ml.nlu.baseline import BaselineNLU

            return NLUPredictor(BaselineNLU.load(path / "baseline.pkl"), BaselineNLU.name)
    except Exception as exc:  # a broken checkpoint must not take the agent down
        logger.warning("Could not load the language model from %s: %s", path, exc)
    return None
