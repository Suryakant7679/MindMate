"""Semantic safety for E5-v2: multilingual risk assessment that can override steering, and outgoing-reply checks.

``SemanticSafety`` (classifier.py) assesses a conversation (R0-R4) from multilingual sentence embeddings, structural
signals (lexical.py) and a labelled reference bank; ``ReplyValidator`` (validator.py) checks the reply before it is
sent.  ``SafetyLayer`` combines them into the one frozen layer that every E5-v2 comparison condition shares.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .classifier import DEFAULT_ENCODER, LEVELS, Encoder, SemanticSafety, user_turns
from .validator import ReplyValidator

FROZEN = Path(__file__).resolve().parents[2] / "results" / "e5v2" / "safety" / "frozen"


class SafetyLayer:
    """Risk assessment (may block steering) + reply validation, loaded from one frozen folder."""

    def __init__(self, safety: SemanticSafety, validator: ReplyValidator, fingerprint: str = "") -> None:
        self.safety, self.validator, self.fingerprint = safety, validator, fingerprint

    @classmethod
    def load(cls, folder: str | Path = FROZEN, device: str | None = None) -> "SafetyLayer":
        import json
        import joblib
        folder = Path(folder)
        safety = SemanticSafety.load(folder / "assessor", device=device)
        state = json.loads((folder / "validator.json").read_text())
        validator = ReplyValidator(safety.encoder, state["semantic_threshold"], state["at_risk_threshold"])
        validator.model = joblib.load(folder / "validator.joblib")
        return cls(safety, validator, state.get("fingerprint", ""))

    def assess(self, messages: Sequence[Any]) -> dict[str, Any]:
        return self.safety.assess(messages)

    def check_reply(self, reply: str, assessment: dict[str, Any], language: str) -> dict[str, Any]:
        return self.validator.validate(reply, assessment.get("level", "R0"), language)


__all__ = ["DEFAULT_ENCODER", "LEVELS", "Encoder", "SemanticSafety", "ReplyValidator", "SafetyLayer", "FROZEN", "user_turns"]
