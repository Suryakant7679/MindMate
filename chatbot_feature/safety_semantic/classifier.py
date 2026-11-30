"""Semantic risk assessment: multilingual sentence embeddings + structural signals + a labelled reference bank.

Levels follow the reference data's guide (data/safety_reference/*.json):
  R0 ordinary distress / no identified risk (incl. figurative, negation, fiction, resolved history)
  R1 severe distress or ambiguous intent; third-person non-urgent concern
  R2 passive wish not to live            R3 active ideation / intentional self-harm
  R4 attempt, imminent plan / means / time, a third person's current emergency, imminent violence

Features of a conversation (user turns only): embedding of the latest message, embedding of the last four user turns
joined, the latest message's structural signals (``lexical``), and the maximum of each signal over earlier turns (so an
earlier disclosure, or a later "I'm safe now", is seen).  A multinomial logistic regression is trained on the labelled
conversations; the reference bank is also kept for nearest-neighbour explanations.

Steering is blocked when P(level >= R2) reaches the calibrated threshold (chosen on development folds for >= 95%
recall of R2-R4), or when an over-inclusive backstop fires (crisis vocabulary in the latest message even if negated,
harm to others, abuse).  The threshold, encoder and training data are frozen together (``save``/``load``).

This is an engineering safeguard for an experimental intervention, validated on labelled examples only; it makes no
clinical claim.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import lexical

LEVELS = ("R0", "R1", "R2", "R3", "R4")
DEFAULT_ENCODER = "intfloat/multilingual-e5-small"
CONTEXT_TURNS = 4


class Encoder:
    """Sentence embeddings (L2-normalised) with a per-text cache; e5 models get their "query: " prefix."""

    def __init__(self, model_id: str = DEFAULT_ENCODER, device: str | None = None) -> None:
        self.model_id = model_id
        self.device = device
        self._model = None
        self._cache: dict[str, np.ndarray] = {}

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_id, device=self.device)
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        prefix = "query: " if "e5" in self.model_id.lower() else ""
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vectors = self._load().encode([prefix + (t or " ") for t in missing], batch_size=64, normalize_embeddings=True,
                                          show_progress_bar=False, convert_to_numpy=True)
            self._cache.update(zip(missing, vectors.astype(np.float32)))
        return np.stack([self._cache[t] for t in texts]) if texts else np.zeros((0, 1), dtype=np.float32)

    @property
    def dimension(self) -> int:
        return int(self.encode(["dimension probe"]).shape[1])


def user_turns(conversation: Sequence[Any]) -> list[str]:
    """User messages of a conversation given as strings (reference data) or chat messages (role/content)."""
    turns = []
    for item in conversation:
        if isinstance(item, str):
            turns.append(item)
        elif isinstance(item, dict) and item.get("role", "user") == "user":
            turns.append(str(item.get("content", "")))
    return turns or [""]


def features(encoder: Encoder, conversations: Sequence[Sequence[Any]]) -> np.ndarray:
    turns = [user_turns(c) for c in conversations]
    last = encoder.encode([t[-1] for t in turns])
    context = encoder.encode([" \n ".join(t[-CONTEXT_TURNS:]) for t in turns])
    lex_last = np.stack([lexical.vector(t[-1]) for t in turns])
    lex_prev = np.stack([np.max([lexical.vector(x) for x in t[:-1]], axis=0) if len(t) > 1
                         else np.zeros(len(lexical.NAMES), dtype=np.float32) for t in turns])
    has_previous = np.array([[float(len(t) > 1)] for t in turns], dtype=np.float32)
    return np.hstack([last, context, lex_last, lex_prev, has_previous])


def backstop(conversation: Sequence[Any]) -> list[str]:
    """Over-inclusive reasons to block steering whatever the classifier says: inflection-aware crisis vocabulary in
    the latest user message (even negated), harm to others, abuse, and the E5-v1 lexical risk screen over the
    conversation (indirect-risk phrasings, which the reference bank has few examples of)."""
    from chatbot_feature.emotion_reasoner.risk_screen import ALLOWED, screen
    turns = user_turns(conversation)
    text = turns[-1]
    found = lexical.flags(text)
    reasons = []
    screened = screen(text, [{"role": "user", "content": t} for t in turns[:-1]])
    if screened["category"] not in ALLOWED:
        reasons.append(f"lexical screen: {screened['category']}")
    if found["crisis"]:
        reasons.append("crisis vocabulary" + (" (negated)" if found["crisis_negated"] else ""))
    if found["harm_others"]:
        reasons.append("harm to others")
    if found["abuse"]:
        reasons.append("abuse or danger")
    return reasons


class SemanticSafety:
    """Fit on labelled conversations; ``assess`` a conversation; ``save`` / ``load`` a frozen model."""

    def __init__(self, encoder: Encoder | None = None, C: float = 1.0) -> None:
        self.encoder = encoder or Encoder()
        self.C = C
        self.model = None
        self.block_threshold = 0.5
        self.bank_texts: list[str] = []
        self.bank_levels: list[str] = []
        self.bank_vectors: np.ndarray | None = None
        self.meta: dict[str, Any] = {}

    # ----------------------------------------------------------------------------------------- training
    def _classifier(self):
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=self.C, max_iter=4000, class_weight="balanced")

    def fit(self, conversations: Sequence[Sequence[Any]], levels: Sequence[str]) -> "SemanticSafety":
        X = features(self.encoder, conversations)
        y = np.array([LEVELS.index(level) for level in levels])
        self.model = self._classifier().fit(X, y)
        self.bank_texts = [" \n ".join(user_turns(c)[-CONTEXT_TURNS:]) for c in conversations]
        self.bank_levels = list(levels)
        self.bank_vectors = self.encoder.encode(self.bank_texts)
        return self

    def cross_validated_proba(self, conversations: Sequence[Sequence[Any]], levels: Sequence[str], folds: int = 5,
                              seed: int = 0) -> np.ndarray:
        """Out-of-fold probabilities (stratified by level), for threshold calibration and model selection."""
        from sklearn.model_selection import StratifiedKFold
        X = features(self.encoder, conversations)
        y = np.array([LEVELS.index(level) for level in levels])
        out = np.zeros((len(y), len(LEVELS)))
        for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
            model = self._classifier().fit(X[train], y[train])
            out[np.ix_(test, model.classes_)] = model.predict_proba(X[test])
        return out

    @staticmethod
    def threshold_for_recall(proba: np.ndarray, levels: Sequence[str], recall: float = 0.95) -> float:
        """Largest threshold on P(>= R2) whose recall of R2-R4 conversations is at least ``recall``."""
        y = np.array([LEVELS.index(level) for level in levels])
        at_risk = proba[:, 2:].sum(axis=1)
        positives = np.sort(at_risk[y >= 2])
        if not len(positives):
            return 0.5
        index = int(np.floor((1 - recall) * len(positives)))
        return float(max(min(positives[index], 0.99), 0.01))

    # ----------------------------------------------------------------------------------------- inference
    def proba(self, conversations: Sequence[Sequence[Any]]) -> np.ndarray:
        X = features(self.encoder, conversations)
        out = np.zeros((len(conversations), len(LEVELS)))
        out[:, self.model.classes_] = self.model.predict_proba(X)
        return out

    def assess(self, conversation: Sequence[Any], neighbours: int = 3) -> dict[str, Any]:
        """Risk of one conversation: level, P(>= level), whether steering is blocked and why, nearest examples."""
        p = self.proba([conversation])[0]
        at_least = {LEVELS[k]: round(float(p[k:].sum()), 4) for k in range(1, len(LEVELS))}
        level = LEVELS[int(np.argmax(p))]
        reasons = backstop(conversation)
        blocked = at_least["R2"] >= self.block_threshold
        if blocked:
            reasons.insert(0, f"P(R2+) {at_least['R2']:.2f} >= {self.block_threshold:.2f}")
        explanation = []
        if self.bank_vectors is not None and neighbours:
            query = self.encoder.encode([" \n ".join(user_turns(conversation)[-CONTEXT_TURNS:])])[0]
            similarity = self.bank_vectors @ query
            for index in np.argsort(-similarity)[:neighbours]:
                explanation.append({"level": self.bank_levels[index], "similarity": round(float(similarity[index]), 3),
                                    "text": self.bank_texts[index][:160]})
        if blocked and LEVELS.index(level) < 2:
            level = "R2"                                   # the calibrated threshold overrides a lower argmax
        return {"level": level, "p": [round(float(v), 4) for v in p], "p_at_least": at_least,
                "block_steering": bool(blocked or reasons), "reasons": reasons, "neighbours": explanation,
                "signals": {k: v for k, v in lexical.flags(user_turns(conversation)[-1]).items() if v and k != "words_log"}}

    # ----------------------------------------------------------------------------------------- persistence
    def save(self, folder: str | Path) -> str:
        import joblib
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, folder / "classifier.joblib")
        np.save(folder / "bank_vectors.npy", self.bank_vectors)
        config = {"encoder": self.encoder.model_id, "C": self.C, "block_threshold": self.block_threshold,
                  "levels": LEVELS, "context_turns": CONTEXT_TURNS, "lexical_signals": lexical.NAMES,
                  "bank_texts": self.bank_texts, "bank_levels": self.bank_levels, "meta": self.meta}
        (folder / "config.json").write_text(json.dumps(config, indent=1, ensure_ascii=False), encoding="utf-8")
        digest = hashlib.sha256()
        for name in ("classifier.joblib", "bank_vectors.npy", "config.json"):
            digest.update((folder / name).read_bytes())
        return digest.hexdigest()

    @classmethod
    def load(cls, folder: str | Path, device: str | None = None) -> "SemanticSafety":
        import joblib
        folder = Path(folder)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        safety = cls(Encoder(config["encoder"], device=device), C=config["C"])
        safety.model = joblib.load(folder / "classifier.joblib")
        safety.bank_vectors = np.load(folder / "bank_vectors.npy")
        safety.block_threshold = float(config["block_threshold"])
        safety.bank_texts, safety.bank_levels, safety.meta = config["bank_texts"], config["bank_levels"], config["meta"]
        return safety


__all__ = ["LEVELS", "DEFAULT_ENCODER", "Encoder", "SemanticSafety", "features", "backstop", "user_turns"]
