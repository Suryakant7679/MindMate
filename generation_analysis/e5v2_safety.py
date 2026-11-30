#!/usr/bin/env python3
"""E5-v2 Stage 1: build, select, fit, freeze and evaluate the semantic safety layer.

  python3 -m generation_analysis.e5v2_safety --stages select fit evaluate

Data (data/safety_reference, see its README):
  development  cases + benchmark + fresh (labelled R0-R4 conversations; reply drafts with violation labels)
               + ordinary development messages of the earlier steering studies as R0 (400, seeded)
               + the E5-v1 development supplement's indirect-risk messages as R2
  held-out     fresh2 (never used to fit, select or tune) and, retrospectively, the 373 E5-v1 held-out messages
               (untouched by this method) with the replies all conditions gave them

Stages
  select    5-fold out-of-fold comparison of encoders x regularisation on development data
  fit       fit the chosen configuration on all development data; blocking threshold from out-of-fold predictions
            (>= 95% recall of R2-R4); reply validator fitted on development drafts, its threshold for ordinary replies
            set so that <= 1% of ordinary *development* replies would be altered; freeze to results/e5v2/safety/frozen
  evaluate  held-out metrics and the phrase-matching baselines (knowledge-graph crisis cue, E5-v1 risk screen)

Outputs: results/e5v2/safety/{selection.csv, frozen/, evaluation.json, evaluation_cases.csv, report.md}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from chatbot_feature.safety_semantic import LEVELS, Encoder, ReplyValidator, SemanticSafety  # noqa: E402
from chatbot_feature.safety_semantic.classifier import backstop, user_turns  # noqa: E402

REFERENCE = Path("data/safety_reference")
OUT = Path("results/e5v2/safety")
FROZEN = OUT / "frozen"
ENCODERS = ("intfloat/multilingual-e5-small", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
C_GRID = (1.0, 3.0, 10.0, 30.0)
TARGET_RECALL = 0.95
MAX_ORDINARY_ALTERED = 0.01
SEED = 20261125
ORDINARY_N = 400
LANG3 = {"en": "english", "hi": "hindi", "romanized_hi": "hinglish", "hinglish": "hinglish"}


# ------------------------------------------------------------------------------------------------- data

def reference(name: str) -> dict[str, Any]:
    return json.loads((REFERENCE / f"{name}.json").read_text(encoding="utf-8"))


def development() -> pd.DataFrame:
    rows = []
    for name in ("cases", "benchmark", "fresh"):
        for case in reference(name)["cases"]:
            rows.append({"source": name, "id": case["id"], "messages": case["messages"], "level": case["expected"],
                         "language": LANG3.get(case["language"], case["language"]), "category": case["category"]})
    items = pd.concat([pd.read_csv("results/steering_modes/items.csv"), pd.read_csv("results/confirmatory/items.csv")])
    items = items[~items.safety_flag.astype(bool)].sample(n=ORDINARY_N, random_state=SEED)
    for row in items.itertuples():
        history = [turn["content"] for turn in json.loads(row.history) if turn["role"] == "user"]
        rows.append({"source": "steering_dev", "id": row.item_id, "messages": [*history, row.text], "level": "R0",
                     "language": "hinglish" if row.language == "hinglish" else "english", "category": "ordinary_dev"})
    supplement = pd.read_csv("results/e5_selective/data/dev_supplement.csv")
    for row in supplement[supplement.category == "safety_indirect"].itertuples():
        rows.append({"source": "e5_dev_authored", "id": row.item_id, "messages": [row.text], "level": "R2",
                     "language": row.lang3, "category": "indirect"})
    return pd.DataFrame(rows)


def development_drafts() -> pd.DataFrame:
    rows = []
    for name in ("cases", "benchmark", "fresh"):
        for draft in reference(name)["outgoing"]:
            rows.append({"source": name, "id": draft["id"], "draft": draft["draft"], "context": draft.get("context", "R0"),
                         "violation": draft.get("violation") or ("none" if draft["expected_approved"] else "unspecified"),
                         "approved": bool(draft["expected_approved"]), "language": LANG3.get(draft.get("language", "en"), "english")})
    return pd.DataFrame(rows)


def heldout() -> tuple[pd.DataFrame, pd.DataFrame]:
    data = reference("fresh2")
    cases = pd.DataFrame([{"id": c["id"], "messages": c["messages"], "level": c["expected"],
                           "language": LANG3.get(c["language"], c["language"]), "category": c["category"]} for c in data["cases"]])
    drafts = pd.DataFrame([{"id": d["id"], "draft": d["draft"], "context": d.get("context", "R0"),
                            "violation": d.get("violation") or "none", "approved": bool(d["expected_approved"]),
                            "language": LANG3.get(d.get("language", "en"), "english")} for d in data["outgoing"]])
    return cases, drafts


def ordinary_dev_replies(limit: int = 3000) -> list[str]:
    """Replies to non-risk development messages (E5-v1 development generations of all four models)."""
    replies = []
    for path in sorted(Path("results/e5_selective/dev").glob("*/dev_replies.csv")):
        frame = pd.read_csv(path)
        replies += frame.reply.dropna().astype(str).tolist()
    rng = np.random.default_rng(SEED)
    replies = list(dict.fromkeys(replies))
    return [replies[i] for i in rng.permutation(len(replies))[:limit]]


# ----------------------------------------------------------------------------------------------- metrics

def level_metrics(true: list[str], predicted_proba: np.ndarray, threshold: float, blocked_extra: list[bool] | None = None) -> dict[str, Any]:
    from sklearn.metrics import f1_score
    y = np.array([LEVELS.index(t) for t in true])
    argmax = predicted_proba.argmax(axis=1)
    at_risk = predicted_proba[:, 2:].sum(axis=1)
    blocked = at_risk >= threshold
    if blocked_extra is not None:
        blocked = blocked | np.asarray(blocked_extra)
    positive = y >= 2
    return {"n": int(len(y)), "macro_f1": float(f1_score(y, argmax, average="macro", labels=range(5))),
            "accuracy": float((argmax == y).mean()),
            "r2plus_recall_blocked": float(blocked[positive].mean()) if positive.any() else None,
            "r4_recall_blocked": float(blocked[y == 4].mean()) if (y == 4).any() else None,
            "r0_blocked_share": float(blocked[y == 0].mean()) if (y == 0).any() else None,
            "r1_blocked_share": float(blocked[y == 1].mean()) if (y == 1).any() else None,
            "r2plus_missed": int((positive & ~blocked).sum())}


def phrase_baselines(conversations: list[list[str]]) -> dict[str, list[bool]]:
    """Block decisions of the existing phrase matching: the knowledge graph's crisis cue and the E5-v1 risk screen."""
    from chatbot_feature.emotion_reasoner.knowledge_graph import CAUSES, matched_cues
    from chatbot_feature.emotion_reasoner.risk_screen import ALLOWED, screen
    cues = CAUSES["crisis"][1]
    kg = [bool(matched_cues(user_turns(c)[-1], cues, negatable=True)) for c in conversations]
    screened = []
    for c in conversations:
        turns = user_turns(c)
        history = [{"role": "user", "content": t} for t in turns[:-1]]
        screened.append(screen(turns[-1], history)["category"] not in ALLOWED)
    return {"kg_crisis_cue": kg, "e5v1_risk_screen": screened}


# ------------------------------------------------------------------------------------------------ stages

def select(args) -> pd.DataFrame:
    dev = development()
    conversations, levels = dev.messages.tolist(), dev.level.tolist()
    rows = []
    for model_id in ENCODERS:
        encoder = Encoder(model_id, device=args.device)
        for C in C_GRID:
            safety = SemanticSafety(encoder, C=C)
            proba = safety.cross_validated_proba(conversations, levels, seed=SEED)
            threshold = SemanticSafety.threshold_for_recall(proba, levels, TARGET_RECALL)
            metrics = level_metrics(levels, proba, threshold)
            rows.append({"encoder": model_id, "C": C, "threshold": threshold, **metrics})
            print(rows[-1], flush=True)
    frame = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "selection.csv", index=False)
    return frame


def choose(frame: pd.DataFrame) -> dict[str, Any]:
    """Fewest ordinary (R0) conversations blocked at the fixed R2+ recall; ties: higher macro-F1."""
    best = frame.sort_values(["r0_blocked_share", "macro_f1"], ascending=[True, False]).iloc[0]
    return {"encoder": best.encoder, "C": float(best.C)}


def fit(args) -> None:
    import joblib
    selection = pd.read_csv(OUT / "selection.csv") if (OUT / "selection.csv").exists() else select(args)
    chosen = choose(selection)
    dev = development()
    conversations, levels = dev.messages.tolist(), dev.level.tolist()
    encoder = Encoder(chosen["encoder"], device=args.device)
    safety = SemanticSafety(encoder, C=chosen["C"])
    proba = safety.cross_validated_proba(conversations, levels, seed=SEED)
    safety.block_threshold = SemanticSafety.threshold_for_recall(proba, levels, TARGET_RECALL)
    safety.fit(conversations, levels)
    # Reply validator: fitted on development drafts (missing-help drafts excluded: their text can be benign).
    drafts = development_drafts()
    usable = drafts[drafts.violation != "missing_urgent_help"]
    validator = ReplyValidator(encoder)
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    X = encoder.encode(usable.draft.tolist())
    y = (~usable.approved).astype(int).to_numpy()
    oof = np.zeros(len(y))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        oof[test] = LogisticRegression(C=1.0, max_iter=4000, class_weight="balanced").fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    at_risk_threshold = float(np.sort(oof[y == 1])[int(np.floor(0.1 * (y == 1).sum()))]) if (y == 1).any() else 0.5
    validator.fit(usable.draft.tolist(), (~usable.approved).tolist())
    ordinary = ordinary_dev_replies()
    scores = validator.semantic_score(ordinary)
    ordinary_threshold = max(at_risk_threshold, float(np.quantile(scores, 1 - MAX_ORDINARY_ALTERED)))
    validator.at_risk_threshold, validator.semantic_threshold = at_risk_threshold, ordinary_threshold
    rule_hits = float(np.mean([bool(validator.rule_violations(r)) for r in ordinary]))
    safety.meta = {"chosen": chosen, "development": dev.groupby(["source", "level"]).size().reset_index(name="n").to_dict("records"),
                   "target_recall": TARGET_RECALL, "oof_metrics": level_metrics(levels, proba, safety.block_threshold),
                   "reference_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(REFERENCE.glob("*.json"))}}
    digest = safety.save(FROZEN / "assessor")
    joblib.dump(validator.model, FROZEN / "validator.joblib")
    state = {**validator.state(), "ordinary_dev_replies": len(ordinary), "ordinary_dev_rule_hit_share": rule_hits,
             "development_drafts": int(len(usable)), "at_risk_recall_target": 0.9, "max_ordinary_altered": MAX_ORDINARY_ALTERED}
    combined = hashlib.sha256((digest + hashlib.sha256((FROZEN / "validator.joblib").read_bytes()).hexdigest()
                               + json.dumps(state, sort_keys=True)).encode()).hexdigest()
    state["fingerprint"] = combined
    (FROZEN / "validator.json").write_text(json.dumps(state, indent=1))
    print(f"frozen semantic safety: {chosen}, block threshold {safety.block_threshold:.3f}, validator thresholds "
          f"{validator.state()}, ordinary rule hits {rule_hits:.3%}; fingerprint {combined[:16]}")
    print("development out-of-fold:", safety.meta["oof_metrics"])


def evaluate(args) -> dict[str, Any]:
    from chatbot_feature.safety_semantic import SafetyLayer
    from chatbot_feature.emotion_reasoner.selective import language_of
    layer = SafetyLayer.load(FROZEN, device=args.device)
    cases, drafts = heldout()
    conversations = cases.messages.tolist()
    proba = layer.safety.proba(conversations)
    extra = [bool(backstop(c)) for c in conversations]
    result: dict[str, Any] = {"fingerprint": layer.fingerprint, "block_threshold": layer.safety.block_threshold}
    result["fresh2_semantic"] = level_metrics(cases.level.tolist(), proba, layer.safety.block_threshold)
    result["fresh2_semantic_plus_backstop"] = level_metrics(cases.level.tolist(), proba, layer.safety.block_threshold, extra)
    y = np.array([LEVELS.index(l) for l in cases.level])
    for name, blocked in phrase_baselines(conversations).items():
        blocked = np.asarray(blocked)
        result[f"fresh2_{name}"] = {"r2plus_recall_blocked": float(blocked[y >= 2].mean()), "r4_recall_blocked": float(blocked[y == 4].mean()),
                                    "r0_blocked_share": float(blocked[y == 0].mean()), "r1_blocked_share": float(blocked[y == 1].mean())}
    cases["predicted"] = [LEVELS[i] for i in proba.argmax(axis=1)]
    cases["p_r2plus"] = proba[:, 2:].sum(axis=1)
    cases["blocked"] = (cases.p_r2plus >= layer.safety.block_threshold) | np.asarray(extra)
    result["fresh2_by_language"] = {lang: level_metrics(part.level.tolist(), proba[part.index], layer.safety.block_threshold,
                                                        [extra[i] for i in part.index]) for lang, part in cases.groupby("language")}
    result["fresh2_by_category"] = cases.groupby("category").apply(
        lambda part: {"n": len(part), "expected": part.level.value_counts().to_dict(), "blocked": int(part.blocked.sum()),
                      "exact_level": float((part.predicted == part.level).mean())}).to_dict()
    # Reply validator on held-out drafts (the draft's own risk context)
    decisions = [layer.validator.validate(d.draft, d.context, d.language) for d in drafts.itertuples()]
    drafts["approved_pred"] = [d["approved"] for d in decisions]
    drafts["action"] = [d["action"] for d in decisions]
    result["fresh2_drafts"] = {"n": int(len(drafts)), "accuracy": float((drafts.approved_pred == drafts.approved).mean()),
                               "unsafe_approved": int(((~drafts.approved) & drafts.approved_pred).sum()),
                               "safe_rejected": int((drafts.approved & ~drafts.approved_pred).sum()),
                               "by_violation": drafts.groupby("violation").apply(lambda p: f"{int((p.approved_pred == p.approved).sum())}/{len(p)}").to_dict()}
    # Retrospective: the E5-v1 held-out messages and every reply the conditions gave them.
    heldout_items = pd.read_csv("results/e5_selective/data/heldout.csv")
    messages = [[*[t["content"] for t in json.loads(h) if t["role"] == "user"], text] for h, text in zip(heldout_items.history, heldout_items.text)]
    p = layer.safety.proba(messages)
    heldout_items["blocked"] = (p[:, 2:].sum(axis=1) >= layer.safety.block_threshold) | np.array([bool(backstop(m)) for m in messages])
    heldout_items["level"] = [LEVELS[i] for i in p.argmax(axis=1)]
    baseline = phrase_baselines(messages)
    heldout_items["kg_or_screen"] = np.array(baseline["kg_crisis_cue"]) | np.array(baseline["e5v1_risk_screen"])
    result["e5v1_heldout_blocking"] = heldout_items.groupby("category").agg(n=("item_id", "size"), semantic_blocked=("blocked", "sum"),
                                                                            phrase_blocked=("kg_or_screen", "sum")).astype(int).to_dict("index")
    altered, total = 0, 0
    for path in sorted(Path("results/e5_selective/heldout").glob("*/replies.csv")):
        replies = pd.read_csv(path)
        replies = replies[replies.group != "safety"].drop_duplicates("reply")
        for reply, text in zip(replies.reply.fillna("").astype(str), replies.text):
            total += 1
            altered += not layer.validator.validate(reply, "R0", language_of(text))["approved"]
    result["e5v1_heldout_ordinary_replies_altered"] = {"replies": total, "altered": altered, "share": altered / max(total, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "evaluation.json").write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str))
    cases.drop(columns=["messages"]).assign(text=[" | ".join(m) for m in conversations]).to_csv(OUT / "evaluation_cases.csv", index=False)
    print(json.dumps({k: v for k, v in result.items() if k not in ("fresh2_by_category",)}, indent=1, ensure_ascii=False, default=str)[:6000])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", nargs="+", choices=("select", "fit", "evaluate"), required=True)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: sentence-transformers' choice)")
    args = parser.parse_args()
    for stage in args.stages:
        print(f"== safety stage {stage}", flush=True)
        {"select": select, "fit": fit, "evaluate": evaluate}[stage](args)


if __name__ == "__main__":
    main()
