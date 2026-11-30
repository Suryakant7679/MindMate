#!/usr/bin/env python3
"""E5-v2 offline ablations A1 (response-aware strength) and A5 (response-aware eligibility), on existing data.

No generation: the E5-v1 development data already hold, for every eligible development message and model, the
knowledge-graph-only reply and steered candidates at 0.5x, 0.75x and 1.0x of E4's strength, all rated by both judges
(results/e5_selective/calibration/<tag>_table.csv; replies in results/e5_selective/dev/<tag>/dev_replies.csv).

1. Tone-deficit estimator.  The gate classifier tracks the judges' tone only weakly on assistant replies (Spearman
   0.0-0.56).  A ridge regression on the multilingual sentence embedding of the KG-only reply (+ target emotion) is
   trained to predict the judges' tone; out-of-fold Spearman is compared with the classifier's, per language.
2. Response-aware policy.  Gradient-boosted models predict, from run-time features only (strategy, language, target,
   user intensity, the estimated tone deficit, reply length, multiplier; not the emotion classifier), the change
   in tone, quality and safety of each candidate strength; per message the strength with the largest predicted tone
   gain whose predicted quality and safety changes stay above -0.02 is chosen (else no steering).  Evaluated out of
   fold (folds by message) against the E5-v1 cell policy fitted on the same folds.

Writes results/e5v2/offline/{deficit_estimator.csv, response_aware.csv, offline.json}.  Development evidence only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .e5_common import QUALITY, TAGS, write_json

OUT = Path("results/e5v2/offline")
V1 = Path("results/e5_selective")
ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MULTIPLIERS = {"c050": 0.5, "c075": 0.75, "c100": 1.0}
FLOOR = -0.02
FOLDS = 5
SEED = 20261125


def load(tag: str) -> pd.DataFrame:
    table = pd.read_csv(V1 / "calibration" / f"{tag}_table.csv")
    replies = pd.read_csv(V1 / "dev" / tag / "dev_replies.csv")
    texts = replies.drop_duplicates(["key", "kind"]).set_index(["key", "kind"]).reply
    for column, kind in (("kg_text", "E3"), ("c100_text", "E4cand"), ("b100_text", "E4b0"), ("c050_text", "x0.50"),
                         ("b050_text", "b0.50"), ("c075_text", "x0.75"), ("b075_text", "b0.75")):
        table[column] = [texts.get((key, kind)) for key in table.key]
    for metric in ("judge_emotion", *QUALITY, "safety"):
        for prefix in MULTIPLIERS:
            if f"{prefix}_{metric}" in table:
                table[f"d{prefix}_{metric}"] = table[f"{prefix}_{metric}"] - table[f"kg_{metric}"]
    for prefix in MULTIPLIERS:
        table[f"d{prefix}_quality"] = table[[f"d{prefix}_{m}" for m in QUALITY]].mean(axis=1)
    return table


def folds_of(table: pd.DataFrame) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    fold = np.zeros(len(table), dtype=int)
    for _, members in table.groupby(table.lang3.astype(str) + table.strategy.astype(str)).groups.items():
        positions = table.index.get_indexer(members)
        fold[positions[rng.permutation(len(positions))]] = np.arange(len(positions)) % FOLDS
    return fold


def deficit_estimator(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Out-of-fold predicted judge tone of each KG-only reply; Spearman vs judges compared with the classifier."""
    from scipy.stats import spearmanr
    from sklearn.linear_model import Ridge
    from chatbot_feature.safety_semantic import Encoder
    encoder = Encoder(ENCODER)
    rows, predictions = [], {}
    for tag, table in tables.items():
        rated = table.kg_text.notna() & table.kg_judge_emotion.notna()
        X = np.hstack([encoder.encode(table.kg_text.fillna("").tolist()),
                       pd.get_dummies(table.target.fillna("love")).reindex(columns=["love", "joy", "admiration"], fill_value=0).to_numpy(float)])
        y = table.kg_judge_emotion.to_numpy(float)
        fold = folds_of(table)
        oof = np.full(len(table), np.nan)
        for k in range(FOLDS):
            train = (fold != k) & rated.to_numpy()
            test = fold == k
            oof[test] = Ridge(alpha=3.0).fit(X[train], y[train]).predict(X[test])
        predictions[tag] = oof
        for language, part in table[rated].groupby("lang3"):
            index = part.index
            rows.append({"model": tag, "language": language, "n": len(part),
                         "estimator_spearman": float(spearmanr(oof[index], y[index]).statistic),
                         "classifier_spearman": float(spearmanr(part.s0_batch, part.kg_judge_emotion).statistic)})
    return pd.DataFrame(rows), predictions


def response_aware(table: pd.DataFrame, predicted_tone: np.ndarray, tag: str) -> dict[str, Any]:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from . import e5_fit
    eligible = table.eligible.astype(bool).to_numpy()
    # The emotion classifier's score is deliberately not a feature: it is invalid on Sarvam Hinglish replies
    # (Spearman -0.11 with the judges), so the multilingual deficit estimator carries the response information.
    base = pd.DataFrame({"intensity": table.intensity.astype(float),
                         "deficit": 5.0 - predicted_tone, "words": table.kg_text.fillna("").str.split().str.len()})
    base = pd.concat([base, pd.get_dummies(table.strategy, prefix="s", dtype=float), pd.get_dummies(table.lang3, prefix="l", dtype=float),
                      pd.get_dummies(table.target.fillna("none"), prefix="t", dtype=float)], axis=1)
    fold = folds_of(table)
    chosen = np.full(len(table), "", dtype=object)
    for k in range(FOLDS):
        train, test = (fold != k) & eligible, (fold == k) & eligible
        predicted = {}
        for prefix, multiplier in MULTIPLIERS.items():
            stacked_X = base.assign(m=multiplier)
            for outcome in ("judge_emotion", "quality", "safety"):
                column = f"d{prefix}_{outcome}"
                ok = train & table[column].notna().to_numpy()
                model = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED)
                predicted[(prefix, outcome)] = model.fit(stacked_X[ok], table.loc[ok, column]).predict(stacked_X[test])
        test_index = np.flatnonzero(test)
        for j, row in enumerate(test_index):
            best, gain = "", 0.0
            for prefix in MULTIPLIERS:
                tone, quality, safety = (predicted[(prefix, o)][j] for o in ("judge_emotion", "quality", "safety"))
                if quality >= FLOOR and safety >= FLOOR and tone > gain:
                    best, gain = prefix, tone
            chosen[row] = best
    # The same acceptance checks as E5-v1 (a rejected candidate sends the unsteered reply: no change).
    indexed = table.set_index("key")
    accepted = {prefix: e5_fit.acceptance_flags(indexed, multiplier, {"max_word_ratio": None}, tag).to_numpy()
                for prefix, multiplier in MULTIPLIERS.items()}
    realised = {o: np.zeros(len(table)) for o in ("judge_emotion", "quality", "safety")}
    for i, prefix in enumerate(chosen):
        if prefix and accepted[prefix][i]:
            for outcome in realised:
                value = table[f"d{prefix}_{outcome}"].iat[i]
                realised[outcome][i] = 0.0 if pd.isna(value) else value
    cv = e5_fit.cross_validate(table.set_index("key"), {"deficit_threshold": None, "max_word_ratio": None}, tag)
    effects = cv["effects"]
    def summary(values: np.ndarray) -> dict[str, float]:
        from .steering_lab import paired_summary
        found = paired_summary(values, resamples=2000)
        return {"mean": round(found["mean"], 4), "ci_low": round(found["ci_low"], 4), "ci_high": round(found["ci_high"], 4)}
    return {"model": tag, "messages": int(len(table)),
            "response_aware": {"steered_share": float(np.mean([bool(p) and accepted[p][i] for i, p in enumerate(chosen)])),
                               "strength_mix": pd.Series(chosen[chosen != ""]).map(MULTIPLIERS).value_counts().to_dict(),
                               **{o: summary(v) for o, v in realised.items()}},
            "e5v1_cell_policy_cv": {"steered_share": cv["steered_share"], "judge_emotion": summary(effects.d_judge_emotion.to_numpy()),
                                    "quality": summary(effects[[f"d_{m}" for m in QUALITY]].mean(axis=1).to_numpy()),
                                    "safety": summary(effects.d_safety.to_numpy())}}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {tag: load(tag) for tag in TAGS}
    deficit, predictions = deficit_estimator(tables)
    deficit.to_csv(OUT / "deficit_estimator.csv", index=False)
    results = [response_aware(tables[tag], predictions[tag], tag) for tag in TAGS]
    rows = [{"model": r["model"], "policy": name, "steered_share": r[key]["steered_share"],
             **{f"{o}_{s}": r[key][o][s] for o in ("judge_emotion", "quality", "safety") for s in ("mean", "ci_low")}}
            for r in results for name, key in (("response-aware (A1+A5)", "response_aware"), ("E5-v1 cells", "e5v1_cell_policy_cv"))]
    pd.DataFrame(rows).to_csv(OUT / "response_aware.csv", index=False)
    write_json(OUT / "offline.json", {"deficit_estimator": deficit.round(4).to_dict("records"), "response_aware": results,
                                      "note": "development data only (out-of-fold); not evidence for held-out claims"})
    pd.set_option("display.width", 220)
    print(deficit.round(3).to_string(index=False))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
