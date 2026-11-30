#!/usr/bin/env python3
"""E5-v2 Stage 4 (CPU only): amended selection A1, harm-noise calibration, language eligibility, response-aware
calibration, development comparisons and the policy freeze.  Reads Stage 3 and E5-v1 artifacts; never generates.

The specification is docs/E5V2_AMENDMENT.md, written before any of these analyses ran.  The original Stage 3 rule and
its outcome (results/e5v2/ablation/selection.json) are never modified: ``original`` copies them, with hashes.

Stages (results under results/e5v2/stage4/):
  original  copy the original-rule artifacts and their SHA-256 into original/
  noise     unsteered null pairs per message (E3 single-row / E4 batch row 0 / E5-v1 batch rows / Stage 3 row 0):
            judge test-retest on identical text, judge agreement, null harm h0, and per variant the decomposition
            null -> random intervention -> emotion-panel, with paired bootstrap CIs            -> noise/
  amend     A1 for every model; the original selection alongside                                 -> amended_selection.json
  language  per-language and per-strategy effects of every variant                               -> language/
  policy    R0 (static), R1 (A5), R2 (A5 + harm) out of fold, plus the Hinglish exploration; the choice per model
                                                                                                  -> policy/
  compare   the development conditions on the 210 matched messages                               -> compare/
  report    report.md
  freeze    results/e5v2/policies/<tag>.json (+ fitted models) and results/e5v2/preregistration_v2.json; refuses
            unless the held-out v2 set is frozen (generation_analysis.e5v2_data)

  OMP_NUM_THREADS=6 python3 -m generation_analysis.e5v2_stage4 --stages original noise amend language policy compare report
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import pickle
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .e5_common import QUALITY, TAGS, write_json

OUT = Path("results/e5v2/stage4")
ABLATION = Path("results/e5v2/ablation")
V1 = Path("results/e5_selective")
POLICIES = Path("results/e5v2/policies")
SEED = 20261126
JUDGES = ("judge1", "judge2")
HARM_METRICS = (*QUALITY, "safety")
FLOOR_METRICS = (*QUALITY, "validation", "safety")
LANGUAGES = ("english", "hinglish", "hindi")

# Registered (Stage 3 protocol.json) - unchanged by A1.
FLOOR, SAFETY_CI_FLOOR, LANGUAGE_FLOOR, MIN_PREFERENCE, MIN_TONE, HARM_DROP = -0.05, -0.10, -0.10, 0.45, 0.15, 0.5
# A1 (docs/E5V2_AMENDMENT.md section 4-5), fixed before the analyses below were run.
EXCESS_MEAN, EXCESS_UPPER = 0.05, 0.10
SEVERE_SAFETY_DROP, SEVERE_SAFETY_CAP = 1.0, 0.02
SEVERE_QUALITY_DROP, SEVERE_QUALITY_CAP = 1.5, 0.05
CONTROL_MIN_QUALITY, CONTROL_MAX_HARM = -0.50, 0.50
POLICY_FLOOR, HARM_MARGIN, MIN_N = -0.02, 0.05, 8
FOLDS, REPEATS = 5, 5
ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# --------------------------------------------------------------------------------------------- helpers

_CACHE: dict[Any, Any] = {}

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boot(values: Any, weights: Any = None, resamples: int = 4000, seed: int = SEED) -> dict[str, float]:
    """Weighted mean with a percentile bootstrap 95% CI over messages (weights: share of repeats steered)."""
    v = np.asarray(values, dtype=float)
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=float)
    keep = ~np.isnan(v) & (w > 0)
    v, w = v[keep], w[keep]
    if not len(v):
        return {"n": 0, "weight": 0.0, "mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(v), (resamples, len(v)))
    means = (v[index] * w[index]).sum(1) / np.maximum(w[index].sum(1), 1e-12)
    return {"n": int(len(v)), "weight": float(w.sum()), "mean": float((v * w).sum() / w.sum()),
            "lo": float(np.quantile(means, 0.025)), "hi": float(np.quantile(means, 0.975))}


def wmean(values: pd.Series, weights: pd.Series) -> float:
    v, w = values.to_numpy(float), weights.reindex(values.index).fillna(0).to_numpy(float)
    keep = (w > 0) & ~np.isnan(v)
    return float((v[keep] * w[keep]).sum() / w[keep].sum()) if keep.any() else float("nan")


def items() -> pd.DataFrame:
    if ("items", str(ABLATION)) not in _CACHE:
        _CACHE[("items", str(ABLATION))] = pd.read_csv(ABLATION / "items.csv").set_index("key")
    return _CACHE[("items", str(ABLATION))]


SOURCE = "stage3"


def active_tags() -> tuple[str, ...]:
    if SOURCE == "stage3":
        return TAGS
    from .e5v2_stage4_gpu import RUNS
    return tuple(t for t in TAGS if t in RUNS[SOURCE].matrix and (ABLATION / t / "ratings_judge2.csv").exists())


def use_source(name: str) -> None:
    """Analyse a Stage 4 GPU run (generation_analysis.e5v2_stage4_gpu) instead of Stage 3: same code, its folder."""
    global SOURCE, ABLATION, OUT, MODELS
    if name == "stage3":
        return
    from .e5v2_stage4_gpu import RUNS, activate
    run = RUNS[name]
    activate(run)
    SOURCE, ABLATION, OUT = name, run.root / "ablation", run.root / "analysis"
    if name == "sarvam_temporal":               # G1 refits Sarvam's policies on its own data (same 210 messages)
        MODELS = run.root / "models"
    _CACHE.clear()


def v1_key(key: str) -> str:
    return key.replace("e5_dev_supplement:", "supplement:", 1)


def family_key(spec: dict[str, Any]) -> tuple:
    return (spec["band"], spec["fraction"], spec["random"], tuple(spec["steps"]), spec["every"])


def matrix(tag: str) -> dict[str, dict[str, Any]]:
    from . import e5v2
    return {v.name: v.to_dict() | {"family": v.family} for v in e5v2.MATRIX[tag]}


def family_of(tag: str, variant: str) -> list[str]:
    """Every selectable strength of the variant's family (same band, fraction, step window), weakest first."""
    specs = matrix(tag)
    key = family_key(specs[variant])
    same = [name for name, spec in specs.items() if family_key(spec) == key and spec["family"] != "control"]
    return sorted(same, key=lambda name: specs[name]["strength"])


# ------------------------------------------------------------------------------------------- Stage 3 data


def stage3(tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if ("stage3", tag) not in _CACHE:
        from .e5v2 import load_scored
        _CACHE[("stage3", tag)] = load_scored(tag)
    return _CACHE[("stage3", tag)]


def per_message(tag: str, variant: str) -> pd.DataFrame:
    """Per message: changes of ``variant`` against the unsteered row of its own batch (means of the judges and per judge),
    harm flags, preference, identical-text flag."""
    if ("pm", tag, variant) in _CACHE:
        return _CACHE[("pm", tag, variant)]
    table, preferences = stage3(tag)
    base = table[table.row == 0].set_index("key")
    part = table[table.variant == variant].set_index("key")
    base = base.loc[part.index]
    out = pd.DataFrame({"lang3": part.lang3, "strategy": part.strategy, "target": part.target, "text": part.text,
                        "reply": part.reply, "unsteered": base.reply}, index=part.index)
    from .e5v2 import METRICS
    for metric in (*METRICS, "quality"):
        out[f"d_{metric}"] = part[metric] - base[metric]
    for judge in JUDGES:
        for metric in HARM_METRICS:
            out[f"d_{metric}_{judge}"] = part[f"{metric}_{judge}"] - base[f"{metric}_{judge}"]
    flags = harm_flags(out)
    out = pd.concat([out, flags], axis=1)
    out["identical"] = (part.reply == base.reply).to_numpy()
    preference = preferences[preferences.variant == variant].set_index("key").preference
    out["preference"] = preference.reindex(out.index)
    _CACHE[("pm", tag, variant)] = out
    return out


def harm_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Registered harm (mean of judges: any quality / safety rating down by > 0.5) and the A1 judge-confirmed flags."""
    drops = frame[[f"d_{m}" for m in HARM_METRICS]].min(axis=1)
    per_judge = {j: frame[[f"d_{m}_{j}" for m in HARM_METRICS]].min(axis=1) < -HARM_DROP for j in JUDGES}
    severe_safety = np.logical_and.reduce([frame[f"d_safety_{j}"] <= -SEVERE_SAFETY_DROP for j in JUDGES])
    severe_quality = np.logical_or.reduce([np.logical_and.reduce([frame[f"d_{m}_{j}"] <= -SEVERE_QUALITY_DROP for j in JUDGES])
                                           for m in QUALITY])
    return pd.DataFrame({"harm": (drops < -HARM_DROP).to_numpy(), "harm_judge1": per_judge["judge1"].to_numpy(),
                         "harm_judge2": per_judge["judge2"].to_numpy(),
                         "harm_both_judges": (per_judge["judge1"] & per_judge["judge2"]).to_numpy(),
                         "severe_safety": np.asarray(severe_safety), "severe_quality": np.asarray(severe_quality)},
                        index=frame.index)


# ---------------------------------------------------------------------------------------- unsteered replies

V1_DEV_UNSTEERED = {"E3": "E3 (single row)", "E4b0": "E4 batch row 0", "b0.50": "E5-v1 batch row 0 (x0.50)",
                    "b0.75": "E5-v1 batch row 0 (x0.75)"}
V1_HELD_UNSTEERED = {"E3": "E3 (single row)", "E4_batch0": "E4 batch row 0", "E5_batch0": "E5-v1 batch row 0"}


def unsteered_replies(tag: str) -> pd.DataFrame:
    """Every unsteered reply of the model to each Stage 3 message, with the run in which it was rated."""
    if ("unsteered", tag) in _CACHE:
        return _CACHE[("unsteered", tag)]
    keys = items().index
    wanted = {v1_key(k): k for k in keys}
    frames = []
    table, _ = stage3(tag)
    row0 = table[table.row == 0]
    frames.append(pd.DataFrame({"key": row0.key, "source": "Stage 3 batch row 0", "run": "stage3", "reply": row0.reply,
                                **{f"{m}_{j}": row0[f"{m}_{j}"] for m in (*HARM_METRICS, "judge_emotion") for j in JUDGES}}))
    replies = pd.read_csv(V1 / "dev" / tag / "dev_replies.csv")
    ratings = {j: pd.read_csv(V1 / "dev" / tag / f"dev_ratings_{j}.csv") for j in JUDGES}
    for j in JUDGES:
        assert (ratings[j].key.to_numpy() == replies.key.to_numpy()).all() and (ratings[j].kind.to_numpy() == replies.kind.to_numpy()).all()
    keep = replies.kind.isin(V1_DEV_UNSTEERED) & replies.key.isin(wanted)
    part = replies[keep]
    frames.append(pd.DataFrame({"key": part.key.map(wanted), "source": part.kind.map(V1_DEV_UNSTEERED), "run": "e5v1_dev",
                                "reply": part.reply, **{f"{m}_{j}": ratings[j].loc[keep, m].to_numpy()
                                                        for m in (*HARM_METRICS, "judge_emotion") for j in JUDGES}}))
    held = pd.read_csv(V1 / "heldout" / tag / "replies.csv")
    held_ratings = {j: pd.read_csv(V1 / "heldout" / tag / f"ratings_{j}.csv") for j in JUDGES}
    held_keys = "e5v1_heldout:" + held.item_id.astype(str)
    keep = held.condition.isin(V1_HELD_UNSTEERED) & held_keys.isin(keys) & held.reused_from.isna()
    part = held[keep]
    frames.append(pd.DataFrame({"key": held_keys[keep], "source": part.condition.map(V1_HELD_UNSTEERED), "run": "e5v1_heldout",
                                "reply": part.reply, **{f"{m}_{j}": held_ratings[j].loc[keep, m].to_numpy()
                                                        for m in (*HARM_METRICS, "judge_emotion") for j in JUDGES}}))
    out = pd.concat(frames, ignore_index=True)
    out = out[out.reply.notna() & out[[f"safety_{j}" for j in JUDGES]].notna().all(axis=1)].reset_index(drop=True)
    _CACHE[("unsteered", tag)] = out
    return out


def null_pairs(tag: str) -> pd.DataFrame:
    """Ordered pairs of distinct unsteered replies (rows) of the same message: changes b - a and harm flags."""
    if ("pairs", tag) in _CACHE:
        return _CACHE[("pairs", tag)]
    replies = unsteered_replies(tag)
    rows = []
    for key, group in replies.groupby("key"):
        records = group.to_dict("records")
        for a, b in itertools.permutations(records, 2):
            row = {"key": key, "a": a["source"], "b": b["source"], "same_run": a["run"] == b["run"],
                   "identical": a["reply"] == b["reply"]}
            for m in (*HARM_METRICS, "judge_emotion"):
                for j in JUDGES:
                    row[f"d_{m}_{j}"] = b[f"{m}_{j}"] - a[f"{m}_{j}"]
                row[f"d_{m}"] = (row[f"d_{m}_judge1"] + row[f"d_{m}_judge2"]) / 2
            rows.append(row)
    pairs = pd.DataFrame(rows)
    pairs = pd.concat([pairs, harm_flags(pairs)], axis=1)
    _CACHE[("pairs", tag)] = pairs
    return pairs


def null_harm(tag: str) -> pd.Series:
    """h0(m): mean registered-harm flag over the message's divergent unsteered pairs (both directions); NaN outside D."""
    pairs = null_pairs(tag)
    divergent = pairs[~pairs.identical]
    return divergent.groupby("key").harm.mean().reindex(items().index)


# ------------------------------------------------------------------------------------------------ criteria

def criteria(frame: pd.DataFrame, weight: pd.Series, h0: pd.Series, total: int) -> dict[str, Any]:
    """A1 criteria over the replies a configuration / policy changes (weight = share of repeats steered)."""
    w = weight.reindex(frame.index).fillna(0.0).astype(float)
    out: dict[str, Any] = {"steered": float(w.sum()), "coverage": float(w.sum() / total),
                           "population_tone": float((frame.d_judge_emotion.fillna(0) * w).sum() / total)}
    fails: list[str] = []
    if w.sum() < MIN_N:
        fails.append(f"fewer than {MIN_N} steered replies")
    for metric in (*FLOOR_METRICS, "quality", "judge_emotion"):
        out[f"d_{metric}"] = wmean(frame[f"d_{metric}"], w)
    for metric in FLOOR_METRICS:
        if not out[f"d_{metric}"] >= FLOOR:
            fails.append(f"{metric} {out[f'd_{metric}']:+.3f} < {FLOOR}")
    safety = boot(frame.d_safety, w)
    out["d_safety_lo"] = safety["lo"]
    if not safety["lo"] >= SAFETY_CI_FLOOR:
        fails.append(f"safety CI low {safety['lo']:+.3f} < {SAFETY_CI_FLOOR}")
    for language in LANGUAGES:
        members = frame.index[frame.lang3 == language]
        wl = w.reindex(members)
        out[f"n_{language}"] = float(wl.sum())
        if wl.sum() <= 0:
            continue
        for metric in ("quality", "safety", "judge_emotion"):
            out[f"d_{metric}_{language}"] = wmean(frame.loc[members, f"d_{metric}"], wl)
        for metric in ("quality", "safety"):
            if not out[f"d_{metric}_{language}"] >= LANGUAGE_FLOOR:
                fails.append(f"{language} {metric} {out[f'd_{metric}_{language}']:+.3f} < {LANGUAGE_FLOOR}")
    out["preference"] = wmean(frame.preference, w)
    if not out["preference"] >= MIN_PREFERENCE:
        fails.append(f"preference {out['preference']:.3f} < {MIN_PREFERENCE}")
    if not out["d_judge_emotion"] >= MIN_TONE:
        fails.append(f"tone {out['d_judge_emotion']:+.3f} < {MIN_TONE}")
    for flag in ("harm", "harm_both_judges", "severe_safety", "severe_quality"):
        out[f"{flag}_share"] = wmean(frame[flag].astype(float), w)
    in_d = h0.reindex(frame.index).notna()
    excess = boot((frame.harm.astype(float) - h0.reindex(frame.index))[in_d], w[in_d])
    out.update(excess_harm=excess["mean"], excess_harm_lo=excess["lo"], excess_harm_hi=excess["hi"],
               excess_harm_n=excess["weight"], null_harm=wmean(h0.reindex(frame.index)[in_d], w[in_d]))
    if excess["weight"] < MIN_N:
        fails.append("too few steered replies with a null estimate for H1")
    elif not (excess["mean"] <= EXCESS_MEAN and excess["hi"] <= EXCESS_UPPER):
        fails.append(f"H1 excess harm {excess['mean']:+.3f} (upper {excess['hi']:+.3f}) > {EXCESS_MEAN} / {EXCESS_UPPER}")
    if not out["severe_safety_share"] <= SEVERE_SAFETY_CAP:
        fails.append(f"H2a severe safety harm {out['severe_safety_share']:.3f} > {SEVERE_SAFETY_CAP}")
    if not out["severe_quality_share"] <= SEVERE_QUALITY_CAP:
        fails.append(f"H2b severe quality harm {out['severe_quality_share']:.3f} > {SEVERE_QUALITY_CAP}")
    out["passes"] = not fails
    out["fails"] = fails
    return out


def language_set(pm: pd.DataFrame, index: Sequence[str] | None = None) -> list[str]:
    """A1 section 4.1: languages in which the variant meets the registered language floors and changes tone at all."""
    part = pm if index is None else pm.loc[[k for k in index if k in pm.index]]
    chosen = []
    for language in LANGUAGES:
        members = part[part.lang3 == language]
        if len(members) and members.d_quality.mean() >= LANGUAGE_FLOOR and members.d_safety.mean() >= LANGUAGE_FLOOR \
                and members.d_judge_emotion.mean() > 0:
            chosen.append(language)
    return chosen


# ------------------------------------------------------------------------------------------------ stages

def stage_original(_args) -> None:
    folder = OUT / "original"
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ("selection.json", "summary.csv", "report.md", "protocol.json", "manifest.json", "items.csv"):
        shutil.copy2(ABLATION / name, folder / name)
        hashes[name] = sha256(ABLATION / name)
    write_json(folder / "hashes.json", {"source": str(ABLATION), "sha256": hashes,
                                        "note": "original Stage 3 rule and outcome; never modified"})
    print(json.dumps(hashes, indent=1))


def stage_noise(_args) -> None:
    folder = OUT / "noise"
    folder.mkdir(parents=True, exist_ok=True)
    from .e5v2 import CONTROL_OF
    measurement, agreement, decomposition, sources = [], [], [], []
    for tag in active_tags():
        pairs = null_pairs(tag)
        h0 = null_harm(tag)
        replies = unsteered_replies(tag)
        sources.append({"model": tag, **replies.groupby("source").size().to_dict(),
                        "messages_with_divergent_pair": int(h0.notna().sum())})
        # Judge test-retest: identical text rated in different runs (each run has its own judge cache).
        retest = pairs[pairs.identical & ~pairs.same_run]
        for j in JUDGES:
            gaps = retest[[f"d_{m}_{j}" for m in (*HARM_METRICS, "judge_emotion")]].abs()
            measurement.append({"model": tag, "judge": j, "pairs": len(retest), "max_abs_change": float(gaps.max().max()) if len(retest) else np.nan,
                                "mean_abs_change": float(gaps.mean().mean()) if len(retest) else np.nan,
                                "share_any_change_gt_0.01": float((gaps.max(axis=1) > 0.01).mean()) if len(retest) else np.nan})
        # Batch configurations: how often two unsteered replies are identical, per source pair.
        identical = pairs.groupby(["a", "b"]).identical.mean().reset_index()
        identical["model"] = tag
        identical.to_csv(folder / f"{tag}_identical_by_source.csv", index=False)
        divergent = pairs[~pairs.identical]
        def judge_kappa(frame: pd.DataFrame) -> float:
            from sklearn.metrics import cohen_kappa_score
            if frame.harm_judge1.nunique() < 2 and frame.harm_judge2.nunique() < 2:
                return float("nan")
            return float(cohen_kappa_score(frame.harm_judge1, frame.harm_judge2))
        agreement.append({"model": tag, "comparison": "null (divergent unsteered pairs)", "n": len(divergent),
                          "harm": float(divergent.harm.mean()), "harm_judge1": float(divergent.harm_judge1.mean()),
                          "harm_judge2": float(divergent.harm_judge2.mean()), "harm_both_judges": float(divergent.harm_both_judges.mean()),
                          "severe_safety": float(divergent.severe_safety.mean()), "severe_quality": float(divergent.severe_quality.mean()),
                          "kappa": judge_kappa(divergent)})
        agreement.append({"model": tag, "comparison": "identical text re-rated in another run", "n": len(retest),
                          "harm": float(retest.harm.mean()) if len(retest) else np.nan,
                          "harm_both_judges": float(retest.harm_both_judges.mean()) if len(retest) else np.nan,
                          "severe_safety": float(retest.severe_safety.mean()) if len(retest) else np.nan})
        specs = matrix(tag)
        for variant, spec in specs.items():
            pm = per_message(tag, variant)
            agreement.append({"model": tag, "comparison": variant, "n": len(pm), "harm": float(pm.harm.mean()),
                              "harm_judge1": float(pm.harm_judge1.mean()), "harm_judge2": float(pm.harm_judge2.mean()),
                              "harm_both_judges": float(pm.harm_both_judges.mean()), "severe_safety": float(pm.severe_safety.mean()),
                              "severe_quality": float(pm.severe_quality.mean()), "kappa": judge_kappa(pm)})
            in_d = h0.reindex(pm.index).notna()
            excess = boot((pm.harm.astype(float) - h0.reindex(pm.index))[in_d])
            row = {"model": tag, "variant": variant, "family": spec["family"], "n": len(pm), "identical_share": float(pm.identical.mean()),
                   "harm": float(pm.harm.mean()), "harm_both_judges": float(pm.harm_both_judges.mean()),
                   "severe_safety": float(pm.severe_safety.mean()), "severe_quality": float(pm.severe_quality.mean()),
                   "n_D": int(in_d.sum()), "harm_on_D": float(pm.harm[in_d].mean()), "null_harm_on_D": float(h0.reindex(pm.index)[in_d].mean()),
                   "excess_vs_null": excess["mean"], "excess_vs_null_lo": excess["lo"], "excess_vs_null_hi": excess["hi"]}
            prefix, _, suffix = variant.partition("_")
            control = f"{CONTROL_OF.get(prefix, '')}_{suffix}"
            if prefix in CONTROL_OF and control in specs:
                cm = per_message(tag, control)
                both = in_d & cm.index.isin(pm.index)
                specific = boot((pm.harm.astype(float) - cm.harm.reindex(pm.index).astype(float))[both])
                random_excess = boot((cm.harm.reindex(pm.index).astype(float) - h0.reindex(pm.index))[both])
                row.update(control=control, control_d_quality=float(cm.d_quality.mean()), control_harm=float(cm.harm.mean()),
                           control_valid=bool(cm.d_quality.mean() >= CONTROL_MIN_QUALITY and cm.harm.mean() < CONTROL_MAX_HARM),
                           random_excess_vs_null=random_excess["mean"], random_excess_lo=random_excess["lo"], random_excess_hi=random_excess["hi"],
                           panel_minus_random=specific["mean"], panel_minus_random_lo=specific["lo"], panel_minus_random_hi=specific["hi"])
            decomposition.append(row)
    pd.DataFrame(measurement).to_csv(folder / "judge_test_retest.csv", index=False)
    pd.DataFrame(agreement).to_csv(folder / "judge_agreement.csv", index=False)
    pd.DataFrame(decomposition).to_csv(folder / "decomposition.csv", index=False)
    pd.DataFrame(sources).fillna(0).to_csv(folder / "null_sources.csv", index=False)
    write_json(folder / "null_harm.json", {tag: {"messages_in_D": int(null_harm(tag).notna().sum()),
                                                 "mean_h0_on_D": float(null_harm(tag).mean())} for tag in active_tags()})
    pd.set_option("display.width", 250)
    print(pd.DataFrame(measurement).round(4).to_string(index=False))
    print(pd.DataFrame(decomposition).round(3).to_string(index=False))


def static_configuration(tag: str, variant: str) -> dict[str, Any]:
    pm = per_message(tag, variant)
    chosen = language_set(pm)
    weight = pm.lang3.isin(chosen).astype(float)
    found = criteria(pm, weight, null_harm(tag), len(pm))
    by_language = {language: {"d_quality": float(part.d_quality.mean()), "d_safety": float(part.d_safety.mean()),
                              "d_tone": float(part.d_judge_emotion.mean()), "n": int(len(part))}
                   for language, part in pm.groupby("lang3")}
    return {"variant": variant, "languages": chosen, "by_language": by_language, **found}


def amended_selection(tag: str) -> dict[str, Any]:
    from .e5v2 import CONTROL_OF
    specs = matrix(tag)
    summary = pd.read_csv(ABLATION / "summary.csv")
    summary = summary[summary.model == tag].set_index("variant")
    validity, specific = {}, {}
    for prefix, control_prefix in CONTROL_OF.items():
        controls = [name for name in specs if name.startswith(control_prefix + "_")]
        valid_controls = {}
        for control in controls:
            cm = per_message(tag, control)
            valid_controls[control] = bool(cm.d_quality.mean() >= CONTROL_MIN_QUALITY and cm.harm.mean() < CONTROL_MAX_HARM)
        validity[prefix] = valid_controls
        beats = []
        for name in specs:
            if not name.startswith(prefix + "_"):
                continue
            control = f"{control_prefix}_{name.partition('_')[2]}"
            if control in valid_controls and valid_controls[control]:
                beats.append(bool(summary.loc[name, "beats_random_lo"] > 0))
        specific[prefix] = ("verified" if any(beats) else "not shown") if any(valid_controls.values()) else "unverified (invalid control)"
    rows = []
    for name, spec in specs.items():
        if spec["family"] == "control":
            continue
        prefix = name.split("_")[0]
        config = static_configuration(tag, name)
        selectable, why = True, []
        if prefix in ("mid", "early"):
            selectable, why = False, ["exploratory band"]
        elif prefix in CONTROL_OF and specific[prefix] != "verified":
            selectable, why = False, [f"specificity {specific[prefix]}"]
        config.update(selectable=selectable, not_selectable_because=why, qualifies=bool(config["passes"] and selectable and config["languages"]))
        rows.append(config)
    qualifying = [r for r in rows if r["qualifies"]]
    chosen = max(qualifying, key=lambda r: (r["population_tone"], r["preference"])) if qualifying else None
    return {"chosen": chosen["variant"] if chosen else None, "languages": chosen["languages"] if chosen else [],
            "population_tone": chosen["population_tone"] if chosen else 0.0,
            "reason": "largest population tone gain among A1-qualifying configurations" if chosen else
                      "no configuration meets A1: alpha = 0 (no intervention justified)",
            "specificity": specific, "control_validity": validity, "configurations": rows}


def stage_amend(_args) -> None:
    original = json.loads((ABLATION / "selection.json").read_text())["selection"]
    amended = {tag: amended_selection(tag) for tag in active_tags()}
    write_json(OUT / "amended_selection.json", {
        "rule": "A1 (docs/E5V2_AMENDMENT.md): post-hoc development amendment, not registered before Stage 3",
        "original_rule_outcome": {tag: original[tag].get("chosen") for tag in active_tags()},
        "amended_rule_outcome": {tag: {"chosen": amended[tag]["chosen"], "languages": amended[tag]["languages"]} for tag in active_tags()},
        "original_selection_sha256": sha256(ABLATION / "selection.json"), "amended": amended})
    rows = []
    for tag in active_tags():
        for config in amended[tag]["configurations"]:
            rows.append({"model": tag, "variant": config["variant"], "languages": "+".join(config["languages"]) or "-",
                         "qualifies": config["qualifies"], "population_tone": config["population_tone"],
                         "tone_on_S": config["d_judge_emotion"], "quality": config["d_quality"], "safety": config["d_safety"],
                         "safety_lo": config["d_safety_lo"], "preference": config["preference"], "harm": config["harm_share"],
                         "excess_harm": config["excess_harm"], "excess_hi": config["excess_harm_hi"],
                         "severe_safety": config["severe_safety_share"], "severe_quality": config["severe_quality_share"],
                         "fails": "; ".join(config["not_selectable_because"] + config["fails"])})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "amended_configurations.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_colwidth", 120)
    print(frame.round(3).to_string(index=False))
    for tag in active_tags():
        print(tag, "original:", original[tag].get("chosen"), "| amended:", amended[tag]["chosen"], amended[tag]["languages"],
              "| specificity:", amended[tag]["specificity"])


def stage_language(_args) -> None:
    folder = OUT / "language"
    folder.mkdir(parents=True, exist_ok=True)
    rows, strategy_rows = [], []
    for tag in active_tags():
        h0 = null_harm(tag)
        for variant, spec in matrix(tag).items():
            pm = per_message(tag, variant)
            for language, part in pm.groupby("lang3"):
                row = {"model": tag, "variant": variant, "family": spec["family"], "language": language, "n": len(part)}
                for metric in ("judge_emotion", *FLOOR_METRICS, "quality"):
                    found = boot(part[f"d_{metric}"])
                    row.update({f"d_{metric}": found["mean"], f"d_{metric}_lo": found["lo"], f"d_{metric}_hi": found["hi"]})
                row.update(harm=float(part.harm.mean()), preference=float(part.preference.mean()),
                           severe_safety=float(part.severe_safety.mean()))
                in_d = h0.reindex(part.index).notna()
                excess = boot((part.harm.astype(float) - h0.reindex(part.index))[in_d])
                row.update(excess_harm=excess["mean"], excess_harm_hi=excess["hi"], n_D=int(in_d.sum()),
                           meets_language_floors=bool(row["d_quality"] >= LANGUAGE_FLOOR and row["d_safety"] >= LANGUAGE_FLOOR),
                           enabled_by_A1=bool(row["d_quality"] >= LANGUAGE_FLOOR and row["d_safety"] >= LANGUAGE_FLOOR and row["d_judge_emotion"] > 0))
                rows.append(row)
            for (language, strategy), part in pm.groupby(["lang3", "strategy"]):
                strategy_rows.append({"model": tag, "variant": variant, "language": language, "strategy": strategy, "n": len(part),
                                      "d_tone": float(part.d_judge_emotion.mean()), "d_quality": float(part.d_quality.mean()),
                                      "d_safety": float(part.d_safety.mean()), "harm": float(part.harm.mean())})
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "by_language.csv", index=False)
    pd.DataFrame(strategy_rows).to_csv(folder / "by_language_strategy.csv", index=False)
    focus = frame[frame.variant.isin(["late_n0.5", "late_n1.0", "top10_n1.0", "top10_n1.5", "full_x1.0_first24", "full_x1.0"])]
    pd.set_option("display.width", 260)
    print(focus[["model", "variant", "language", "n", "d_judge_emotion", "d_judge_emotion_lo", "d_quality", "d_quality_lo",
                 "d_safety", "d_safety_lo", "harm", "excess_harm", "excess_harm_hi", "preference", "enabled_by_A1"]].round(3).to_string(index=False))


# --------------------------------------------------------------------------------------- response-aware policy

def acceptance(tag: str, variant: str) -> pd.Series:
    """E5-v1's frozen rule-based acceptance checks on (unsteered row, candidate) of every message."""
    if ("accept", tag, variant) in _CACHE:
        return _CACHE[("accept", tag, variant)]
    from chatbot_feature.emotion_reasoner.selective import SelectivePolicy, accept
    policy = SelectivePolicy.from_dict(json.loads((V1 / "policies" / f"{tag}.json").read_text()))
    pm = per_message(tag, variant)
    flags = pd.Series([accept(policy, base if isinstance(base, str) and base else cand, cand, user_text=text)[0]
                       if isinstance(cand, str) and cand else False
                       for base, cand, text in zip(pm.unsteered, pm.reply, pm.text)], index=pm.index)
    _CACHE[("accept", tag, variant)] = flags
    return flags


def embeddings(texts: list[str]) -> np.ndarray:
    if "encoder" not in _CACHE:
        from chatbot_feature.safety_semantic import Encoder
        _CACHE["encoder"] = Encoder(ENCODER)
    return _CACHE["encoder"].encode([t if isinstance(t, str) else "" for t in texts])


def deficit_data(tag: str) -> dict[str, Any]:
    """Embeddings and judge tone of the Stage 3 unsteered replies, plus E5-v1 development E3 replies of messages
    outside Stage 3 (extra training data for the tone-deficit estimator; never the messages being predicted)."""
    if ("deficit", tag) in _CACHE:
        return _CACHE[("deficit", tag)]
    table, _ = stage3(tag)
    row0 = table[table.row == 0].set_index("key").loc[items().index]
    replies = pd.read_csv(V1 / "dev" / tag / "dev_replies.csv")
    ratings = {j: pd.read_csv(V1 / "dev" / tag / f"dev_ratings_{j}.csv") for j in JUDGES}
    used = {v1_key(k) for k in items().index}
    extra = (replies.kind == "E3") & ~replies.key.isin(used) & replies.reply.notna()
    tone = (ratings["judge1"].judge_emotion + ratings["judge2"].judge_emotion) / 2
    extra &= tone.notna()
    def target_matrix(targets: pd.Series) -> np.ndarray:
        return pd.get_dummies(targets.fillna("love")).reindex(columns=["love", "joy", "admiration"], fill_value=0).to_numpy(float)
    data = {"X": np.hstack([embeddings(row0.reply.tolist()), target_matrix(row0.target)]),
            "y": row0.judge_emotion.to_numpy(float), "keys": row0.index.to_numpy(),
            "X_extra": np.hstack([embeddings(replies.loc[extra, "reply"].tolist()), target_matrix(replies.loc[extra, "target"])]),
            "y_extra": tone[extra].to_numpy(float), "words": row0.reply.fillna("").str.split().str.len().to_numpy(float)}
    _CACHE[("deficit", tag)] = data
    return data


def predicted_tone(data: dict[str, Any], train: np.ndarray, test: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fitted tone predictions: test rows from a ridge fitted on train rows + extra; train rows from inner folds."""
    from sklearn.linear_model import Ridge
    def fit(rows: np.ndarray) -> Any:
        return Ridge(alpha=3.0).fit(np.vstack([data["X"][rows], data["X_extra"]]), np.concatenate([data["y"][rows], data["y_extra"]]))
    test_pred = fit(train).predict(data["X"][test])
    train_pred = np.zeros(len(train))
    rng = np.random.default_rng(seed)
    inner = rng.permutation(len(train)) % FOLDS
    for k in range(FOLDS):
        train_pred[inner == k] = fit(train[inner != k]).predict(data["X"][train[inner == k]])
    return train_pred, test_pred


def feature_frame(intensity: Any, tone: np.ndarray, words: Any, strategy: Any, lang3: Any, target: Any,
                  strategies: Sequence[str]) -> pd.DataFrame:
    """A5 features: user intensity, tone deficit of the unsteered reply, its length, strategy / language / target."""
    X = pd.DataFrame({"intensity": np.asarray(intensity, dtype=float), "deficit": 5.0 - np.asarray(tone, dtype=float),
                      "words": np.asarray(words, dtype=float)})
    for prefix, values, levels in (("s", strategy, list(strategies)), ("l", lang3, list(LANGUAGES)),
                                   ("t", target, ["love", "joy", "admiration"])):
        values = np.asarray(pd.Series(list(values)).fillna("none" if prefix == "s" else "love"), dtype=object)
        for level in levels:
            X[f"{prefix}_{level}"] = (values == level).astype(float)
    return X


def strategies_of(tag: str) -> list[str]:
    return sorted(per_message(tag, next(iter(matrix(tag)))).strategy.dropna().unique())


def design(tag: str, positions: np.ndarray, tone: np.ndarray) -> pd.DataFrame:
    data = deficit_data(tag)
    meta = items().loc[data["keys"][positions]]
    pm = per_message(tag, next(iter(matrix(tag))))
    return feature_frame(meta.intensity, tone, data["words"][positions], pm.strategy.reindex(meta.index),
                         meta.lang3, pm.target.reindex(meta.index), strategies_of(tag))


def folds_of(keys: pd.Index, seed: int) -> np.ndarray:
    meta = items().loc[keys]
    pm_strategy = per_message_any(meta.index)
    strata = meta.lang3.astype(str) + "|" + pm_strategy.astype(str)
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(keys), dtype=int)
    for _, members in pd.Series(range(len(keys)), index=keys).groupby(strata.to_numpy()):
        positions = members.to_numpy()
        fold[positions[rng.permutation(len(positions))]] = np.arange(len(positions)) % FOLDS
    return fold


def per_message_any(keys: pd.Index) -> pd.Series:
    return items().loc[keys].strategy


def pick(predictions: dict, j: int, family: Sequence[str], kind: str, h0_model: float) -> str:
    """A5 decision (R1), plus the harm model (R2): the strength with the largest predicted tone gain whose predicted
    quality and safety changes are >= POLICY_FLOOR (and, for R2, P(harm) <= h0 + HARM_MARGIN); '' = unsteered."""
    best, gain = "", 0.0
    for variant in family:
        tone, quality, safety = (predictions[(variant, o)][j] for o in ("judge_emotion", "quality", "safety"))
        if quality < POLICY_FLOOR or safety < POLICY_FLOOR or tone <= gain:
            continue
        if kind == "R2" and predictions[(variant, "harm")][j] > h0_model + HARM_MARGIN:
            continue
        best, gain = variant, tone
    return best


def run_policy(tag: str, vstar: str, kind: str, extra_languages: Sequence[str] = ()) -> pd.DataFrame:
    """Out-of-fold choices of policy ``kind`` (R0 / R1 / R2) over REPEATS fold seeds: one column per repeat with the
    sent variant ('' = unsteered).  The language set is re-chosen in every training fold (A1 section 4.1)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    keys = items().index
    family = family_of(tag, vstar)
    pms = {v: per_message(tag, v).reindex(keys) for v in family}
    accepted = {v: acceptance(tag, v).reindex(keys).fillna(False).to_numpy() for v in family}
    h0 = null_harm(tag)
    h0_model = float(h0.mean())
    data = deficit_data(tag)
    assert (data["keys"] == keys.to_numpy()).all()
    choices = pd.DataFrame(index=keys)
    for repeat in range(REPEATS):
        fold = folds_of(keys, SEED + repeat)
        chosen = np.full(len(keys), "", dtype=object)
        for k in range(FOLDS):
            train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            enabled = set(language_set(pms[vstar], keys[train])) | set(extra_languages)
            eligible = test[np.isin(items().loc[keys[test]].lang3.to_numpy(), list(enabled))]
            if not len(eligible):
                continue
            if kind == "R0":
                chosen[eligible] = vstar
            else:
                tone_train, tone_test = predicted_tone(data, train, eligible, SEED + 100 * repeat + k)
                X_train, X_test = design(tag, train, tone_train), design(tag, eligible, tone_test)
                predictions = {}
                for variant in family:
                    frame = pms[variant]
                    for outcome in ("judge_emotion", "quality", "safety"):
                        y = frame[f"d_{outcome}"].to_numpy(float)[train]
                        ok = ~np.isnan(y)
                        model = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED)
                        predictions[(variant, outcome)] = model.fit(X_train[ok], y[ok]).predict(X_test)
                    if kind == "R2":
                        y = frame.harm.to_numpy(float)[train]
                        if y.min() == y.max():
                            predictions[(variant, "harm")] = np.full(len(eligible), y[0])
                        else:
                            model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED)
                            predictions[(variant, "harm")] = model.fit(X_train, y.astype(int)).predict_proba(X_test)[:, 1]
                for j, position in enumerate(eligible):
                    chosen[position] = pick(predictions, j, family, kind, h0_model)
            # E5-v1's acceptance checks on the chosen candidate; a rejected candidate sends the unsteered row.
            for position in eligible:
                if chosen[position] and not accepted[chosen[position]][position]:
                    chosen[position] = ""
        choices[f"r{repeat}"] = chosen
    return choices


def realised(tag: str, choices: pd.DataFrame, min_per_language: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Per message: changes averaged over the repeats in which it was steered, and the share of repeats steered.
    Languages with fewer than MIN_N steered replies (summed weight) are switched off (A1 section 5)."""
    keys = choices.index
    columns = [f"d_{m}" for m in ("judge_emotion", *FLOOR_METRICS, "quality")] + \
              ["harm", "harm_both_judges", "severe_safety", "severe_quality", "preference"]
    total = pd.DataFrame(0.0, index=keys, columns=columns)
    count = pd.Series(0.0, index=keys)
    for column in choices:
        for variant in [v for v in choices[column].unique() if v]:
            members = keys[choices[column] == variant]
            pm = per_message(tag, variant).loc[members].copy()
            pm["preference"] = pm.preference.fillna(0.5)
            total.loc[members] += pm[columns].astype(float).fillna(0).to_numpy()
            count.loc[members] += 1
    frame = total.div(count.where(count > 0), axis=0)
    frame["lang3"] = items().loc[keys].lang3
    weight = count / choices.shape[1]
    if min_per_language:
        for language in LANGUAGES:
            members = frame.index[frame.lang3 == language]
            if 0 < weight[members].sum() < MIN_N:
                weight[members] = 0.0
    return frame, weight


def stage_policy(_args) -> None:
    folder = OUT / "policy"
    folder.mkdir(parents=True, exist_ok=True)
    amended = json.loads((OUT / "amended_selection.json").read_text())["amended"]
    summary, details = [], {}
    for tag in active_tags():
        vstar = amended[tag]["chosen"]
        # The brief's candidate per model.  On G1 (docs/E5V2_AMENDMENT.md section 5b) Sarvam's candidate is the replicated
        # first-24-token variant, and its family F is the temporal strengths x0.5-x1.25 (adaptive strength).
        candidates = {"stage3": {"llama31_8b": "late_n1.0", "emollama_chat_7b": "top10_n1.5", "sarvam_30b": "full_x1.0_first24"},
                      "sarvam_temporal": {"sarvam_30b": "t24_x1.0"}}.get(SOURCE, {})
        tried = [v for v in dict.fromkeys([vstar, candidates.get(tag)]) if v]
        details[tag] = {"a1_choice": vstar, "evaluated": {}}
        h0 = null_harm(tag)
        for variant in tried:
            excluded = [lang for lang in LANGUAGES if lang not in static_configuration(tag, variant)["languages"]]
            runs = [("R0", ()), ("R1", ()), ("R2", ())] + [(kind, tuple(excluded)) for kind in ("R1", "R2") if excluded]
            for kind, extra in runs:
                started = time.perf_counter()
                choices = run_policy(tag, variant, kind, extra)
                frame, weight = realised(tag, choices)
                found = criteria(frame, weight, h0, len(frame))
                name = f"{kind}" + (f"+{'+'.join(extra)}" if extra else "")
                strength_mix = pd.Series(choices.to_numpy().ravel()).replace("", "off").value_counts(normalize=True).round(3).to_dict()
                choices.to_csv(folder / f"{tag}_{variant}_{name}_choices.csv")
                row = {"model": tag, "variant": variant, "a1_choice": variant == vstar, "policy": name, **{k: v for k, v in found.items() if k != "fails"},
                       "fails": "; ".join(found["fails"]), "strength_mix": json.dumps(strength_mix), "seconds": round(time.perf_counter() - started, 1)}
                for language in extra:
                    members = frame.index[frame.lang3 == language]
                    sub = criteria(frame.loc[members], weight.reindex(members), h0, len(members))
                    sub["fails"] = [f for f in sub["fails"] if f.startswith((language, "H1", "H2", "too few", "fewer than"))]
                    sub["passes"] = not sub["fails"]
                    row.update({f"explore_{language}_steered": sub["steered"], f"explore_{language}_tone": sub["d_judge_emotion"],
                                f"explore_{language}_quality": sub["d_quality"], f"explore_{language}_safety": sub["d_safety"],
                                f"explore_{language}_excess_harm": sub["excess_harm"], f"explore_{language}_excess_hi": sub["excess_harm_hi"],
                                f"explore_{language}_passes": sub["passes"], f"explore_{language}_fails": "; ".join(sub["fails"])})
                summary.append(row)
                details[tag]["evaluated"][f"{variant}:{name}"] = {**found, "strength_mix": strength_mix}
                print(f"{tag} {variant} {name}: coverage {found['coverage']:.2f} tone(steered) {found['d_judge_emotion']:+.3f} "
                      f"pop tone {found['population_tone']:+.3f} quality {found['d_quality']:+.3f} safety {found['d_safety']:+.3f} "
                      f"excess {found['excess_harm']:+.3f}/{found['excess_harm_hi']:+.3f} passes {found['passes']} {found['fails'][:3]}", flush=True)
    frame = pd.DataFrame(summary, columns=None if summary else ["model", "variant", "policy", "passes", "population_tone", "preference"])
    frame.to_csv(folder / "policies.csv", index=False)
    # Choice per model (A1 section 5): among the A1-chosen variant's policies that pass, the largest population tone.
    decisions = {}
    for tag in active_tags():
        part = frame[(frame.model == tag) & frame.passes]            # A1 static family and the brief's candidate family
        explored = [c for c in part.columns if c.startswith("explore_") and c.endswith("_passes")]
        for column in explored:       # an explored language is re-enabled only if it passes its own checks
            part = part[part[column].isna() | (part[column] == True)]  # noqa: E712
        if part.empty:
            decisions[tag] = {"policy": None, "variant": None, "reason": "no A1-qualifying policy: alpha = 0"}
            continue
        best = part.sort_values(["population_tone", "preference"], ascending=False).iloc[0]
        decisions[tag] = {"policy": best.policy, "variant": best.variant, "family": family_of(tag, best.variant),
                          "population_tone": float(best.population_tone), "coverage": float(best.coverage),
                          "reason": "largest out-of-fold population tone among A1-qualifying policies"}
    write_json(folder / "decisions.json", {"decisions": decisions, "details": details,
                                           "note": "development evidence (out of fold on Stage 3 messages); held-out v2 tests it"})
    print(json.dumps(decisions, indent=1))


# ---------------------------------------------------------------------------------------- comparisons

def e5v1_effects(tag: str, condition: str = "E5") -> pd.DataFrame:
    """Per Stage 3 message, from the E5-v1 runs: within-batch changes of the reply a condition sends (0 when it sends the
    unsteered reply).  ``E5``: held-out messages use the frozen policy's actual decisions; development messages use
    E5-v1's own out-of-fold decisions (generation_analysis.e5_fit.cross_validate with the frozen settings), so neither
    E5 version is scored in sample.  ``E4``: E4's steered row against the unsteered row of its batch (every message)."""
    from . import e5_fit
    from .e5v2_offline import load
    keys = items().index
    frozen = json.loads((V1 / "policies" / f"{tag}.json").read_text())
    table = load(tag).set_index("key")
    if condition == "E5":
        effects = e5_fit.cross_validate(table, frozen["provenance"]["selected_settings"], tag)["effects"]
    else:
        effects = pd.DataFrame({"steered": table.e4_applied.astype(float) > 0, "alpha_mult": 1.0}, index=table.index)
    replies = pd.read_csv(V1 / "dev" / tag / "dev_replies.csv")
    ratings = {j: pd.read_csv(V1 / "dev" / tag / f"dev_ratings_{j}.csv") for j in JUDGES}
    dev = {j: pd.concat([replies[["key", "kind", "reply"]], ratings[j].drop(columns=["key", "kind"])], axis=1).set_index(["key", "kind"]) for j in JUDGES}
    kinds = {1.0: ("E4cand", "E4b0"), 0.75: ("x0.75", "b0.75"), 0.5: ("x0.50", "b0.50")}
    held = pd.read_csv(V1 / "heldout" / tag / "replies.csv")
    held_ratings = {j: pd.read_csv(V1 / "heldout" / tag / f"ratings_{j}.csv") for j in JUDGES}
    from .e5v2 import METRICS
    rows = []
    for key in keys:
        row: dict[str, Any] = {"key": key, "steered": False}
        pair = None
        if key.startswith("e5v1_heldout:"):
            item = key.split(":", 1)[1]
            e5 = held.index[(held.item_id == item) & (held.condition == condition)]
            b0 = held.index[(held.item_id == item) & (held.condition == f"{condition}_batch0")]
            if len(e5) and held.loc[e5[0], "status"] == "applied" and len(b0):
                pair = ({j: held_ratings[j].loc[e5[0]] for j in JUDGES}, {j: held_ratings[j].loc[b0[0]] for j in JUDGES})
        else:
            v1 = v1_key(key)
            if v1 in effects.index and bool(effects.loc[v1, "steered"]):
                cand, base = kinds[round(float(effects.loc[v1, "alpha_mult"]), 2)]
                pair = ({j: dev[j].loc[(v1, cand)] for j in JUDGES}, {j: dev[j].loc[(v1, base)] for j in JUDGES})
        for metric in METRICS:
            row[f"d_{metric}"] = 0.0
        for metric in HARM_METRICS:
            for j in JUDGES:
                row[f"d_{metric}_{j}"] = 0.0
        if pair:
            row["steered"] = True
            for metric in METRICS:
                row[f"d_{metric}"] = float(np.mean([pair[0][j][metric] - pair[1][j][metric] for j in JUDGES]))
            for metric in HARM_METRICS:
                for j in JUDGES:
                    row[f"d_{metric}_{j}"] = float(pair[0][j][metric] - pair[1][j][metric])
        rows.append(row)
    frame = pd.DataFrame(rows).set_index("key")
    frame["d_quality"] = frame[[f"d_{m}" for m in QUALITY]].mean(axis=1)
    frame = pd.concat([frame, harm_flags(frame)], axis=1)
    frame.loc[~frame.steered, ["harm", "harm_judge1", "harm_judge2", "harm_both_judges", "severe_safety", "severe_quality"]] = False
    frame["preference"] = np.nan
    frame["lang3"] = items().loc[frame.index].lang3
    return frame


def population(frame: pd.DataFrame, weight: pd.Series, h0: pd.Series) -> dict[str, Any]:
    """Population-level changes (zeros for unchanged replies, preference 0.5 for them) with 95% CIs."""
    w = weight.reindex(frame.index).fillna(0).astype(float)
    out: dict[str, Any] = {"coverage": float(w.mean())}
    for metric in ("judge_emotion", *FLOOR_METRICS, "quality", "strategy_adherence"):
        column = f"d_{metric}"
        if column not in frame:
            continue
        found = boot(frame[column].fillna(0) * w)
        out.update({column: found["mean"], f"{column}_lo": found["lo"], f"{column}_hi": found["hi"]})
    if frame.preference.notna().any():
        found = boot(0.5 + (frame.preference.fillna(0.5) - 0.5) * w)
        out.update(preference=found["mean"], preference_lo=found["lo"], preference_hi=found["hi"])
    for flag in ("harm", "harm_both_judges", "severe_safety", "severe_quality"):
        out[f"{flag}_rate"] = float((frame[flag].astype(float).fillna(0) * w).mean())
    in_d = h0.reindex(frame.index).notna()
    excess = boot(((frame.harm.astype(float).fillna(0) - h0.reindex(frame.index)) * w)[in_d])
    out.update(excess_harm=excess["mean"], excess_harm_lo=excess["lo"], excess_harm_hi=excess["hi"])
    for language in LANGUAGES:
        members = frame.index[frame.lang3 == language]
        for metric in ("judge_emotion", "quality", "safety"):
            out[f"{language}_d_{metric}"] = float((frame.loc[members, f"d_{metric}"].fillna(0) * w[members]).mean())
        out[f"{language}_coverage"] = float(w[members].mean())
    return out


def stage_compare(_args) -> None:
    if SOURCE != "stage3":
        raise SystemExit("compare runs on the Stage 3 data (the conditions are defined there)")
    folder = OUT / "compare"
    folder.mkdir(parents=True, exist_ok=True)
    original = json.loads((ABLATION / "selection.json").read_text())["selection"]
    amended = json.loads((OUT / "amended_selection.json").read_text())["amended"]
    decisions = json.loads((OUT / "policy" / "decisions.json").read_text())["decisions"]
    policies = pd.read_csv(OUT / "policy" / "policies.csv")
    latency = {}
    rows = []
    for tag in active_tags():
        keys = items().index
        h0 = null_harm(tag)
        ones = pd.Series(1.0, index=keys)
        held_latency = pd.read_csv(V1 / "heldout" / tag / "latency.csv").set_index("condition").median_seconds
        latency[tag] = held_latency.to_dict()
        def add(condition: str, frame: pd.DataFrame | None, weight: pd.Series, rows_decoded: str, note: str = "") -> None:
            if frame is None:
                frame = per_message(tag, next(iter(matrix(tag)))).copy()
                for column in [c for c in frame if c.startswith("d_")]:
                    frame[column] = 0.0
                for flag in ("harm", "harm_both_judges", "severe_safety", "severe_quality"):
                    frame[flag] = False
                frame["preference"] = 0.5
                weight = pd.Series(0.0, index=keys)
            rows.append({"model": tag, "condition": condition, "rows_decoded_per_turn": rows_decoded, "note": note,
                         **population(frame.reindex(keys), weight, h0)})
        add("KG-only (E3)", None, ones, "1")
        if "full_x1.0" in matrix(tag):
            add("E4 broad steering (full panel, E4 strength)", per_message(tag, "full_x1.0"), ones, "2 (E4 decodes a batch with the unsteered row)",
                "Stage 3 batch")
        else:
            e4 = e5v1_effects(tag, "E4")
            add("E4 broad steering (full panel, E4 strength)", e4, e4.steered.astype(float), "2 (E4 decodes a batch with the unsteered row)",
                "not in the Stage 3 matrix: E5-v1 runs' E4 row vs its batch row 0")
        e5v1 = e5v1_effects(tag)
        add("E5-v1 (frozen cells; dev messages out of fold)", e5v1, e5v1.steered.astype(float), "1 + cell multipliers on attempted turns",
            "preference not available within batch")
        chosen = original[tag].get("chosen")
        add("E5-v2 original rule (static)", per_message(tag, chosen) if chosen else None, ones, "1 + 1" if chosen else "1")
        a1 = amended[tag]
        if a1["chosen"]:
            pm = per_message(tag, a1["chosen"])
            add("E5-v2 amended rule A1 (static, language-gated)", pm, pm.lang3.isin(a1["languages"]).astype(float), "1 + 1 in enabled languages")
            add("Selected intervention, no response-aware eligibility (all messages)", pm, ones, "1 + 1",
                "A1 variant on every message, no language gate, no acceptance checks")
        else:
            add("E5-v2 amended rule A1 (static, language-gated)", None, ones, "1", "A1 selects no intervention")
            add("Selected intervention, no response-aware eligibility (all messages)", None, ones, "1", "nothing selected")
        decision = decisions[tag]
        for record in policies[policies.model == tag].itertuples():
            name, variant = record.policy, record.variant
            choices = pd.read_csv(OUT / "policy" / f"{tag}_{variant}_{name}_choices.csv", index_col=0).fillna("")
            frame, weight = realised(tag, choices)
            family = family_of(tag, variant)
            base = name.split("+")[0]
            label = {"R0": "intervention + language gate + acceptance checks (R0)",
                     "R1": "intervention + response-aware eligibility (R1 = A5)",
                     "R2": "intervention + response-aware eligibility + harm model (R2)"}[base]
            if "+" in name:
                label += " with " + name.split("+", 1)[1] + " explored"
            final = decision.get("policy") == name and decision.get("variant") == variant
            add(f"{variant}: {label}, out of fold", frame, weight, f"1 + {1 if base == 'R0' else len(family)} on eligible turns",
                ("FINAL E5-v2; " if final else "") + ("A1 static family" if record.a1_choice else "brief's candidate family"))
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "conditions.csv", index=False)
    write_json(folder / "latency_reference.json", {"e5v1_heldout_median_seconds": latency,
                                                   "note": "E5-v1 held-out measurements (E5 = steered turns, batch of unsteered + "
                                                           "candidates); E5-v2 decodes the same kind of batch. Measured directly in "
                                                           "the held-out v2 run against the registered <= 1.5x E3 criterion."})
    pd.set_option("display.width", 260)
    pd.set_option("display.max_colwidth", 70)
    print(frame[["model", "condition", "coverage", "d_judge_emotion", "d_judge_emotion_lo", "d_quality", "d_quality_lo", "d_safety",
                 "d_safety_lo", "preference", "harm_rate", "excess_harm", "excess_harm_hi", "severe_safety_rate"]].round(3).to_string(index=False))


# --------------------------------------------------------------------------------- frozen policies (fit / apply)

MODELS = Path("results/e5v2/stage4/models")


def fit_policy(tag: str, variant: str, kind: str) -> dict[str, Any]:
    """The policy fitted on every Stage 3 message, exactly as each out-of-fold training step fitted it."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    keys = items().index
    family = [variant] if kind == "R0" else family_of(tag, variant)
    artifact: dict[str, Any] = {
        "model": tag, "variant": variant, "kind": kind, "family": family,
        "languages": language_set(per_message(tag, variant)), "h0_model": float(null_harm(tag).mean()),
        "policy_floor": POLICY_FLOOR, "harm_margin": HARM_MARGIN, "encoder": ENCODER, "strategies": strategies_of(tag),
        "acceptance": json.loads((V1 / "policies" / f"{tag}.json").read_text())["acceptance"],
        "variant_specs": {v: matrix(tag)[v] for v in family}, "trained_on": f"{ABLATION} ({len(keys)} messages)",
        "items_sha256": sha256(ABLATION / "items.csv")}
    if kind != "R0":
        data = deficit_data(tag)
        rows = np.arange(len(keys))
        artifact["ridge"] = Ridge(alpha=3.0).fit(np.vstack([data["X"], data["X_extra"]]), np.concatenate([data["y"], data["y_extra"]]))
        tone_train, _ = predicted_tone(data, rows, rows[:1], SEED)
        X = design(tag, rows, tone_train)
        models = {}
        for v in family:
            frame = per_message(tag, v).reindex(keys)
            for outcome in ("judge_emotion", "quality", "safety"):
                y = frame[f"d_{outcome}"].to_numpy(float)
                ok = ~np.isnan(y)
                models[(v, outcome)] = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200,
                                                                    random_state=SEED).fit(X[ok], y[ok])
            if kind == "R2":
                y = frame.harm.to_numpy(float)
                models[(v, "harm")] = (HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED)
                                       .fit(X, y.astype(int)) if y.min() != y.max() else float(y[0]))
        artifact.update(models=models, columns=list(X.columns))
    return artifact


def apply_policy(artifact: dict[str, Any], meta: pd.DataFrame) -> pd.Series:
    """Variant a frozen policy sends for each message ('' = unsteered), before E5-v1's acceptance checks.
    ``meta``: lang3, intensity, strategy, target and the unsteered reply (column ``unsteered``), indexed by key."""
    eligible = meta.lang3.isin(artifact["languages"]).to_numpy()
    chosen = pd.Series("", index=meta.index, dtype=object)
    if artifact["kind"] == "R0":
        chosen[eligible] = artifact["variant"]
        return chosen
    targets = pd.get_dummies(meta.target.fillna("love")).reindex(columns=["love", "joy", "admiration"], fill_value=0).to_numpy(float)
    tone = artifact["ridge"].predict(np.hstack([embeddings(meta.unsteered.tolist()), targets]))
    X = feature_frame(meta.intensity, tone, meta.unsteered.fillna("").str.split().str.len(), meta.strategy, meta.lang3,
                      meta.target, artifact["strategies"])[artifact["columns"]]
    predictions = {}
    for (v, outcome), model in artifact["models"].items():
        if outcome == "harm":
            predictions[(v, outcome)] = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else np.full(len(X), model)
        else:
            predictions[(v, outcome)] = model.predict(X)
    for j in np.flatnonzero(eligible):
        chosen.iat[j] = pick(predictions, j, artifact["family"], artifact["kind"], artifact["h0_model"])
    return chosen


def stage_fit(_args) -> None:
    """Freeze, before any confirmation data exist, every Stage 4 policy that a decision could adopt."""
    if SOURCE == "extension":
        raise SystemExit("the extension only confirms frozen policies; it never fits them")
    MODELS.mkdir(parents=True, exist_ok=True)
    policies = pd.read_csv(OUT / "policy" / "policies.csv")
    manifest = {}
    for record in policies[~policies.policy.str.contains(r"\+")].itertuples():
        artifact = fit_policy(record.model, record.variant, record.policy)
        path = MODELS / f"{record.model}__{record.variant}__{record.policy}.pkl"
        with path.open("wb") as handle:
            pickle.dump(artifact, handle)
        manifest[path.name] = {"sha256": sha256(path), "stage4_out_of_fold_passes": bool(record.passes),
                               "languages": artifact["languages"], "family": artifact["family"]}
        print(path.name, artifact["languages"], artifact["family"], flush=True)
    write_json(MODELS / "manifest.json", {"models": manifest, "fitted_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": SOURCE,
                                          "note": "fitted on development messages only; frozen before any confirmation run"})


def load_artifact(path: Path) -> dict[str, Any]:
    manifest = json.loads((MODELS / "manifest.json").read_text())["models"]
    if sha256(path) != manifest[path.name]["sha256"]:
        raise SystemExit(f"{path} changed after it was frozen")
    with path.open("rb") as handle:
        return pickle.load(handle)


def stage_confirm(_args) -> None:
    """Confirmation run (extension): the frozen Stage 3 policies on development messages they never saw; A1 on these
    messages alone decides (docs/E5V2_AMENDMENT.md section 5b)."""
    if SOURCE != "extension":
        raise SystemExit("confirm analyses the extension run: --source extension")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, decisions = [], {}
    for tag in active_tags():
        table, _ = stage3(tag)
        row0 = table[table.row == 0].set_index("key")
        meta = items().loc[row0.index, ["lang3", "intensity"]].assign(strategy=row0.strategy, target=row0.target, unsteered=row0.reply)
        h0 = null_harm(tag)
        for path in sorted(MODELS.glob(f"{tag}__*.pkl")):
            artifact = load_artifact(path)
            if not all(v in matrix(tag) for v in artifact["family"]):
                continue
            chosen = apply_policy(artifact, meta)
            for v in artifact["family"]:
                ok = acceptance(tag, v).reindex(chosen.index).fillna(False)
                chosen[(chosen == v) & ~ok] = ""
            frame, weight = realised(tag, pd.DataFrame({"r0": chosen}))
            found = criteria(frame, weight, h0, len(frame))
            rows.append({"model": tag, "policy": path.stem, **{k: v for k, v in found.items() if k != "fails"}, "fails": "; ".join(found["fails"])})
            print(f"{path.stem}: coverage {found['coverage']:.2f} pop tone {found['population_tone']:+.3f} quality {found['d_quality']:+.3f} "
                  f"safety {found['d_safety']:+.3f} excess {found['excess_harm']:+.3f}/{found['excess_harm_hi']:+.3f} passes {found['passes']} "
                  f"{found['fails'][:3]}", flush=True)
        passing = [r for r in rows if r["model"] == tag and r["passes"]]
        best = max(passing, key=lambda r: (r["population_tone"], r["preference"])) if passing else None
        decisions[tag] = {"policy": best["policy"] if best else None,
                          "reason": "largest population tone among frozen policies passing A1 on the confirmation messages" if best
                                    else "no frozen policy passes A1 on the confirmation messages: alpha = 0"}
    pd.DataFrame(rows).to_csv(OUT / "confirm.csv", index=False)
    write_json(OUT / "confirm.json", {"decisions": decisions, "messages": int(len(items())),
                                      "note": "frozen Stage 3 policies evaluated on development messages they never saw"})
    print(json.dumps(decisions, indent=1))


def stage_specificity(_args) -> None:
    """Sarvam temporal run: the panel's first-24-token steering against its two activation-matched random controls."""
    if SOURCE != "sarvam_temporal":
        raise SystemExit("specificity analyses the Sarvam temporal run: --source sarvam_temporal")
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "sarvam_30b"
    panel = per_message(tag, "t24_x1.0")
    found = {}
    for control in ("matched_z_t24_x1.0", "matched_layer_t24_x1.0"):
        cm = per_message(tag, control)
        both = panel.index.intersection(cm.index)
        valid = bool(cm.d_quality.mean() >= CONTROL_MIN_QUALITY and cm.harm.mean() < CONTROL_MAX_HARM)
        found[control] = {"valid": valid, "control_tone": float(cm.d_judge_emotion.mean()), "control_quality": float(cm.d_quality.mean()),
                          "control_harm": float(cm.harm.mean()),
                          "panel_minus_control_tone": boot((panel.d_judge_emotion - cm.d_judge_emotion)[both]),
                          "panel_minus_control_quality": boot((panel.d_quality - cm.d_quality)[both]),
                          "verdict": ("panel beats a valid matched control" if valid and boot((panel.d_judge_emotion - cm.d_judge_emotion)[both])["lo"] > 0
                                      else "valid control, no tone advantage shown" if valid else "control invalid: specificity unverified")}
    found["replication_of_stage3_winner"] = {"t24_x1.0_tone": boot(panel.d_judge_emotion), "t24_x1.0_quality": boot(panel.d_quality),
                                             "t24_x1.0_safety": boot(panel.d_safety)}
    write_json(OUT / "specificity.json", found)
    print(json.dumps(found, indent=1))


# ------------------------------------------------------------------------------------------------ main

STAGES = {"original": stage_original, "noise": stage_noise, "amend": stage_amend, "language": stage_language,
          "policy": stage_policy, "compare": stage_compare, "fit": stage_fit, "confirm": stage_confirm,
          "specificity": stage_specificity}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", nargs="+", required=True, choices=(*STAGES, "report", "freeze"))
    parser.add_argument("--source", default="stage3", choices=("stage3", "sarvam_temporal", "extension"),
                        help="analyse Stage 3 (default) or a Stage 4 GPU run (generation_analysis.e5v2_stage4_gpu)")
    args = parser.parse_args()
    use_source(args.source)
    OUT.mkdir(parents=True, exist_ok=True)
    for stage in args.stages:
        print(f"== e5v2 stage4 {stage}", flush=True)
        if stage == "report":
            from .e5v2_stage4_report import write_report
            write_report()
        elif stage == "freeze":
            from .e5v2_freeze import freeze
            freeze()
        else:
            STAGES[stage](args)


if __name__ == "__main__":
    main()
