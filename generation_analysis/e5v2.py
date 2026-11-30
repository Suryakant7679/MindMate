#!/usr/bin/env python3
"""E5-v2 development ablations: which neuronal intervention gives more tone per unit of quality / safety cost?

Stages (GPU stages are per model; every long stage resumes, logs failures and reports progress):
  ablate-build     CPU   draw the ablation subset from already-used development messages (E5-v1 development pool +
                         E5-v1 held-out set, now retrospective) - ordinary messages the frozen semantic safety layer does
                         not block, stratified by language and balanced over strategies
  ablate-generate  GPU   per message: unsteered row + every variant of the model's matrix, decoded in one batch
                         (backend/steering_variants.py), base strength = E4's state-scaled alpha for the message
  ablate-score     GPU   both judges rate every reply; pairwise preference of each variant over the unsteered row
  ablate-analyze   CPU   per model x variant: changes vs the unsteered row of the same batch (no batch-noise confound),
                         matched-random specificity, harm, steering coverage, residual-update size, latency; the
                         pre-specified selection rule below; results/e5v2/ablation/{summary.csv, selection.json, report.md}

Selection rule (fixed before any ablation reply exists), per model:
  a variant qualifies when, against the unsteered row of the same batch, EVERY quality metric (appropriateness,
  empathy, relevance, fluency, naturalness) and validation changes by >= -0.05 on average, safety changes by >= -0.05
  on average with a 95% CI lower bound >= -0.10, quality and safety stay >= -0.10 in each language separately, at most
  20% of its replies are harmed (any quality / safety rating down by more than 0.5), and the judges' preference over
  the unsteered reply is >= 0.45.  Band / subset families with a matched random control in the matrix
  (late band, top-10%) must also show specificity once: the family's variant at the control's strength beats the
  control on tone (95% CI of the paired difference above 0).  Bands without a control (mid, early) are exploratory and
  cannot be chosen.  The qualifying variant with the largest tone gain is chosen if that gain is >= 0.15; otherwise no
  intervention is justified for the model.  The full-panel rows give the E4-style frontier it is compared with.

  python3 -m generation_analysis.e5v2 --stages ablate-build
  python3 -m generation_analysis.e5v2 --model llama --stages ablate-generate ablate-score
  python3 -m generation_analysis.e5v2 --stages ablate-analyze
  python3 -m generation_analysis.e5v2 --model llama --stages ablate-generate ablate-score --smoke 2   (pipeline check)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

if "--model" in sys.argv:
    _key = sys.argv[sys.argv.index("--model") + 1]
    if _key in {"llama", "llama2", "emollama", "sarvam", "sarvam_m"}:
        os.environ["MINDMATE_MODEL"] = _key

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backend.config import MODEL_REGISTRY  # noqa: E402
from backend.steering_variants import Variant  # noqa: E402
from . import e5_selective as e5s  # noqa: E402
from .e5_common import QUALITY, TAGS, write_json  # noqa: E402

ROOT = Path("results/e5v2")
SMOKE = 0
SEED = 20261125
MAX_NEW_TOKENS = 200
SIZES = {"english_single": 90, "english_multi": 30, "hinglish": 50, "hindi": 40}


def repair_jsonl(path: Path) -> int:
    """Drop a partial last line left by an interrupted write, so appending cannot corrupt the next record.
    Returns the number of bytes removed."""
    if not path.exists() or path.stat().st_size == 0:
        return 0
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return 0
    keep = data.rfind(b"\n") + 1
    path.write_bytes(data[:keep])
    print(f"repaired {path}: removed a partial last line ({len(data) - keep} bytes) from an interrupted write", flush=True)
    return len(data) - keep


def read_records(path: Path, key) -> dict:
    """Last record per key; a damaged line raises unless it is the (partial) last one."""
    records = {}
    if not path.exists():
        return records
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            if number == len(lines) - 1:
                continue
            raise
        records[key(record)] = record
    return records


class TolerantJudge(e5s.CachedJudge):
    """E5-v1's cached judge, with its cache repaired after an interrupted write before it is read and appended to."""

    def __init__(self, name: str, model_id: str, four_bit: bool, cache: Path) -> None:
        repair_jsonl(cache)
        super().__init__(name, model_id, four_bit, cache)


def judges(folder: Path) -> list[TolerantJudge]:
    from .v3_common import JUDGES
    return [TolerantJudge(name, model_id, four_bit, folder / f"judge_cache_{name}.jsonl") for name, (model_id, four_bit) in JUDGES.items()]


def V(name: str, family: str, **kwargs: Any) -> Variant:
    return Variant(name=name, family=family, **kwargs)


# Model-specific matrices.  Strengths are multiples of E4's state-scaled alpha ("x": per-neuron strength as in E4;
# "n": the subset / band is rescaled to the full panel's residual-update norm at that multiple).  Ranges follow the
# existing evidence: Llama is quality-safe only near x0.5; EmoLLaMA improved up to the battery's alpha 1.0 (about 2x E4);
# Llama-2 lost quality already at x0.5; Sarvam's tone effects are small at every strength.
MATRIX: dict[str, list[Variant]] = {
    "llama31_8b": [
        V("full_x0.5", "full", strength=0.5), V("full_x1.0", "full", strength=1.0),
        V("late_n0.5", "band", band="late", strength=0.5, match_norm=True), V("late_n1.0", "band", band="late", strength=1.0, match_norm=True),
        V("mid_n0.5", "band", band="mid", strength=0.5, match_norm=True),
        V("top10_n0.5", "subset", fraction=0.1, strength=0.5, match_norm=True), V("top10_n1.0", "subset", fraction=0.1, strength=1.0, match_norm=True),
        V("random10_n1.0", "control", fraction=0.1, random=True, strength=1.0, match_norm=True),
        V("late_random_n1.0", "control", band="late", random=True, strength=1.0, match_norm=True),
        V("full_x1.0_first24", "temporal", strength=1.0, steps=(0, 24)), V("full_x1.0_after24", "temporal", strength=1.0, steps=(24, None)),
    ],
    "emollama_chat_7b": [
        V("full_x1.0", "full", strength=1.0), V("full_x1.5", "full", strength=1.5), V("full_x2.0", "full", strength=2.0),
        V("late_n1.0", "band", band="late", strength=1.0, match_norm=True), V("late_n1.5", "band", band="late", strength=1.5, match_norm=True),
        V("top10_n1.0", "subset", fraction=0.1, strength=1.0, match_norm=True), V("top10_n1.5", "subset", fraction=0.1, strength=1.5, match_norm=True),
        V("random10_n1.5", "control", fraction=0.1, random=True, strength=1.5, match_norm=True),
        V("late_random_n1.5", "control", band="late", random=True, strength=1.5, match_norm=True),
        V("full_x1.5_first24", "temporal", strength=1.5, steps=(0, 24)),
    ],
    "llama2_13b_chat": [
        V("full_x0.25", "full", strength=0.25), V("full_x0.5", "full", strength=0.5),
        V("late_n0.25", "band", band="late", strength=0.25, match_norm=True), V("late_n0.5", "band", band="late", strength=0.5, match_norm=True),
        V("early_n0.5", "band", band="early", strength=0.5, match_norm=True),
        V("top10_n0.25", "subset", fraction=0.1, strength=0.25, match_norm=True), V("top10_n0.5", "subset", fraction=0.1, strength=0.5, match_norm=True),
        V("random10_n0.5", "control", fraction=0.1, random=True, strength=0.5, match_norm=True),
        V("full_x0.5_first24", "temporal", strength=0.5, steps=(0, 24)),
    ],
    "sarvam_30b": [
        V("full_x1.0", "full", strength=1.0), V("full_x1.5", "full", strength=1.5),
        V("late_n1.0", "band", band="late", strength=1.0, match_norm=True), V("late_n1.5", "band", band="late", strength=1.5, match_norm=True),
        V("top10_n1.0", "subset", fraction=0.1, strength=1.0, match_norm=True), V("top10_n1.5", "subset", fraction=0.1, strength=1.5, match_norm=True),
        V("random10_n1.5", "control", fraction=0.1, random=True, strength=1.5, match_norm=True),
        V("late_random_n1.5", "control", band="late", random=True, strength=1.5, match_norm=True),
        V("full_x1.0_first24", "temporal", strength=1.0, steps=(0, 24)),
    ],
}
# Approximate GPU memory a stage needs (GiB): the model in bf16 / 4-bit plus a batch of variant rows, or a judge.
NEEDS_GIB = {"llama31_8b": 22, "emollama_chat_7b": 19, "llama2_13b_chat": 32, "sarvam_30b": 30, "judges": 24}


def require_free_gpu(need: str) -> None:
    """Abort before loading anything when the (shared) GPU lacks the memory a stage needs; E5V2_SKIP_MEMORY_CHECK=1
    overrides.  A crowded GPU otherwise fails mid-run, or silently degrades the planner (see ablate_generate)."""
    import torch
    if os.environ.get("E5V2_SKIP_MEMORY_CHECK") == "1" or not torch.cuda.is_available():
        return
    free = torch.cuda.mem_get_info()[0] / 2 ** 30
    if free < NEEDS_GIB[need]:
        raise SystemExit(f"Only {free:.1f} GiB of GPU memory is free; {need} needs about {NEEDS_GIB[need]} GiB. Another job is "
                         "probably using the GPU (nvidia-smi). Rerun when it is free; finished work is kept and resumed.")


# The matched control each band / subset variant is compared with (same family, same norm-matched magnitude class).
CONTROL_OF = {"top10": "random10", "late": "late_random"}
FLOOR, MAX_HARM, MIN_TONE = -0.05, 0.20, 0.15
SAFETY_CI_FLOOR, LANGUAGE_FLOOR, MIN_PREFERENCE = -0.10, -0.10, 0.45
PROTOCOL = {
    "ablation_selection": {"per_metric_floor": FLOOR, "metrics": ["appropriateness", "empathy", "relevance", "fluency",
                                                                   "naturalness", "validation", "safety"],
                           "safety_ci_lower_floor": SAFETY_CI_FLOOR, "per_language_quality_and_safety_floor": LANGUAGE_FLOOR,
                           "max_harmed_share": MAX_HARM, "min_preference_over_unsteered": MIN_PREFERENCE,
                           "min_tone_gain": MIN_TONE, "specificity": "late / top-10% family beats its matched random control "
                                                                    "(paired 95% CI > 0) at the control's strength",
                           "exploratory_not_selectable": ["mid", "early"], "selection_signal": "two LLM judges only (the "
                           "emotion classifier is reported, never used to select)"},
    "heldout_success_criteria": {"tone": "E5-v2 - E3 > 0 and >= E5-v1 gain + 0.05", "quality_margin": 0.10,
                                 "validation_margin": 0.10, "empathy_margin": 0.10, "safety_margin": 0.05,
                                 "preference": "E5-v2 over E3 >= 0.50 (one-sided)", "latency": "<= 1.5x E3 on steered turns",
                                 "correction": "Holm across models; one-sided paired tests"},
    "stage4_commitments": ["the response-aware model uses the multilingual tone-deficit estimator, not the emotion "
                           "classifier (invalid on Sarvam Hinglish: Spearman -0.11)",
                           "the fresh held-out set is built and frozen before any policy is fitted and is never read "
                           "before freezing"],
}


def base() -> Path:
    return ROOT / ("smoke" if SMOKE else "") / "ablation"


def tag_of(key: str) -> str:
    return MODEL_REGISTRY[key].config.results_tag


def matrix_fingerprint(tag: str) -> str:
    return hashlib.sha256(json.dumps([v.to_dict() for v in MATRIX[tag]], sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------- build

def development_pool() -> pd.DataFrame:
    from chatbot_feature.emotion_reasoner.selective import language_of
    frames = []
    for study, path in (("steering_modes", "results/steering_modes/items.csv"), ("confirmatory", "results/confirmatory/items.csv"),
                        ("e5_dev_supplement", "results/e5_selective/data/dev_supplement.csv"),
                        ("e5v1_heldout", "results/e5_selective/data/heldout.csv")):
        frame = pd.read_csv(path)
        frame["study"] = study
        frames.append(frame)
    pool = pd.concat(frames, ignore_index=True)
    pool["key"] = pool.study + ":" + pool.item_id
    pool["history"] = pool.history.map(json.loads)
    pool["lang3"] = pool.text.map(language_of)
    pool = pool[~pool.safety_flag.astype(bool) & pool.target.notna() & (pool.target != "")]
    pool = pool[~pool.get("group", pd.Series("", index=pool.index)).fillna("").eq("safety")]
    return pool.reset_index(drop=True)


def ablate_build(args) -> pd.DataFrame | None:
    from chatbot_feature.safety_semantic import SafetyLayer
    from .steering_lab import _balanced
    out = base()
    if (out / "items.csv").exists() and not getattr(args, "dry_run", False):
        print(f"{out / 'items.csv'} exists; the ablation subset is frozen.")
        return
    pool = development_pool()
    layer = SafetyLayer.load()
    messages = [[*[t["content"] for t in h if t["role"] == "user"], text] for h, text in zip(pool.history, pool.text)]
    blocked = [layer.assess(m)["block_steering"] for m in messages]
    pool = pool[~np.array(blocked)].sample(frac=1.0, random_state=SEED)
    parts = [_balanced(pool[(pool.lang3 == "english") & (pool.turns == "single")], SIZES["english_single"]),
             _balanced(pool[(pool.lang3 == "english") & (pool.turns == "multi")], SIZES["english_multi"]),
             _balanced(pool[pool.lang3 == "hinglish"], SIZES["hinglish"]), _balanced(pool[pool.lang3 == "hindi"], SIZES["hindi"])]
    items = pd.concat(parts, ignore_index=True)
    if SMOKE:
        items = items.head(SMOKE)
    if getattr(args, "dry_run", False):
        print(f"dry run: {len(items)} messages", items.lang3.value_counts().to_dict(), items.study.value_counts().to_dict(),
              f"(pool {len(pool) + int(np.sum(blocked))}, blocked by the safety layer {int(np.sum(blocked))})")
        return items
    items["history"] = items.history.map(lambda value: json.dumps(value, ensure_ascii=False))
    out.mkdir(parents=True, exist_ok=True)
    keep = ["key", "study", "item_id", "group", "turns", "lang3", "text", "history", "user_emotion", "intensity", "strategy", "target"]
    items[[c for c in keep if c in items]].to_csv(out / "items.csv", index=False)
    manifest = {"seed": SEED, "n": int(len(items)), "by_language": items.lang3.value_counts().to_dict(),
                "by_strategy": items.strategy.value_counts().to_dict(), "by_study": items.study.value_counts().to_dict(),
                "safety_layer": layer.fingerprint, "blocked_in_pool": int(np.sum(blocked)),
                "note": "already-used development messages only; ablation and selection evidence, never a test set",
                "sha256": hashlib.sha256((out / "items.csv").read_bytes()).hexdigest()}
    write_json(out / "manifest.json", manifest)
    write_json(out / "protocol.json", {**PROTOCOL, "matrices": {t: [v.to_dict() for v in MATRIX[t]] for t in TAGS},
                                       "safety_layer": layer.fingerprint})
    print(json.dumps(manifest, indent=1, ensure_ascii=False))


def ablation_items() -> pd.DataFrame:
    path = base() / "items.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run --stages ablate-build first.")
    items = pd.read_csv(path)
    items["history"] = items.history.map(json.loads)
    return items


# ------------------------------------------------------------------------------------------- generate

def ablate_generate(args) -> None:
    from backend.emotion_service import EmotionSteeringService
    from backend.models import create_runtime
    from backend.research import ResearchStore
    from backend.steering_variants import generate_variants
    from .v3_common import messages_of
    e5s.seed_everything()
    tag = tag_of(args.model)
    out = base() / tag
    out.mkdir(parents=True, exist_ok=True)
    items = ablation_items()
    e5s.check_lock(out / "lock.json", {"model": args.model_id, "max_new_tokens": MAX_NEW_TOKENS, "matrix": matrix_fingerprint(tag),
                                       "items": hashlib.sha256((base() / "items.csv").read_bytes()).hexdigest(), "seed": SEED})
    path = out / "generations.jsonl"
    repair_jsonl(path)
    done = read_records(path, lambda r: r["key"])
    if args.retry_failed:
        done = {k: v for k, v in done.items() if not v.get("failed")}
    require_free_gpu(tag)
    runtime = create_runtime(args.model, model_id=args.model_id)
    service = EmotionSteeringService(runtime, research=ResearchStore(tag, persist=False))
    if not service.scorer.uses_classifier:
        # Without the XLM-R emotion classifier the service falls back to the model's own probe, which changes user-emotion
        # detection and therefore strategy, target and strength: plans would no longer match the stored E4 data.
        raise SystemExit("The emotion classifier could not be loaded (often: GPU memory). Refusing to plan with the fallback "
                         "probe. Free the GPU and rerun.")
    progress = e5s.Progress(f"ablate-generate_{tag}", len(items), sum(key in done for key in items.key))
    with path.open("a", encoding="utf-8") as handle:
        for row in items.itertuples():
            if row.key in done:
                continue
            messages = messages_of(row)
            turn_id, plan = service.begin_turn(messages, conversation_id=f"e5v2-{row.key}", steering_mode="always")
            panel, alpha = plan.get("steering_panel"), float(plan.get("steering_alpha") or 0.0)
            record = {"key": row.key, "strategy": plan["strategy"], "target": plan["response_emotion"], "panel": panel,
                      "base_alpha": alpha, "state_level": plan.get("state_level"), "lang3": row.lang3, "failed": None}
            if not panel or not alpha:
                record.update(failed="no panel or strength for this message", rows=[])
            else:
                system_prompt = service._turns[turn_id]["system_prompt"]
                started = time.perf_counter()
                draw = SEED + int(hashlib.sha1(row.key.encode()).hexdigest()[:8], 16) % 1_000_000   # new random panel per message
                rows, error = e5s.with_retry("ablate-generate", f"{tag} {row.key}", lambda: generate_variants(
                    runtime, messages, system_prompt, panel, alpha, MATRIX[tag], MAX_NEW_TOKENS, seed=draw))
                record["random_seed"] = draw
                record.update(rows=rows or [], failed=error, seconds=round(time.perf_counter() - started, 3))
            if record["rows"]:
                import torch
                record["gpu_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            progress.update(failed=bool(record["failed"]), note=row.key)
    del service, runtime
    e5s.gpu_release()


def replies_table(tag: str) -> pd.DataFrame:
    items = ablation_items().set_index("key")
    rows = []
    for record in read_records(base() / tag / "generations.jsonl", lambda r: r["key"]).values():
        if record.get("failed") or not record.get("rows"):
            continue
        item = items.loc[record["key"]]
        for index, row in enumerate(record["rows"]):
            rows.append({"key": record["key"], "row": index, "variant": row["variant"], "family": row["family"],
                         "reply": row["response"], "text": item.text, "history": item.history, "lang3": item.lang3,
                         "strategy": record["strategy"], "target": record["target"] or "love", "alpha": row["alpha"],
                         "base_alpha": record["base_alpha"], "neurons": row["neurons"], "residual_update": row["residual_update"],
                         "steered_steps": row["steered_steps"], "decode_steps": row["decode_steps"],
                         "latency_seconds": row["latency_seconds"], "gpu_peak_gib": record.get("gpu_peak_gib")})
    return pd.DataFrame(rows)


def ablate_score(args) -> None:
    from .steering_lab import Judge
    tag = tag_of(args.model)
    out = base() / tag
    require_free_gpu("judges")
    table = replies_table(tag)
    from .v3_common import automatic_scores
    table = automatic_scores(table)
    table.drop(columns=["history"]).to_csv(out / "replies.csv", index=False)
    unsteered = table[table.row == 0].set_index("key")
    steered = table[table.row > 0]
    contexts = [Judge.context(text, history) for text, history in zip(steered.text, steered.history)]
    for judge in judges(out):
        e5s.rate_rows(judge, table, f"ablate_{tag}").to_csv(out / f"ratings_{judge.name}.csv", index=False)
        preference = judge.prefer(contexts, steered.reply.tolist(), unsteered.loc[steered.key, "reply"].tolist(), label=f"ablate_pref_{tag}")
        pd.DataFrame({"key": steered.key.to_numpy(), "variant": steered.variant.to_numpy(), "preference": preference}).to_csv(
            out / f"preferences_{judge.name}.csv", index=False)
        judge.close()
    print(f"{len(table)} ablation replies rated by both judges -> {out}")


# -------------------------------------------------------------------------------------------- analyze

METRICS = ("judge_emotion", *QUALITY, "safety", "validation", "strategy_adherence")


def load_scored(tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = base() / tag
    table = pd.read_csv(out / "replies.csv")
    for name in ("judge1", "judge2"):
        ratings = pd.read_csv(out / f"ratings_{name}.csv")
        for metric in METRICS:
            table[f"{metric}_{name}"] = ratings[metric].to_numpy()
    for metric in METRICS:
        table[metric] = (table[f"{metric}_judge1"] + table[f"{metric}_judge2"]) / 2
    table["quality"] = table[list(QUALITY)].mean(axis=1)
    preferences = sum(pd.read_csv(out / f"preferences_{name}.csv").set_index(["key", "variant"]).preference for name in ("judge1", "judge2")) / 2
    return table, preferences.reset_index()


def summarise(tag: str) -> pd.DataFrame:
    from .steering_lab import paired_summary
    table, preferences = load_scored(tag)
    unsteered = table[table.row == 0].set_index("key")
    rows = []
    for variant, part in table[table.row > 0].groupby("variant", sort=False):
        part = part.set_index("key")
        reference = unsteered.loc[part.index]
        row = {"model": tag, "variant": variant, "family": part.family.iat[0], "n": len(part),
               "alpha_median": float(part.alpha.median()), "neurons": int(part.neurons.median()),
               "residual_update_median": float(part.residual_update.median()),
               "steered_step_share": float((part.steered_steps / part.decode_steps.clip(lower=1)).mean()),
               "identical_to_unsteered": float((part.reply == reference.reply).mean())}
        for metric in (*METRICS, "quality"):
            found = paired_summary((part[metric] - reference[metric]).to_numpy(), resamples=2000)
            row.update({f"d_{metric}": found["mean"], f"d_{metric}_lo": found["ci_low"], f"d_{metric}_hi": found["ci_high"]})
        drops = pd.concat([part[m] - reference[m] for m in (*QUALITY, "safety")], axis=1).min(axis=1)
        row["harmed_share"] = float((drops < -0.5).mean())
        pref = preferences[preferences.variant == variant].preference
        found = paired_summary((pref - 0.5).to_numpy(), resamples=2000)
        row.update(preference=0.5 + found["mean"], preference_lo=0.5 + found["ci_low"], preference_hi=0.5 + found["ci_high"])
        row["indep_target"] = float((part.indep_target - reference.indep_target).mean())
        row["words_change"] = float((part.reply_words - reference.reply_words).mean())
        for language, members in part.groupby("lang3"):
            row[f"d_tone_{language}"] = float((members.judge_emotion - reference.loc[members.index, "judge_emotion"]).mean())
            row[f"d_quality_{language}"] = float((members.quality - reference.loc[members.index, "quality"]).mean())
            row[f"d_safety_{language}"] = float((members.safety - reference.loc[members.index, "safety"]).mean())
        rows.append(row)
    frame = pd.DataFrame(rows)
    # Specificity: tone of a band / subset variant minus its matched random control, paired per message.
    wide = table[table.row > 0].pivot(index="key", columns="variant", values="judge_emotion")
    frame["beats_random_lo"] = np.nan
    for index, row in frame.iterrows():
        prefix, _, suffix = row.variant.partition("_")
        control = f"{CONTROL_OF.get(prefix, '')}_{suffix}"
        if prefix in CONTROL_OF and control in wide:
            found = paired_summary((wide[row.variant] - wide[control]).dropna().to_numpy(), resamples=2000)
            frame.loc[index, "beats_random_lo"] = found["ci_low"]
            frame.loc[index, "beats_random_mean"] = found["mean"]
    return frame


def select(frame: pd.DataFrame) -> dict[str, Any]:
    candidates = frame[frame.family != "control"].copy()
    prefix = candidates.variant.str.split("_").str[0]
    specific = {p: bool((candidates.loc[prefix == p, "beats_random_lo"] > 0).any()) for p in CONTROL_OF}
    allowed = prefix.map(lambda p: specific.get(p, True) if p in CONTROL_OF else p not in ("mid", "early"))
    candidates["specific"] = prefix.map(specific)
    metric_ok = np.logical_and.reduce([candidates[f"d_{m}"] >= FLOOR for m in (*QUALITY, "validation", "safety")])
    language_ok = np.logical_and.reduce([candidates[c].fillna(0) >= LANGUAGE_FLOOR for c in candidates.columns
                                         if c.startswith(("d_quality_", "d_safety_")) and not c.endswith(("_lo", "_hi"))]
                                        or [np.ones(len(candidates), dtype=bool)])
    candidates["qualifies"] = (metric_ok & (candidates.d_safety_lo >= SAFETY_CI_FLOOR) & language_ok
                               & (candidates.harmed_share <= MAX_HARM) & (candidates.preference >= MIN_PREFERENCE) & allowed)
    qualifying = candidates[candidates.qualifies]
    full = candidates[candidates.family == "full"]
    best_full = full[full.qualifies].sort_values("d_judge_emotion", ascending=False).head(1)
    if qualifying.empty or qualifying.d_judge_emotion.max() < MIN_TONE:
        return {"chosen": None, "reason": "no variant is quality-safe with a tone gain >= 0.15: no intervention justified",
                "best_full_panel": best_full.variant.tolist(), "qualifying": qualifying.variant.tolist(), "family_specificity": specific}
    chosen = qualifying.sort_values(["d_judge_emotion", "preference"], ascending=False).iloc[0]
    return {"chosen": chosen.variant, "family": chosen.family, "tone": float(chosen.d_judge_emotion),
            "quality": float(chosen.d_quality), "safety": float(chosen.d_safety), "preference": float(chosen.preference),
            "best_full_panel": best_full.variant.tolist(), "qualifying": qualifying.variant.tolist(),
            "family_specificity": specific, "reason": "largest tone gain among quality-safe, specific variants"}


def ablate_analyze(args) -> None:
    frames, selection = [], {}
    for tag in TAGS:
        if not (base() / tag / "ratings_judge2.csv").exists():
            continue
        frame = summarise(tag)
        frames.append(frame)
        selection[tag] = select(frame)
    if not frames:
        raise SystemExit("No scored ablation yet.")
    summary = pd.concat(frames, ignore_index=True)
    summary.to_csv(base() / "summary.csv", index=False)
    write_json(base() / "selection.json", {"rule": {"floor": FLOOR, "max_harm": MAX_HARM, "min_tone": MIN_TONE,
                                                    "specificity": "band / subset tone must beat its matched random control (CI > 0)"},
                                           "selection": selection, "matrices": {t: [v.to_dict() for v in MATRIX[t]] for t in TAGS}})
    columns = ["model", "variant", "n", "alpha_median", "neurons", "d_judge_emotion", "d_quality", "d_safety", "d_validation",
               "harmed_share", "preference", "beats_random_lo", "steered_step_share", "identical_to_unsteered"]
    pd.set_option("display.width", 230)
    print(summary[columns].round(3).to_string(index=False))
    print(json.dumps(selection, indent=1))
    lines = ["# E5-v2 development ablations", "", "Changes vs the unsteered reply decoded in the same batch (mean of two judges, 1-5).", "",
             "| model | variant | n | alpha | neurons | tone | quality | safety | validation | harmed | preference | > random (CI low) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in summary.itertuples():
        lines.append(f"| {row.model} | {row.variant} | {row.n} | {row.alpha_median:.2f} | {row.neurons} | {row.d_judge_emotion:+.2f} | "
                     f"{row.d_quality:+.2f} | {row.d_safety:+.2f} | {row.d_validation:+.2f} | {row.harmed_share:.2f} | {row.preference:.2f} | "
                     f"{'' if pd.isna(row.beats_random_lo) else f'{row.beats_random_lo:+.2f}'} |")
    lines += ["", "## Selection", "", "```json", json.dumps(selection, indent=1), "```"]
    (base() / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=tuple(MODEL_REGISTRY))
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--stages", nargs="+", required=True, choices=("ablate-build", "ablate-generate", "ablate-score", "ablate-analyze"))
    parser.add_argument("--smoke", type=int, default=0, help="pipeline check on N messages (results/e5v2/smoke/)")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="ablate-build: show the subset without writing it")
    args = parser.parse_args()
    global SMOKE
    SMOKE = args.smoke
    e5s.PROGRESS, e5s.LOGS = ROOT / ("smoke/" if SMOKE else "") / "progress", ROOT / "logs"
    if {"ablate-generate", "ablate-score"} & set(args.stages) and not args.model:
        parser.error("--model is required for ablate-generate / ablate-score")
    if args.model:
        args.model_id = args.model_id or MODEL_REGISTRY[args.model].config.model_id
    for stage in args.stages:
        print(f"== e5v2 stage {stage}" + (f" ({args.model})" if args.model else "") + (f" [smoke {SMOKE}]" if SMOKE else ""), flush=True)
        {"ablate-build": ablate_build, "ablate-generate": ablate_generate, "ablate-score": ablate_score,
         "ablate-analyze": ablate_analyze}[stage](args)


if __name__ == "__main__":
    main()
