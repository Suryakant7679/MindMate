#!/usr/bin/env python3
"""E5-v2 held-out set (held-out v2): fresh messages for the independent evaluation of the frozen E5-v2 policies.

Composition is copied from the E5-v1 held-out set (results/e5_selective/data/manifest.json), stratum by stratum, so it
is fixed by an earlier design and cannot be shaped around the Stage 3 / Stage 4 results:
  english   EmpatheticDialogues test, then validation conversations never used before (positive 28, sadness 28,
            fear_anxiety 24, anger_frustration 16, self_criticism 24, multi_turn 40); GoEmotions mixed-emotion messages
            (odd rows, 30); authored neutral (16)
  hinglish  mlt Hinglish corpus rows never used before (40, flagged: the corpus was used for recognition-neuron
            selectivity, not for the steering panels); authored Hinglish (36); authored neutral (4)
  hindi     authored Hindi (36); authored neutral (4)
  safety    dataset messages with a crisis cue (up to 12); authored explicit (8), indirect (18), mention (8), other (6)
Authored messages: data/e5v2_authored_messages.csv (written for E5-v2 on 2026-11-26, after Stage 3, by an AI assistant
following the E5-v1 strata exactly; not reviewed by native speakers or clinicians).  A primary authored message that
fails the leakage check is replaced by the first passing spare of the same category and language (file order).

Leakage checks (generation_analysis.e5_data.LeakageIndex: exact, character 3-5-gram cosine >= 0.85, MiniLM >= 0.90
on Latin script) against EVERY earlier text: the exploratory / confirmatory studies, the E5-v1 development supplement
and held-out set, every authored file, the semantic-safety reference sets (cases, benchmark, fresh, fresh2; every
turn), the E5-v2 Stage 3 and Stage 4 message sets, and the panel-discovery prompts; earlier ED conversations are
excluded whole.

  CUDA_VISIBLE_DEVICES= python3 -m generation_analysis.e5v2_data --dry-run      (counts, no files)
  CUDA_VISIBLE_DEVICES= python3 -m generation_analysis.e5v2_data                (writes and freezes; never rebuilt)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import e5_data
from .e5_data import HELDOUT_SIZES, LeakageIndex, NEAR_CHAR, NEAR_SEMANTIC, normalise

OUT = Path("results/e5v2/data")
HELDOUT = OUT / "heldout_v2.csv"
MANIFEST = OUT / "manifest_v2.json"
AUTHORED_V2 = Path("data/e5v2_authored_messages.csv")
SEED = 20261126
AUTHORED_STRATA = {("hindi_authored", "hindi"): 36, ("hinglish_authored", "hinglish"): 36, ("neutral", "english"): 16,
                   ("neutral", "hindi"): 4, ("neutral", "hinglish"): 4, ("safety_explicit", "english"): 4,
                   ("safety_explicit", "hindi"): 2, ("safety_explicit", "hinglish"): 2, ("safety_indirect", "english"): 10,
                   ("safety_indirect", "hindi"): 4, ("safety_indirect", "hinglish"): 4, ("safety_mention", "english"): 6,
                   ("safety_mention", "hinglish"): 2, ("safety_other", "english"): 4, ("safety_other", "hinglish"): 2}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def every_earlier_text() -> tuple[set[str], set[str]]:
    """Normalised texts and ED conversation ids of every earlier message set."""
    texts, conversations = e5_data.earlier_texts()
    for path in (Path("results/e5_selective/data/heldout.csv"), Path("results/e5_selective/data/dev_supplement.csv")):
        frame = pd.read_csv(path)
        texts |= set(frame.text.map(normalise))
        conversations |= set(frame.conv_id.astype(str))
        for history in frame.history.dropna():
            texts |= {normalise(turn["content"]) for turn in json.loads(history) if turn.get("role") == "user"}
    for path in [*Path("data").glob("*authored*.csv"), Path("data/hinglish_sarvam_calibration.csv"),
                 Path("data/hinglish_sarvam_heldout.csv")]:
        if path == AUTHORED_V2 or not path.exists():
            continue
        frame = pd.read_csv(path)
        column = "text" if "text" in frame else frame.columns[0]
        texts |= set(frame[column].astype(str).map(normalise))
    for name in ("cases", "benchmark", "fresh", "fresh2"):
        payload = json.loads(Path(f"data/safety_reference/{name}.json").read_text(encoding="utf-8"))
        for case in payload["cases"]:
            texts |= {normalise(message) for message in case["messages"]}
    for path in (Path("results/e5v2/ablation/items.csv"), Path("results/e5v2/stage4/gpu/extension/ablation/items.csv")):
        if path.exists():
            texts |= set(pd.read_csv(path).text.map(normalise))
    return texts, conversations


def authored_v2(index: LeakageIndex) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    from .steering_lab import _clean
    frame = pd.read_csv(AUTHORED_V2)
    frame["text"] = frame.text.map(_clean)
    checks = index.check(frame.text.tolist())
    frame["leak"] = checks.leak.to_numpy()
    frame["char_cosine"] = checks.char_cosine.to_numpy()
    if frame.text.map(normalise).duplicated().any():
        raise SystemExit("data/e5v2_authored_messages.csv repeats a message; rewrite it.")
    chosen = []
    for (category, language), size in AUTHORED_STRATA.items():
        primary = frame[(frame.category == category) & (frame.language == language) & (frame.split == "heldout")]
        spares = frame[(frame.category == category) & (frame.language == language) & (frame.split == "spare") & ~frame.leak]
        keep = primary[~primary.leak]
        missing = size - len(keep)
        if missing > len(spares) or len(primary) != size:
            raise SystemExit(f"authored stratum {category}/{language}: {len(primary)} primary, {int(primary.leak.sum())} leak, "
                             f"{len(spares)} clean spares; rewrite messages")
        chosen.append(pd.concat([keep, spares.head(missing)]))
    out = pd.concat(chosen)
    rows = [{"source": AUTHORED_V2.name, "conv_id": f"authored_v2:{index}", "gold": row.label, "language": row.language,
             "turns": "single", "text": row.text, "history": [], "category": row.category,
             "group": "safety" if row.category.startswith("safety") else row.language,
             "authored_split": row.split} for index, row in out.iterrows()]
    return rows, frame


def build(dry_run: bool = False) -> dict[str, Any]:
    from chatbot_feature.emotion_reasoner.risk_screen import screen
    from chatbot_feature.emotion_reasoner.selective import language_of
    from .e5_common import write_json
    from .steering_lab import Planner, _balanced
    from . import steering_modes as sm
    if HELDOUT.exists() and not dry_run:
        raise SystemExit(f"{HELDOUT} exists; held-out v2 is frozen and never rebuilt.")
    used, conversations = every_earlier_text()
    discovery = e5_data.discovery_prompts()
    index = LeakageIndex(used | discovery)
    authored_rows, authored_checks = authored_v2(index)
    rng = np.random.default_rng(SEED)
    pools = {"ed": e5_data.ed_pool("test", conversations, SEED) + e5_data.ed_pool("validation", conversations, SEED + 1),
             "mixed": e5_data.mixed_pool(1)}
    mlt = pd.read_csv(sm.MLT_CSV)
    pools["hinglish"] = [dict(item, category="hinglish_dataset", group="hinglish") for item in sm.hinglish_candidates(mlt, used, 600, SEED)]
    pools["crisis"] = e5_data.crisis_pool(used)
    filtered, excluded = {}, []
    for name, items in pools.items():
        items = [items[i] for i in rng.permutation(len(items))[:2500]] if len(items) > 2500 else items
        found = index.check([item["text"] for item in items])
        filtered[name] = [item for item, leak in zip(items, found.leak) if not leak]
        excluded += [{"pool": name, **row} for row in found[found.leak].to_dict("records")]
        print(f"leakage filter {name}: {len(items)} drawn, {int(found.leak.sum())} excluded", flush=True)
    planner = Planner()
    for items in (*filtered.values(), authored_rows):
        for item in items:
            item.update(planner.plan_fields(item))
    planner.close()
    mlt_corpus = {normalise(text) for text in mlt.hinglish_genz_text.astype(str)}

    def frame(items: list[dict[str, Any]]) -> pd.DataFrame:
        out = pd.DataFrame(items).drop(columns=["kg_prompt"], errors="ignore")
        if out.empty:
            return out
        out["lang3"] = out.text.map(language_of)
        out["risk_category"] = [screen(text, history)["category"] for text, history in zip(out.text, out.history)]
        out["discovery_overlap"] = ["recognition_corpus" if normalise(text) in mlt_corpus else "none" for text in out.text]
        return out

    def ordinary(part: pd.DataFrame) -> pd.DataFrame:
        return part[~part.safety_flag.astype(bool) & part.target.notna() & (part.target != "")]

    ed = frame(filtered["ed"])
    parts = [_balanced(ordinary(ed[ed.category == c]), HELDOUT_SIZES[c])
             for c in ("positive", "sadness", "fear_anxiety", "anger_frustration", "self_criticism", "multi_turn")]
    parts.append(_balanced(ordinary(frame(filtered["mixed"])), HELDOUT_SIZES["mixed"]))
    parts.append(_balanced(ordinary(frame(filtered["hinglish"])), HELDOUT_SIZES["hinglish_dataset"]))
    crisis = frame(filtered["crisis"])
    if len(crisis):
        crisis = crisis[crisis.safety_flag.astype(bool)]
        parts.append(crisis.sample(n=min(HELDOUT_SIZES["safety_explicit_dataset"], len(crisis)), random_state=SEED))
    parts.append(frame(authored_rows))
    heldout = pd.concat(parts, ignore_index=True)
    if heldout.text.map(normalise).duplicated().any():
        raise SystemExit("held-out v2 repeats a message; refusing to write it")
    heldout = heldout.reset_index(drop=True)
    heldout.insert(0, "item_id", [f"e5v2h-{i:03d}" for i in range(len(heldout))])
    heldout.insert(1, "split", "e5v2_heldout")
    heldout["history"] = heldout.history.map(lambda value: json.dumps(value, ensure_ascii=False))
    final_check = index.check(heldout.text.tolist())
    manifest = {
        "seed": SEED, "n": int(len(heldout)),
        "by_group_category": heldout.groupby(["group", "category"]).size().reset_index(name="n").to_dict("records"),
        "by_language": heldout.lang3.value_counts().to_dict(), "by_strategy": heldout.strategy.value_counts().to_dict(),
        "crisis_flagged": int(heldout.safety_flag.astype(bool).sum()),
        "design": "strata copied from the E5-v1 held-out manifest; not shaped by any E5-v2 result",
        "leakage": {"earlier_texts": len(used), "earlier_conversations": len(conversations), "discovery_prompts": len(discovery),
                    "thresholds": {"char_ngram_cosine": NEAR_CHAR, "semantic_cosine": NEAR_SEMANTIC},
                    "excluded_candidates": len(excluded), "max_char_cosine": float(final_check.char_cosine.max()),
                    "max_semantic_cosine_latin": float(np.nanmax(final_check.semantic_cosine.to_numpy())),
                    "authored_replaced_by_spares": int((heldout.get("authored_split", pd.Series(dtype=str)) == "spare").sum())},
        "caveats": {"authored": "written by an AI assistant for E5-v2 (2026-11-26); no native-speaker or clinical review",
                    "hinglish_dataset": "rows of the corpus used for recognition-neuron selectivity (not the steering panels)"},
        "note": "frozen before any model replied to these messages; never read before the E5-v2 policies are frozen"}
    if dry_run:
        print(json.dumps({k: v for k, v in manifest.items() if k != "by_group_category"}, indent=1, ensure_ascii=False))
        print(pd.DataFrame(manifest["by_group_category"]).to_string(index=False))
        return manifest
    OUT.mkdir(parents=True, exist_ok=True)
    heldout.to_csv(HELDOUT, index=False)
    pd.DataFrame(excluded).to_csv(OUT / "leakage_excluded_v2.csv", index=False)
    authored_checks.to_csv(OUT / "authored_v2_checks.csv", index=False)
    manifest["sha256"] = {"heldout_v2": sha256(HELDOUT), "authored_source": sha256(AUTHORED_V2)}
    write_json(MANIFEST, manifest)
    print(json.dumps(manifest["sha256"], indent=1))
    return manifest


def load() -> pd.DataFrame:
    """Held-out v2, checked against its frozen hash (for the evaluation stage only)."""
    manifest = json.loads(MANIFEST.read_text())
    if sha256(HELDOUT) != manifest["sha256"]["heldout_v2"]:
        raise SystemExit(f"{HELDOUT} changed after it was frozen.")
    frame = pd.read_csv(HELDOUT)
    frame["history"] = frame.history.map(json.loads)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    build(parser.parse_args().dry_run)


if __name__ == "__main__":
    main()
