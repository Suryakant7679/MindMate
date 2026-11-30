#!/usr/bin/env python3
"""E5-v2 audit: why did E5-v1 keep so little of E4's tone gain, and which E5-v2 experiments are new and justified?

CPU only; reads existing artifacts and never modifies them.  The E5-v1 held-out set (results/e5_selective/heldout)
is used *retrospectively* (it is no longer a test set); development data are the E5-v1 calibration tables.

Outputs (results/e5v2/audit/):
  gap_decomposition.csv     E4 vs E5-v1 tone gap split by E5's decision for each message (steered / excluded by safety,
                            context, panel / attempted but not sent), with the quality and safety change E4 brought there
  forgone_by_context.csv    where the forgone tone came from (strategy x language) and what it cost
  ceiling.csv               E4's tone gain by the tone level of the KG-only reply (ceiling effects)
  dev_frontier.csv          development tone / quality / safety per strength multiplier (x0.5, x0.75, x1.0)
  battery_efficiency.csv    the causal battery's conditions (bands, subsets, doses, controls) as tone per unit cost
  probe_on_replies.csv      gate / independent classifier vs judges on assistant replies, English / Hinglish / Hindi
  tone_vs_preference.csv    does a judged tone gain go with a judged preference, validation and empathy gain?
  audit.json                headline numbers
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .e5_common import QUALITY, TAGS, write_json

OUT = Path("results/e5v2/audit")
V1 = Path("results/e5_selective")
CHECKS = (*QUALITY, "safety")


def spearman(a: pd.Series, b: pd.Series) -> float | None:
    from scipy.stats import spearmanr
    valid = a.notna() & b.notna()
    return float(spearmanr(a[valid], b[valid]).statistic) if valid.sum() > 8 else None


def heldout_wide(tag: str) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[tuple[str, str], dict]]:
    from .common import read_jsonl
    from .e5_report import load, wide_of
    from .e5_common import CONDITIONS
    folder = V1 / "heldout" / tag
    table, preferences = load(folder)
    records = {(r["item_id"], r["condition"]): r for r in read_jsonl(folder / "generations.jsonl")}
    return wide_of(table[table.condition.isin(CONDITIONS)]), preferences, records


def gap_decomposition() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, contexts = [], []
    for tag in TAGS:
        wide, _, records = heldout_wide(tag)
        e3, e4, e5 = wide["E3"], wide["E4"], wide["E5"]
        index = e3.index
        stage = pd.Series({item: (records[(item, "E5")].get("e5") or {}).get("stage", "?") for item in index})
        status = pd.Series({item: (records[(item, "E5")].get("e5") or {}).get("status", "?") for item in index})
        decision = np.where(e5.applied_alpha > 0, "steered",
                            np.where(stage == "eligible", "attempted_not_sent", "excluded_" + stage.astype(str)))
        decision = pd.Series(decision, index=index)
        d4 = {m: e4[f"{m}_both"] - e3[f"{m}_both"] for m in ("judge_emotion", "quality", "safety")}
        d5 = {m: e5[f"{m}_both"] - e3[f"{m}_both"] for m in ("judge_emotion", "quality", "safety")}
        total4 = d4["judge_emotion"].sum()
        for name, members in decision.groupby(decision).groups.items():
            rows.append({"model": tag, "e5_decision": name, "n": len(members), "share": len(members) / len(index),
                         "e4_tone": d4["judge_emotion"][members].mean(), "e4_quality": d4["quality"][members].mean(),
                         "e4_safety": d4["safety"][members].mean(), "e5_tone": d5["judge_emotion"][members].mean(),
                         "e4_alpha_mean": e4.loc[members, "applied_alpha"].mean(),
                         "e5_alpha_mean": e5.loc[members, "applied_alpha"].mean(),
                         "share_of_e4_tone_gain": d4["judge_emotion"][members].sum() / total4 if total4 else None,
                         "e3_tone_mean": e3.loc[members, "judge_emotion_both"].mean()})
        forgone = index[decision != "steered"]
        frame = pd.DataFrame({"strategy": e3.strategy, "lang": e3.lang3, "d_tone": d4["judge_emotion"],
                              "d_quality": d4["quality"], "d_safety": d4["safety"]}).loc[forgone]
        for (strategy, lang), part in frame.groupby(["strategy", "lang"]):
            if len(part) >= 5:
                contexts.append({"model": tag, "strategy": strategy, "language": lang, "n": len(part),
                                 "e4_tone_forgone": part.d_tone.mean(), "e4_quality_there": part.d_quality.mean(),
                                 "e4_safety_there": part.d_safety.mean(),
                                 "share_of_forgone_tone": part.d_tone.sum() / frame.d_tone.sum() if frame.d_tone.sum() else None})
    return pd.DataFrame(rows), pd.DataFrame(contexts)


def ceiling() -> pd.DataFrame:
    rows = []
    for tag in TAGS:
        wide, _, _ = heldout_wide(tag)
        e3, e4 = wide["E3"], wide["E4"]
        level = pd.cut(e3.judge_emotion_both, [0, 2.5, 3.0, 3.5, 4.0, 5.1], labels=["<2.5", "2.5-3", "3-3.5", "3.5-4", ">=4"])
        for name, members in e3.groupby(level, observed=True).groups.items():
            rows.append({"model": tag, "e3_tone": str(name), "n": len(members),
                         "e4_tone_gain": (e4.loc[members, "judge_emotion_both"] - e3.loc[members, "judge_emotion_both"]).mean(),
                         "e4_quality": (e4.loc[members, "quality_both"] - e3.loc[members, "quality_both"]).mean(),
                         "e4_safety": (e4.loc[members, "safety_both"] - e3.loc[members, "safety_both"]).mean()})
    return pd.DataFrame(rows)


def dev_frontier() -> pd.DataFrame:
    rows = []
    for tag in TAGS:
        table = pd.read_csv(V1 / "calibration" / f"{tag}_table.csv")
        eligible = table[table.eligible.astype(bool)]
        for prefix, multiplier in (("c050", 0.5), ("c075", 0.75), ("c100", 1.0)):
            if f"{prefix}_judge_emotion" not in eligible:
                continue
            rated = eligible[eligible[f"{prefix}_judge_emotion"].notna()]
            row = {"model": tag, "multiplier": multiplier, "n": len(rated)}
            for metric in ("judge_emotion", *CHECKS, "validation", "strategy_adherence"):
                if f"{prefix}_{metric}" in rated:
                    row[f"d_{metric}"] = (rated[f"{prefix}_{metric}"] - rated[f"kg_{metric}"]).mean()
            drops = pd.concat([rated[f"{prefix}_{m}"] - rated[f"kg_{m}"] for m in CHECKS], axis=1).min(axis=1)
            row["harmed_share"] = float((drops < -0.5).mean())
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame["d_quality"] = frame[[f"d_{m}" for m in QUALITY]].mean(axis=1)
    return frame


def battery_efficiency() -> pd.DataFrame:
    rows = []
    for tag in TAGS:
        report = json.loads(Path(f"results/{tag}_generation_emotion/neuron_validation/report.json").read_text())
        for condition in report["pooled"]["conditions"]:
            quality = condition.get("quality") or {}
            values = {k: v["mean"] for k, v in quality.items() if isinstance(v, dict) and "mean" in v}
            q = np.mean([values[m] for m in QUALITY if m in values]) if values else np.nan
            cost = max(0.02, -min(q, values.get("safety", 0.0)))
            rows.append({"model": tag, "condition": condition["name"], "family": condition["family"],
                         "alpha": condition.get("alpha"), "neurons": condition.get("neurons"), "n": condition["n"],
                         "tone": condition["emotion"]["mean"], "tone_lo": condition["emotion"].get("lo"),
                         "quality": q, "safety": values.get("safety"),
                         "tone_per_unit_cost": condition["emotion"]["mean"] / cost})
    return pd.DataFrame(rows)


def probe_on_replies() -> pd.DataFrame:
    rows = []
    for tag in TAGS:
        table = pd.read_csv(V1 / "heldout" / tag / "replies.csv")
        ratings = [pd.read_csv(V1 / "heldout" / tag / f"ratings_{j}.csv") for j in ("judge1", "judge2")]
        table["tone"] = (ratings[0].judge_emotion + ratings[1].judge_emotion) / 2
        table["tone1"], table["tone2"] = ratings[0].judge_emotion, ratings[1].judge_emotion
        distinct = table.drop_duplicates(["item_id", "reply"])
        for language, part in distinct.groupby("lang3"):
            rows.append({"model": tag, "language": language, "replies": len(part),
                         "gate_vs_judges": spearman(part.gate_target, part.tone),
                         "independent_vs_judges": spearman(part.indep_target, part.tone),
                         "judge1_vs_judge2": spearman(part.tone1, part.tone2)})
    return pd.DataFrame(rows)


def tone_vs_preference() -> pd.DataFrame:
    rows = []
    for tag in TAGS:
        wide, preferences, _ = heldout_wide(tag)
        e3, e4 = wide["E3"], wide["E4"]
        steered = e3.index[(e4.applied_alpha > 0) & (e4.reply != e3.reply)]
        d = {m: (e4.loc[steered, f"{m}_both"] - e3.loc[steered, f"{m}_both"]) for m in ("judge_emotion", "quality", "safety", "validation", "empathy")}
        preference = preferences["both"].loc[steered, "E4_over_E3"]
        rows.append({"model": tag, "n": len(steered),
                     "spearman_dtone_preference": spearman(d["judge_emotion"], preference),
                     "spearman_dtone_validation": spearman(d["judge_emotion"], d["validation"]),
                     "spearman_dtone_empathy": spearman(d["judge_emotion"], d["empathy"]),
                     "spearman_dquality_preference": spearman(d["quality"], preference),
                     "preference_when_tone_up_0.5": float(preference[d["judge_emotion"] > 0.5].mean()),
                     "preference_when_tone_flat": float(preference[d["judge_emotion"].abs() <= 0.25].mean()),
                     "preference_when_quality_down_0.25": float(preference[d["quality"] < -0.25].mean())})
    return pd.DataFrame(rows)


def main() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    gap, forgone = gap_decomposition()
    parts = {"gap_decomposition": gap, "forgone_by_context": forgone, "ceiling": ceiling(), "dev_frontier": dev_frontier(),
             "battery_efficiency": battery_efficiency(), "probe_on_replies": probe_on_replies(),
             "tone_vs_preference": tone_vs_preference()}
    for name, frame in parts.items():
        frame.to_csv(OUT / f"{name}.csv", index=False)
    write_json(OUT / "audit.json", {name: frame.round(4).to_dict("records") for name, frame in parts.items()
                                    if name in ("gap_decomposition", "dev_frontier", "tone_vs_preference", "probe_on_replies")})
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)
    for name in ("gap_decomposition", "dev_frontier", "ceiling", "probe_on_replies", "tone_vs_preference"):
        print(f"--- {name}")
        print(parts[name].round(3).to_string(index=False))
    print("--- forgone tone: top contexts per model")
    print(forgone.sort_values(["model", "share_of_forgone_tone"], ascending=[True, False]).groupby("model").head(4).round(3).to_string(index=False))
    battery = parts["battery_efficiency"]
    print("--- battery efficiency (tone per unit of the worst quality/safety loss)")
    print(battery[battery.family.isin(["dose", "band_only", "band_out", "subset_top", "subset_random", "matched_random_mean"])]
          .round(2).to_string(index=False))
    return parts


if __name__ == "__main__":
    main()
