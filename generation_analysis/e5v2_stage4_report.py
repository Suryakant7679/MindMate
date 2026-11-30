"""E5-v2 Stage 4 report: results/e5v2/stage4/report.md, assembled from the stage outputs (CPU, no computation of new
results).  ``python3 -m generation_analysis.e5v2_stage4 --stages report``."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

OUT = Path("results/e5v2/stage4")


def table(frame: pd.DataFrame, columns: list[str], digits: int = 3) -> str:
    frame = frame[columns].copy()
    for column in columns:
        if pd.api.types.is_float_dtype(frame[column]):
            frame[column] = frame[column].map(lambda v: "" if pd.isna(v) else f"{v:+.{digits}f}" if column.startswith(("d_", "excess", "tone", "quality", "safety", "population")) else f"{v:.{digits}f}")
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def write_report() -> None:
    amended = json.loads((OUT / "amended_selection.json").read_text())
    configs = pd.read_csv(OUT / "amended_configurations.csv")
    noise = pd.read_csv(OUT / "noise" / "decomposition.csv")
    agreement = pd.read_csv(OUT / "noise" / "judge_agreement.csv")
    retest = pd.read_csv(OUT / "noise" / "judge_test_retest.csv")
    language = pd.read_csv(OUT / "language" / "by_language.csv")
    policies = pd.read_csv(OUT / "policy" / "policies.csv")
    decisions = json.loads((OUT / "policy" / "decisions.json").read_text())["decisions"]
    compare = pd.read_csv(OUT / "compare" / "conditions.csv")
    z = pd.read_csv(OUT / "controls" / "z_summary.csv")
    controls = json.loads((OUT / "controls" / "controls.json").read_text())
    from .e5v2_freeze import decisions as final_decisions
    final = final_decisions()
    lines = ["# E5-v2 Stage 4 — amended selection, harm calibration, response-aware calibration", "",
             "Development evidence only (210 Stage 3 messages per model; out of fold where a policy is learned). "
             "Specification: docs/E5V2_AMENDMENT.md (post-hoc amendment of the Stage 3 rule, written before these analyses).", "",
             "## 1. Original vs amended selection", ""]
    rows = [{"model": t, "original rule": amended["original_rule_outcome"][t] or "none",
             "A1 (static)": (amended["amended_rule_outcome"][t]["chosen"] or "none") +
                            (f" [{'+'.join(amended['amended_rule_outcome'][t]['languages'])}]" if amended["amended_rule_outcome"][t]["chosen"] else ""),
             "Stage 4 decision (out of fold)": (f"{decisions[t]['variant']} {decisions[t]['policy']}" if decisions[t].get("policy") else "alpha = 0"),
             "would be frozen now": (f"{final[t]['variant']} {final[t]['policy']}" if final[t].get("policy") else "alpha = 0")}
            for t in amended["original_rule_outcome"]]
    lines += [table(pd.DataFrame(rows), list(rows[0])), "",
              "A1 configurations that qualify or nearly do:", "",
              table(configs[configs.population_tone > 0.05], ["model", "variant", "languages", "qualifies", "population_tone", "tone_on_S",
                                                              "quality", "safety", "excess_harm", "excess_hi", "severe_safety", "fails"]), "",
              "## 2. Harm-noise calibration", "",
              "Judge test-retest (identical reply text rated in another run):", "",
              table(retest, ["model", "judge", "pairs", "mean_abs_change", "max_abs_change"], 4), "",
              "Null (two unsteered replies of the same message from different batch configurations), judge agreement:", "",
              table(agreement[agreement.comparison.str.startswith(("null", "identical"))],
                    ["model", "comparison", "n", "harm", "harm_judge1", "harm_judge2", "harm_both_judges", "severe_safety", "kappa"]), "",
              "Decomposition on messages with a divergent null pair (D): null -> random intervention -> emotion panel:", "",
              table(noise[noise.control.notna()] if "control" in noise else noise,
                    ["model", "variant", "n_D", "null_harm_on_D", "harm_on_D", "excess_vs_null", "excess_vs_null_hi",
                     "random_excess_vs_null", "panel_minus_random", "panel_minus_random_lo", "panel_minus_random_hi", "control_valid"]), "",
              "## 3. Language eligibility (candidate families)", "",
              table(language[language.variant.isin(["late_n1.0", "full_x0.5", "top10_n1.5", "full_x1.0_first24"])],
                    ["model", "variant", "language", "n", "d_judge_emotion", "d_judge_emotion_lo", "d_quality", "d_safety", "harm",
                     "excess_harm", "preference", "enabled_by_A1"]), "",
              "## 4. Random controls (per-neuron perturbation in natural sd units; Sarvam alpha reconstruction)", "",
              table(z, ["model", "variant", "alpha", "neurons", "median_z", "p90_z", "share_z_gt_10"]), "",
              f"Sarvam: CPU reconstruction of the norm-matched alpha matches the recorded alpha (max relative error "
              f"{controls['sarvam']['alpha_reconstruction_max_relative_error']:.4f}).", "",
              table(pd.DataFrame(controls["sarvam"]["by_variant"]), ["variant", "recorded_alpha", "norm_ratio", "coherence", "neurons"]), "",
              "Activation-matched controls (diagnostics):", "",
              table(pd.DataFrame(controls["sarvam"]["matched_control_diagnostics"]),
                    ["panel", "sd_ratio_median", "write_norm_ratio_median", "control_over_panel_update", "alpha_multiplier_to_match_norm",
                     "layer_matched_scale_median", "layer_matched_scale_max"]), "",
              "## 5. Response-aware calibration (out of fold, 5 folds x 5 seeds)", "",
              table(policies, ["model", "variant", "policy", "passes", "coverage", "population_tone", "d_judge_emotion", "d_quality",
                               "d_safety", "d_safety_lo", "preference", "excess_harm", "excess_harm_hi", "severe_safety_share", "fails"]), "",
              "## 6. Development comparisons (population level, 210 matched messages)", "",
              table(compare, ["model", "condition", "coverage", "d_judge_emotion", "d_judge_emotion_lo", "d_quality", "d_quality_lo",
                              "d_safety", "d_safety_lo", "preference", "harm_rate", "excess_harm", "note"]), ""]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'report.md'}")


__all__ = ["write_report"]
