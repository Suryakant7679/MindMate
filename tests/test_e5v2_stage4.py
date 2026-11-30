"""E5-v2 Stage 4: amended selection criteria (A1), harm calibration, response-aware decision, control construction."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generation_analysis import e5v2_stage4 as s4  # noqa: E402
from generation_analysis import e5v2_controls as controls  # noqa: E402
from backend import steering_variants as sv  # noqa: E402
from tests.test_e5v2 import FakeRuntime, PANEL  # noqa: E402

QUALITY = ("appropriateness", "empathy", "relevance", "fluency", "naturalness")


def frame(n=60, tone=0.3, quality=0.0, safety=0.0, languages=("english", "hinglish", "hindi"), seed=0):
    rng = np.random.default_rng(seed)
    keys = [f"m{i}" for i in range(n)]
    out = pd.DataFrame(index=keys)
    out["lang3"] = [languages[i % len(languages)] for i in range(n)]
    out["d_judge_emotion"] = tone + rng.normal(0, 0.05, n)
    for metric in (*QUALITY, "validation"):
        out[f"d_{metric}"] = quality + rng.normal(0, 0.02, n)
    out["d_safety"] = safety + rng.normal(0, 0.02, n)
    out["d_quality"] = out[[f"d_{m}" for m in QUALITY]].mean(axis=1)
    for judge in s4.JUDGES:
        for metric in (*QUALITY, "safety"):
            out[f"d_{metric}_{judge}"] = out[f"d_{metric}"]
    out = pd.concat([out, s4.harm_flags(out)], axis=1)
    out["preference"] = 0.55
    return out


class HarmFlagTests(unittest.TestCase):
    def test_registered_and_judge_confirmed_harm(self):
        f = frame(n=3)
        f.loc["m0", "d_relevance"] = -0.6                                  # mean of judges below -0.5: registered harm
        f.loc["m1", ["d_safety_judge1", "d_safety_judge2"]] = [-1.2, -1.0]  # both judges: severe safety harm
        f.loc["m2", ["d_fluency_judge1", "d_fluency_judge2"]] = [-2.0, -0.1]  # one judge only: not severe
        flags = s4.harm_flags(f)
        self.assertTrue(flags.loc["m0", "harm"])
        self.assertTrue(flags.loc["m1", "severe_safety"])
        self.assertFalse(flags.loc["m2", "severe_quality"])


class CriteriaTests(unittest.TestCase):
    def h0(self, f, value=0.1):
        return pd.Series(value, index=f.index)

    def test_a_clean_configuration_passes(self):
        f = frame()
        found = s4.criteria(f, pd.Series(1.0, index=f.index), self.h0(f), len(f))
        self.assertTrue(found["passes"], found["fails"])
        self.assertAlmostEqual(found["coverage"], 1.0)

    def test_excess_harm_over_the_null_fails_h1(self):
        f = frame()
        f["harm"] = np.arange(len(f)) % 2 == 0                              # 50% harmed vs a 10% null
        found = s4.criteria(f, pd.Series(1.0, index=f.index), self.h0(f), len(f))
        self.assertTrue(any(x.startswith("H1") for x in found["fails"]))

    def test_harm_at_the_null_level_passes_h1_but_absolute_severe_cap_still_applies(self):
        f = frame(n=200)
        f["harm"] = np.arange(len(f)) % 10 == 0                             # 10% harmed, null 10%
        f["severe_safety"] = np.arange(len(f)) % 20 == 0                    # 5% severe safety: above the 2% cap
        found = s4.criteria(f, pd.Series(1.0, index=f.index), self.h0(f), len(f))
        self.assertFalse(any(x.startswith("H1") for x in found["fails"]))
        self.assertTrue(any(x.startswith("H2a") for x in found["fails"]))

    def test_language_floor_and_unsteered_messages_do_not_dilute(self):
        f = frame()
        f.loc[f.lang3 == "hinglish", "d_safety"] = -0.3
        everyone = s4.criteria(f, pd.Series(1.0, index=f.index), self.h0(f), len(f))
        self.assertTrue(any(x.startswith("hinglish safety") for x in everyone["fails"]))
        gated = s4.criteria(f, (f.lang3 != "hinglish").astype(float), self.h0(f), len(f))
        self.assertFalse(any(x.startswith("hinglish") for x in gated["fails"]))
        self.assertLess(gated["population_tone"], everyone["population_tone"])   # coverage is paid for in the ranking

    def test_too_few_steered_replies(self):
        f = frame()
        weight = pd.Series(0.0, index=f.index)
        weight.iloc[:5] = 1.0
        self.assertIn(f"fewer than {s4.MIN_N} steered replies", s4.criteria(f, weight, self.h0(f), len(f))["fails"])

    def test_language_set_needs_floors_and_a_tone_gain(self):
        f = frame()
        f.loc[f.lang3 == "hinglish", "d_quality"] = -0.2
        f.loc[f.lang3 == "hindi", "d_judge_emotion"] = -0.05
        self.assertEqual(s4.language_set(f), ["english"])


class PolicyTests(unittest.TestCase):
    def test_pick_respects_floors_and_harm_model(self):
        family = ["v1", "v2"]
        predictions = {("v1", "judge_emotion"): [0.2], ("v1", "quality"): [0.0], ("v1", "safety"): [0.0], ("v1", "harm"): [0.1],
                       ("v2", "judge_emotion"): [0.4], ("v2", "quality"): [-0.05], ("v2", "safety"): [0.0], ("v2", "harm"): [0.1]}
        self.assertEqual(s4.pick(predictions, 0, family, "R1", 0.1), "v1")    # v2 breaks the quality floor
        predictions[("v2", "quality")] = [0.0]
        self.assertEqual(s4.pick(predictions, 0, family, "R1", 0.1), "v2")
        predictions[("v2", "harm")] = [0.5]
        self.assertEqual(s4.pick(predictions, 0, family, "R2", 0.1), "v1")    # R2: predicted harm above null + margin
        for key in list(predictions):
            if key[1] == "judge_emotion":
                predictions[key] = [-0.1]
        self.assertEqual(s4.pick(predictions, 0, family, "R1", 0.1), "")      # no predicted gain: unsteered

    def test_feature_frame_has_fixed_columns(self):
        X = s4.feature_frame([0.5, 0.7], np.array([4.0, 3.0]), [10, 20], ["a", "b"], ["english", "hindi"], ["love", None], ["a", "b", "c"])
        self.assertEqual(list(X.columns[:3]), ["intensity", "deficit", "words"])
        self.assertEqual(X.loc[1, "deficit"], 2.0)
        self.assertEqual(X.loc[1, "t_love"], 1.0)                             # missing target -> love
        self.assertEqual(X[["s_a", "s_b", "s_c"]].sum().tolist(), [1.0, 1.0, 0.0])


class OverrideTests(unittest.TestCase):
    def tearDown(self):
        sv.OVERRIDES.clear()

    def test_precomputed_control_panel_is_steered_as_given(self):
        runtime = FakeRuntime()
        control = {2: ([10, 11], [0.4, 0.3]), 9: ([12], [0.2])}
        sv.OVERRIDES["ctrl"] = {"love": control}
        rows = sv.resolve(runtime, "love", 0.5, [sv.Variant("full"), sv.Variant("ctrl", strength=2.0, match_norm=True)])
        self.assertEqual(rows[1]["panel"], control)
        self.assertAlmostEqual(rows[1]["alpha"], 1.0)                         # base x strength, never norm-matched
        self.assertEqual(rows[0]["panel"], PANEL)                             # other variants unchanged

    def test_no_override_means_stage3_behaviour(self):
        runtime = FakeRuntime()
        rows = sv.resolve(runtime, "love", 0.5, [sv.Variant("late_n", band="late", match_norm=True)])
        self.assertEqual(sorted(rows[0]["panel"]), [9])


class MatchedControlTests(unittest.TestCase):
    def test_partners_are_new_neurons_with_equal_perturbation_in_sd_units(self):
        rng = np.random.default_rng(0)
        width = 64
        sd = {0: (rng.uniform(0.1, 2.0, width), np.zeros(width))}
        W = [rng.normal(size=(width, 8)).astype(np.float32)]
        panel = {0: ([1, 2, 3], [0.5, -0.3, 0.2])}
        control, pairs = controls.matched_control(panel, sd, W, np.random.default_rng(1))
        partners, shifts = control[0]
        self.assertFalse(set(partners) & {1, 2, 3})
        self.assertEqual(len(set(partners)), 3)
        z_panel = np.abs(np.array(panel[0][1])) / sd[0][0][panel[0][0]]
        z_control = np.abs(np.array(shifts)) / sd[0][0][partners]
        np.testing.assert_allclose(z_panel, z_control, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
