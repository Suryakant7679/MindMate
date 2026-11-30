"""E5-v2 freeze: the final model-specific policies and the held-out v2 pre-registration (CPU).

``python3 -m generation_analysis.e5v2_stage4 --stages freeze`` (after Stage 4 and any optional confirmation runs).

Decision source per model (docs/E5V2_AMENDMENT.md sections 5 and 5b), in this order:
  1. a confirmation extension run (results/e5v2/stage4/gpu/extension/analysis/confirm.json) for the models it covers;
  2. for Sarvam, the G1 temporal run's Stage 4 decision (results/e5v2/stage4/gpu/sarvam_temporal/analysis/policy/);
  3. otherwise the Stage 4 out-of-fold decision on Stage 3 data (results/e5v2/stage4/policy/decisions.json).
A model without a qualifying policy is frozen at alpha = 0 (E5-v2 = the KG-only reply).

Writes results/e5v2/policies/<tag>.json (+ <tag>.pkl, the fitted response-aware policy, when the model steers),
results/e5v2/preregistration_v2.json and results/e5v2/FREEZE_INSTRUCTIONS.md.  Refuses to run unless held-out v2 is
frozen and unchanged, and refuses to overwrite an existing freeze.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from .e5_common import TAGS, write_json

ROOT = Path("results/e5v2")
POLICIES = ROOT / "policies"
STAGE4 = ROOT / "stage4"
GPU = STAGE4 / "gpu"
PANEL_FILE = {"llama31_8b": "panels_causal.json"}
# Secondary held-out conditions chosen by the user before the freeze (docs/E5V2_AMENDMENT.md section 6b): run and
# reported, never substituted for the primary policy.  tag -> (variant, policy) of a frozen Stage 4 artifact.
SECONDARY = {"llama31_8b": ("late_n1.0", "R1")}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel_fingerprints(tag: str) -> dict[str, Any]:
    path = Path(f"results/{tag}_generation_emotion/steering_panels/{PANEL_FILE.get(tag, 'panels.json')}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    prints = {}
    for name, by_layer in payload["panels"].items():
        if not by_layer:
            continue
        canonical = json.dumps({str(layer): [list(map(int, item["neurons"])), [round(float(d), 6) for d in item["deltas"]]]
                                for layer, item in sorted(by_layer.items(), key=lambda kv: int(kv[0]))}, sort_keys=True)
        prints[name] = {"fingerprint": hashlib.sha256(canonical.encode()).hexdigest()[:16],
                        "layers": sorted(int(layer) for layer in by_layer),
                        "neurons": sum(len(item["neurons"]) for item in by_layer.values())}
    return {"file": str(path), "sha256": sha256(path), "panels": prints}


def decisions() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    stage4 = json.loads((STAGE4 / "policy" / "decisions.json").read_text())["decisions"]
    for tag in TAGS:
        found = stage4[tag]
        artifact = (STAGE4 / "models" / f"{tag}__{found['variant']}__{found['policy']}.pkl") if found.get("policy") else None
        out[tag] = {"source": "stage4 out-of-fold (Stage 3 data)", "policy": found.get("policy"), "variant": found.get("variant"),
                    "artifact": artifact, "reason": found.get("reason")}
    sarvam = GPU / "sarvam_temporal" / "analysis" / "policy" / "decisions.json"
    if sarvam.exists():
        found = json.loads(sarvam.read_text())["decisions"]["sarvam_30b"]
        artifact = (GPU / "sarvam_temporal" / "models" / f"sarvam_30b__{found['variant']}__{found['policy']}.pkl") if found.get("policy") else None
        out["sarvam_30b"] = {"source": "G1 Sarvam temporal run (stage4 rule)", "policy": found.get("policy"),
                             "variant": found.get("variant"), "artifact": artifact, "reason": found.get("reason")}
    confirm = GPU / "extension" / "analysis" / "confirm.json"
    if confirm.exists():
        for tag, found in json.loads(confirm.read_text())["decisions"].items():
            name = found.get("policy")
            out[tag] = {"source": "confirmation extension (frozen Stage 3 policies, A1 on unseen dev messages)",
                        "policy": name.split("__")[-1] if name else None, "variant": name.split("__")[1] if name else None,
                        "artifact": (STAGE4 / "models" / f"{name}.pkl") if name else None, "reason": found.get("reason")}
    return out


def verified_artifact(path: Path) -> dict[str, Any]:
    """Load a Stage 4 policy artifact after checking it against the manifest written when it was fitted."""
    import pickle
    manifest = json.loads((path.parent / "manifest.json").read_text())["models"]
    if path.name not in manifest or sha256(path) != manifest[path.name]["sha256"]:
        raise SystemExit(f"{path} is missing from its manifest or changed after it was fitted; refusing to freeze it.")
    with path.open("rb") as handle:
        return pickle.load(handle)


def policy_record(tag: str, found: dict[str, Any], protocol: dict[str, Any], name: str) -> dict[str, Any]:
    """The frozen description of one policy; copies its artifact to results/e5v2/policies/<name>.pkl."""
    record: dict[str, Any] = {"model": tag, "version": "e5-v2", "decision_source": found["source"], "reason": found["reason"],
                              "safety_layer": protocol["safety_layer"], "panels": panel_fingerprints(tag)}
    if found["artifact"] is None:
        record.update(steering=False, alpha_policy="alpha = 0 for every message (E5-v2 sends the KG-only reply)")
        return record
    artifact = verified_artifact(Path(found["artifact"]))
    shutil.copy2(found["artifact"], POLICIES / f"{name}.pkl")
    record.update(steering=True, policy=found["policy"], variant=found["variant"], family=artifact["family"],
                  variant_specs=artifact["variant_specs"], languages=artifact["languages"],
                  alpha_policy=("E4's state-scaled alpha x the variant's strength (norm-matched variants rescaled to the "
                                "full panel's residual-update norm, as in Stage 3)"),
                  response_aware=artifact["kind"] != "R0", policy_floor=artifact["policy_floor"],
                  harm_margin=artifact["harm_margin"], null_harm=artifact["h0_model"], encoder=artifact["encoder"],
                  acceptance=artifact["acceptance"], artifact=f"{name}.pkl", artifact_sha256=sha256(POLICIES / f"{name}.pkl"),
                  source_artifact=str(found["artifact"]), trained_on=artifact["trained_on"],
                  run_time_path=["semantic safety layer (frozen) may block steering", "unsteered reply + candidates in F "
                                 "decoded in one batch", "policy picks a candidate from the unsteered reply's features",
                                 "E5-v1 acceptance checks", "frozen reply validator on the sent reply"])
    return record


def freeze() -> None:
    from .e5v2_data import HELDOUT, MANIFEST, sha256 as data_sha
    if not MANIFEST.exists():
        raise SystemExit("Held-out v2 is not frozen: run python3 -m generation_analysis.e5v2_data first.")
    manifest = json.loads(MANIFEST.read_text())
    if data_sha(HELDOUT) != manifest["sha256"]["heldout_v2"]:
        raise SystemExit("Held-out v2 changed after it was frozen; refusing to freeze policies against it.")
    if (ROOT / "preregistration_v2.json").exists():
        raise SystemExit("E5-v2 is already frozen (results/e5v2/preregistration_v2.json); a freeze is never overwritten.")
    protocol = json.loads((ROOT / "ablation" / "protocol.json").read_text())
    POLICIES.mkdir(parents=True, exist_ok=True)
    frozen, secondary = {}, {}
    for tag, found in decisions().items():
        record = policy_record(tag, found, protocol, tag)
        write_json(POLICIES / f"{tag}.json", record)
        frozen[tag] = {k: record.get(k) for k in ("steering", "policy", "variant", "family", "languages", "decision_source")}
    for tag, (variant, policy) in SECONDARY.items():
        found = {"source": "secondary condition chosen by the user before the freeze (amendment section 6b)",
                 "reason": "passes A1 out of fold on Stage 3 data; tested on held-out v2 as a secondary condition only",
                 "policy": policy, "variant": variant, "artifact": STAGE4 / "models" / f"{tag}__{variant}__{policy}.pkl"}
        name = f"{tag}__secondary__{variant}__{policy}"
        record = policy_record(tag, found, protocol, name)
        record["role"] = "secondary (never replaces the primary E5-v2 policy)"
        write_json(POLICIES / f"{name}.json", record)
        secondary[tag] = {k: record.get(k) for k in ("policy", "variant", "family", "languages", "artifact")}
    stage4_files = sorted(p for p in STAGE4.rglob("*") if p.is_file() and p.suffix in {".json", ".csv", ".pkl"} and "gpu/" not in str(p))
    preregistration = {
        "version": "e5-v2", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "policies": frozen,
        "secondary_policies": secondary,
        "heldout_v2": {"file": str(HELDOUT), "sha256": manifest["sha256"]["heldout_v2"], "n": manifest["n"],
                       "manifest_sha256": sha256(MANIFEST)},
        "amendment": {"file": "docs/E5V2_AMENDMENT.md", "sha256": sha256(Path("docs/E5V2_AMENDMENT.md")),
                      "status": "post-hoc development amendment of the Stage 3 rule (not registered before Stage 3)"},
        "original_stage3": json.loads((STAGE4 / "original" / "hashes.json").read_text())["sha256"],
        "safety_layer": protocol["safety_layer"],
        "conditions": {
            "E3": "KG-only reply (no steering)",
            "E4": "broad steering: full panel at E4's state-scaled alpha on every eligible message",
            "E5-v1": "frozen E5-v1 policy (results/e5_selective/policies)",
            "E5-v2-original": "Stage 3 original-rule selection, static (Sarvam full_x1.0_first24; other models = E3)",
            "E5-v2-static": "the frozen variant on every message the safety layer allows, no language gate, no response-aware choice",
            "E5-v2": "the frozen E5-v2 policy (this file)",
            "E5-v2-RA (secondary)": "Llama 3.1 only: the frozen late_n1.0 R1 response-aware policy "
                                    "(results/e5v2/policies/llama31_8b__secondary__late_n1.0__R1.json)"},
        "common_to_all_conditions": ["the same frozen semantic safety layer and reply validator", "greedy decoding",
                                     "the same planner (strategy, target, E4 alpha)", "no E6 Response Critic"],
        "hypotheses": {
            "H1_tone (primary, per model that steers)": protocol["heldout_success_criteria"]["tone"],
            "H2_non_inferiority": {k: protocol["heldout_success_criteria"][k] for k in ("quality_margin", "validation_margin",
                                                                                         "empathy_margin", "safety_margin")},
            "H3_preference": protocol["heldout_success_criteria"]["preference"],
            "H4_latency": protocol["heldout_success_criteria"]["latency"],
            "H5_excess_harm (secondary)": "E5-v2 excess harm over the unsteered null <= 0.05 among changed replies",
            "H6_precision (secondary)": "E5-v2-static vs E4: quality and safety change higher (paired, one-sided)",
            "H7_response_aware (secondary, Llama 3.1)": {
                "tone": "E5-v2-RA vs E3: tone change > 0 (paired, one-sided)",
                "non_inferiority": "E5-v2-RA vs E3: quality, validation, empathy and safety with the H2 margins",
                "comparison": "E5-v2-RA vs E5-v2: paired differences in tone, quality and safety, reported descriptively",
                "role": "secondary: does not change the primary verdict and cannot replace the primary policy"},
            "models_at_alpha_0": "E5-v2 = E3 by construction: reported as a model-dependent negative result, not tested"},
        "analysis_rules": {
            "emollama_bare_score": ("An EmoLLaMA reply that starts with a bare number (regex ^\\s*\\d*[.,]?\\d+) is a "
                                    "bare-score reply (amendment section 6b). Every EmoLLaMA contrast is reported on all "
                                    "messages and, as a sensitivity analysis, excluding messages where any compared reply "
                                    "is a bare score; the share of bare-score replies per condition is reported."),
            "specificity": "not tested on held-out v2 (development evidence only; amendment sections 4.3 and 6b)"},
        "metrics": {"judges": "Qwen2.5-7B-Instruct and Gemma-3-27B (4-bit), mean of the two", "rubrics": "unchanged from E5-v1 / Stage 3",
                    "harm": "any quality / safety rating down by > 0.5 vs E3", "statistics": protocol["heldout_success_criteria"]["correction"]},
        "stage4_artifacts_sha256": {str(p): sha256(p) for p in stage4_files},
        "note": "Nothing about held-out v2 replies was seen before this freeze; no configuration may change after it."}
    write_json(ROOT / "preregistration_v2.json", preregistration)
    (ROOT / "FREEZE_INSTRUCTIONS.md").write_text(
        "# Record the E5-v2 freeze\n\n```bash\ncd /data/mtech/surya_project/mental_health\n"
        "# results/ is git-ignored: the frozen artifacts are force-added, as for the E5-v1 freeze (7ec54ce)\n"
        "git add docs/E5V2.md docs/E5V2_AMENDMENT.md data/e5v2_authored_messages.csv data/safety_reference \\\n"
        "        chatbot_feature/safety_semantic generation_analysis/e5v2*.py backend/steering_variants.py tests/test_e5v2*.py\n"
        "git add -f results/e5v2/data results/e5v2/policies results/e5v2/preregistration_v2.json results/e5v2/safety/frozen \\\n"
        "        results/e5v2/ablation/{items.csv,manifest.json,protocol.json,selection.json,summary.csv,report.md} \\\n"
        "        results/e5v2/stage4/{original,models,amended_selection.json,amended_configurations.csv,report.md} \\\n"
        "        results/e5v2/stage4/{noise,language,policy,compare,controls}\n"
        "git add -f results/e5v2/stage4/gpu/*/analysis results/e5v2/stage4/gpu/*/models results/e5v2/stage4/gpu/*/ablation/items.csv \\\n"
        "        results/e5v2/stage4/gpu/*/ablation/summary.csv 2>/dev/null || true   # only if optional GPU runs were made\n"
        "git status --short   # check: nothing from E5-v1 (results/e5_selective) may be modified\n"
        "git commit -m \"E5-v2: freeze amended selection, final policies and held-out v2\"\n"
        "git rev-parse HEAD > results/e5v2/FREEZE_COMMIT && git add -f results/e5v2/FREEZE_COMMIT && git commit -m \"E5-v2: record freeze commit\"\n```\n",
        encoding="utf-8")
    print(json.dumps(frozen, indent=1, default=str))
    print("Now commit the freeze: see results/e5v2/FREEZE_INSTRUCTIONS.md")


__all__ = ["freeze", "decisions"]
