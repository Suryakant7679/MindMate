#!/usr/bin/env python3
"""E5-v2 Stage 4 optional development GPU runs.  The user launches them; nothing here runs automatically.

Each run reuses the Stage 3 machinery unchanged (generation_analysis.e5v2: one batch per message, row 0 unsteered,
resumable, locked, both judges, pairwise preference); only the message set, the variant matrix and the output folder
differ.  Development messages only: never the held-out v2 set.

  G1 sarvam_temporal  Sarvam, the 210 Stage 3 messages.  First-24-token steering at x0.5 / x0.75 / x1.0 / x1.25 (adaptive
                      strength for the temporal family; x1.0 replicates the Stage 3 winner in another batch configuration),
                      plus two activation-matched random controls for x1.0 (results/e5v2/stage4/controls/
                      sarvam_matched_controls.json): "matched_z" (partners with the same natural sd and write norm, same
                      perturbation in sd units) and "matched_layer" (the same partners, each layer's residual update equal
                      to the panel's).  7 rows per message.
  G2 extension        EmoLLaMA: already-used development messages outside Stage 3 (and outside held-out v2); unsteered +
                      top10_n1.0 + top10_n1.5.  Confirms, on messages the policies never saw, the response-aware policies
                      frozen from Stage 3 (results/e5v2/stage4/models/; ``e5v2_stage4 --stages fit`` must run first).
  G3 extension        Llama 3.1: the same messages; unsteered + full_x0.5 + full_x1.0 + late_n0.5 + late_n1.0.

  python3 -m generation_analysis.e5v2_stage4_gpu --run extension --stages build            (CPU: the extension set)
  python3 -m generation_analysis.e5v2_stage4_gpu --run sarvam_temporal --model sarvam --stages generate score
  python3 -m generation_analysis.e5v2_stage4_gpu --run extension --model emollama --stages generate score
  python3 -m generation_analysis.e5v2_stage4_gpu --run extension --model llama --stages generate score
  python3 -m generation_analysis.e5v2_stage4_gpu --run sarvam_temporal --stages analyze    (CPU: summary.csv as Stage 3)
  ... --stages generate score --smoke 1      (one-message pipeline check in <run>/smoke/, as for Stage 3)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
if "--model" in sys.argv:
    _key = sys.argv[sys.argv.index("--model") + 1]
    if _key in {"llama", "llama2", "emollama", "sarvam", "sarvam_m"}:
        os.environ["MINDMATE_MODEL"] = _key

import pandas as pd  # noqa: E402

from backend.steering_variants import Variant  # noqa: E402

GPU_ROOT = Path("results/e5v2/stage4/gpu")
CONTROLS = Path("results/e5v2/stage4/controls/sarvam_matched_controls.json")


def V(name: str, family: str, **kwargs) -> Variant:
    return Variant(name=name, family=family, **kwargs)


@dataclass
class Run:
    name: str
    items: str                                   # "stage3" or "extension"
    matrix: dict[str, list[Variant]] = field(default_factory=dict)

    @property
    def root(self) -> Path:
        return GPU_ROOT / self.name


T24 = (0, 24)
RUNS = {
    "sarvam_temporal": Run("sarvam_temporal", "stage3", {"sarvam_30b": [
        V("t24_x0.5", "temporal", strength=0.5, steps=T24), V("t24_x0.75", "temporal", strength=0.75, steps=T24),
        V("t24_x1.0", "temporal", strength=1.0, steps=T24), V("t24_x1.25", "temporal", strength=1.25, steps=T24),
        V("matched_z_t24_x1.0", "control", strength=1.0, steps=T24),
        V("matched_layer_t24_x1.0", "control", strength=1.0, steps=T24)]}),
    "extension": Run("extension", "extension", {
        "emollama_chat_7b": [V("top10_n1.0", "subset", fraction=0.1, strength=1.0, match_norm=True),
                             V("top10_n1.5", "subset", fraction=0.1, strength=1.5, match_norm=True)],
        "llama31_8b": [V("full_x0.5", "full", strength=0.5), V("full_x1.0", "full", strength=1.0),
                       V("late_n0.5", "band", band="late", strength=0.5, match_norm=True),
                       V("late_n1.0", "band", band="late", strength=1.0, match_norm=True)]}),
}
# Approximate GPU memory (GiB) of a batch of this run's rows (Stage 3 peaks: Llama 18.0, EmoLLaMA 17.7, Sarvam 26.8).
NEEDS_GIB = {"llama31_8b": 20, "emollama_chat_7b": 18, "sarvam_30b": 28, "judges": 24}


def activate(run: Run) -> None:
    """Point the Stage 3 machinery at this run: its folder, its matrix, its precomputed control panels."""
    from . import e5v2
    from backend import steering_variants
    e5v2.ROOT = run.root
    e5v2.MATRIX.update(run.matrix)
    e5v2.NEEDS_GIB.update(NEEDS_GIB)
    if run.name == "sarvam_temporal" and CONTROLS.exists():
        controls = json.loads(CONTROLS.read_text())
        def panels(payload: dict) -> dict:
            return {name: {int(layer): (item["neurons"], item["deltas"]) for layer, item in by_layer.items()}
                    for name, by_layer in payload.items()}
        steering_variants.OVERRIDES.update({"matched_z_t24_x1.0": panels(controls["panels"]),
                                            "matched_layer_t24_x1.0": panels(controls["panels_layer_norm_matched"])})


def heldout_v2_texts() -> set[str]:
    path = Path("results/e5v2/data/heldout_v2.csv")
    if not path.exists():
        return set()
    from .e5_data import normalise
    return set(pd.read_csv(path).text.map(normalise))


def build(run: Run, dry_run: bool = False) -> None:
    folder = run.root / "ablation"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "items.csv").exists() and not dry_run:
        print(f"{folder / 'items.csv'} exists; the run's message set is frozen.")
        return
    if run.items == "stage3":
        if not dry_run:
            shutil.copy2("results/e5v2/ablation/items.csv", folder / "items.csv")
        print("the 210 Stage 3 messages")
    else:
        from chatbot_feature.safety_semantic import SafetyLayer
        from . import e5v2
        from .e5_data import normalise
        pool = e5v2.development_pool()
        used = set(pd.read_csv("results/e5v2/ablation/items.csv").key)
        pool = pool[~pool.key.isin(used) & ~pool.text.map(normalise).isin(heldout_v2_texts())]
        layer = SafetyLayer.load()
        messages = [[*[t["content"] for t in h if t["role"] == "user"], text] for h, text in zip(pool.history, pool.text)]
        blocked = [layer.assess(m)["block_steering"] for m in messages]
        pool = pool[~pd.Series(blocked, index=pool.index)].copy()
        print(f"extension: {len(pool)} messages", pool.lang3.value_counts().to_dict(), pool.study.value_counts().to_dict(),
              f"(blocked by the safety layer {sum(blocked)})")
        if dry_run:
            return
        pool["history"] = pool.history.map(lambda value: json.dumps(value, ensure_ascii=False))
        keep = ["key", "study", "item_id", "group", "turns", "lang3", "text", "history", "user_emotion", "intensity", "strategy", "target"]
        pool[[c for c in keep if c in pool]].to_csv(folder / "items.csv", index=False)
    digest = hashlib.sha256((folder / "items.csv").read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(json.dumps({"run": run.name, "items": run.items, "sha256": digest,
                                                      "matrix": {t: [v.to_dict() for v in vs] for t, vs in run.matrix.items()},
                                                      "note": "development messages only; never held-out v2"}, indent=1))
    print(f"wrote {folder / 'items.csv'} ({digest[:12]})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, choices=tuple(RUNS))
    parser.add_argument("--model")
    parser.add_argument("--stages", nargs="+", required=True, choices=("build", "generate", "score", "analyze"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--smoke", type=int, default=0, help="pipeline check on the first N messages (<run>/smoke/)")
    args = parser.parse_args()
    run = RUNS[args.run]
    activate(run)
    from backend.config import MODEL_REGISTRY
    from . import e5v2, e5_selective as e5s
    e5s.PROGRESS, e5s.LOGS = run.root / ("smoke/" if args.smoke else "") / "progress", run.root / "logs"
    if args.smoke and set(args.stages) - {"build"}:
        e5v2.SMOKE = args.smoke
        source, target = run.root / "ablation" / "items.csv", run.root / "smoke" / "ablation" / "items.csv"
        if not source.exists():
            raise SystemExit(f"{source} is missing: run --stages build first.")
        target.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(source).head(args.smoke).to_csv(target, index=False)
    if {"generate", "score"} & set(args.stages):
        if not args.model:
            parser.error("--model is required for generate / score")
        args.model_id = MODEL_REGISTRY[args.model].config.model_id
        tag = MODEL_REGISTRY[args.model].config.results_tag
        if tag not in run.matrix:
            parser.error(f"run {run.name} has no matrix for {tag}")
        if run.name == "sarvam_temporal" and not CONTROLS.exists():
            raise SystemExit(f"{CONTROLS} is missing: run python3 -m generation_analysis.e5v2_controls first.")
        if run.name == "extension" and not Path("results/e5v2/stage4/models/manifest.json").exists():
            raise SystemExit("Freeze the Stage 3 response-aware models first (e5v2_stage4 --stages fit), so that the "
                             "extension can only confirm them, never shape them.")
    for stage in args.stages:
        print(f"== e5v2 stage4 gpu {run.name} {stage}" + (f" ({args.model})" if args.model else ""), flush=True)
        if stage == "build":
            build(run, args.dry_run)
        elif stage == "generate":
            e5v2.ablate_generate(args)
        elif stage == "score":
            e5v2.ablate_score(args)
        else:
            e5v2.ablate_analyze(args)


if __name__ == "__main__":
    main()
