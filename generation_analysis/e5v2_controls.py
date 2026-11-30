#!/usr/bin/env python3
"""E5-v2 Stage 4: were the Stage 3 matched random controls valid, why did Sarvam's need alpha ~ 22, and an
activation-matched replacement control.  CPU only.

Inputs (all saved at panel-discovery time or by Stage 3; nothing is generated):
  per-neuron activation statistics   Llama family: results/<tag>_generation_emotion/activations/decode_activation_mean.npy
                                     (2000 prompts x layers x width, mean decode-step activation per reply);
                                     Sarvam: results/sarvam_30b_generation_emotion/steering/discovery/neurons.npy
                                     (1140 replies x 26,624 site neurons) and residual.npy (per-reply residual means)
  write vectors (Sarvam)             .../discovery/write_vectors.pt: each site neuron's down_proj column (19 layers)
  Stage 3 records                    results/e5v2/ablation/<tag>/generations.jsonl: panel, base alpha, random seed and,
                                     per row, the applied alpha (the random draws are re-created from the seed exactly
                                     as backend.steering_variants.resolve drew them)

Per steered neuron the perturbation is expressed in units of that neuron's natural variability across replies:
z = alpha x STEERING_GAIN x shift / sd(neuron).  This is what decides whether an intervention stays inside the
activation range the model was trained on.

Outputs (results/e5v2/stage4/controls/):
  z_summary.csv               per model x variant: median / p90 / max |z|, share of neurons pushed beyond 3 and 10 sd
  sarvam_alpha_check.csv      the norm-matching alpha recomputed on CPU from the write vectors vs the recorded alpha
  sarvam_neurons.csv          panel vs random neurons: write-vector norm, natural sd, |mean|, coherence of the update
  sarvam_layers.csv           per layer: residual-stream norm and the update each variant writes into it
  sarvam_matched_controls.json   activation-matched random panels (same layers and counts; each panel neuron paired
                              with a non-panel neuron of similar natural sd and write norm; the same perturbation
                              in sd units), with their diagnostics; used by the optional Sarvam GPU run
  controls.json               the conclusions in machine-readable form

  python3 -m generation_analysis.e5v2_controls
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .e5_common import TAGS, write_json

OUT = Path("results/e5v2/stage4/controls")
SEED = 20261126
K_NEAREST = 10
PANEL_FILE = {"llama31_8b": "panels_causal.json"}


def panels(tag: str) -> dict[str, dict[int, tuple[list[int], list[float]]]]:
    path = Path(f"results/{tag}_generation_emotion/steering_panels/{PANEL_FILE.get(tag, 'panels.json')}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {name: {int(layer): ([int(n) for n in item["neurons"]], [float(d) for d in item["deltas"]])
                   for layer, item in by_layer.items()}
            for name, by_layer in payload["panels"].items() if by_layer}


def widths(tag: str) -> dict[int, int]:
    if tag == "sarvam_30b":
        return {0: 8192, **{layer: 1024 for layer in range(1, 19)}}
    shape = np.load(f"results/{tag}_generation_emotion/activations/decode_activation_mean.npy", mmap_mode="r").shape
    return {layer: shape[2] for layer in range(shape[1])}


def activation_sd(tag: str, layers: set[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per layer: (sd across replies, mean) of every site neuron's mean decode-step activation."""
    out = {}
    if tag == "sarvam_30b":
        acts = np.load("results/sarvam_30b_generation_emotion/steering/discovery/neurons.npy", mmap_mode="r")
        offset = 0
        for layer, width in widths(tag).items():
            block = np.asarray(acts[:, offset:offset + width], dtype=np.float32)
            offset += width
            if layer in layers:
                out[layer] = (block.std(0), block.mean(0))
        return out
    acts = np.load(f"results/{tag}_generation_emotion/activations/decode_activation_mean.npy", mmap_mode="r")
    for layer in sorted(layers):
        block = np.asarray(acts[:, layer, :], dtype=np.float32)
        out[layer] = (block.std(0), block.mean(0))
    return out


def records(tag: str) -> list[dict[str, Any]]:
    from .e5v2 import read_records
    return [r for r in read_records(Path(f"results/e5v2/ablation/{tag}/generations.jsonl"), lambda r: r["key"]).values() if r["rows"]]


def drawn(tag: str, record: dict[str, Any], panel: dict, names: list[str]) -> dict[str, dict]:
    """The neurons and shifts each named variant steered for this message (random draws re-created from the seed)."""
    from backend.steering_variants import subset
    from .e5v2 import MATRIX
    variants = MATRIX[tag]
    width = widths(tag)
    out = {}
    for index, variant in enumerate(variants):
        if variant.name in names:
            out[variant.name] = subset(panel, variant, {layer: width[layer] for layer in panel}, int(record["random_seed"]) + index)
    return out


def z_summary(tag: str, names: list[str], limit: int = 60) -> pd.DataFrame:
    from backend.config import STEERING_GAIN
    all_panels = panels(tag)
    sd = activation_sd(tag, {layer for panel in all_panels.values() for layer in panel})
    rows = []
    for record in records(tag)[:limit]:
        panel = all_panels[record["panel"]]
        alphas = {row["variant"]: row["alpha"] for row in record["rows"]}
        for name, chosen in drawn(tag, record, panel, names).items():
            z = []
            for layer, (neurons, shifts) in chosen.items():
                scale = sd[layer][0][neurons]
                z.extend(np.abs(alphas[name] * STEERING_GAIN * np.asarray(shifts)) / np.maximum(scale, 1e-6))
            z = np.asarray(z)
            rows.append({"model": tag, "variant": name, "key": record["key"], "alpha": alphas[name], "neurons": len(z),
                         "median_z": float(np.median(z)), "p90_z": float(np.quantile(z, 0.9)), "max_z": float(z.max()),
                         "share_z_gt_3": float((z > 3).mean()), "share_z_gt_10": float((z > 10).mean())})
    frame = pd.DataFrame(rows)
    return frame.groupby(["model", "variant"]).agg(messages=("key", "count"), alpha=("alpha", "median"), neurons=("neurons", "median"),
                                                   median_z=("median_z", "median"), p90_z=("p90_z", "median"), max_z=("max_z", "median"),
                                                   share_z_gt_3=("share_z_gt_3", "mean"), share_z_gt_10=("share_z_gt_10", "mean")).reset_index()


# ------------------------------------------------------------------------------------------------- Sarvam

def sarvam_write_vectors() -> list[np.ndarray]:
    import torch
    vectors = torch.load("results/sarvam_30b_generation_emotion/steering/discovery/write_vectors.pt", map_location="cpu", weights_only=False)
    return [v.numpy() for v in vectors]


def update_norm(W: list[np.ndarray], chosen: dict[int, tuple[list[int], list[float]]]) -> tuple[float, dict[int, float], dict[int, float]]:
    """Summed ||W_l shift_l|| (as resolve() computes it), per-layer norms and per-layer coherence
    ||sum_i s_i w_i|| / sqrt(sum_i (s_i ||w_i||)^2)  (1 = incoherent random sum, sqrt(n) = perfectly aligned)."""
    total, per_layer, coherence = 0.0, {}, {}
    for layer, (neurons, shifts) in chosen.items():
        vectors = W[layer][neurons] * np.asarray(shifts, dtype=np.float32)[:, None]
        norm = float(np.linalg.norm(vectors.sum(0)))
        per_layer[layer] = norm
        coherence[layer] = norm / max(float(np.sqrt((np.linalg.norm(vectors, axis=1) ** 2).sum())), 1e-12)
        total += norm
    return total, per_layer, coherence


def matched_control(panel: dict, sd: dict, W: list[np.ndarray], rng: np.random.Generator) -> tuple[dict, pd.DataFrame]:
    """Each panel neuron is paired with a random non-panel neuron of the same layer among the K nearest in
    (log natural sd, log write norm); the partner gets the same perturbation in sd units (shift x sd_j / sd_i)."""
    control, rows = {}, []
    for layer, (neurons, shifts) in sorted(panel.items()):
        scale = sd[layer][0]
        norms = np.linalg.norm(W[layer], axis=1)
        banned = set(neurons)
        pool = np.array([n for n in range(len(scale)) if n not in banned and scale[n] > 1e-6 and norms[n] > 0])
        features = np.column_stack([np.log(scale[pool]), np.log(norms[pool])])
        centre, spread = features.mean(0), features.std(0) + 1e-9
        features = (features - centre) / spread
        used: set[int] = set()
        partners, partner_shifts = [], []
        for neuron, shift in zip(neurons, shifts):
            target = (np.array([np.log(max(scale[neuron], 1e-6)), np.log(max(norms[neuron], 1e-12))]) - centre) / spread
            order = np.argsort(((features - target) ** 2).sum(1))
            options = [int(pool[i]) for i in order if int(pool[i]) not in used][:K_NEAREST]
            partner = int(rng.choice(options))
            used.add(partner)
            partners.append(partner)
            partner_shifts.append(float(shift) * float(scale[partner]) / max(float(scale[neuron]), 1e-6))
            rows.append({"layer": layer, "panel_neuron": neuron, "partner": partner, "panel_sd": float(scale[neuron]),
                         "partner_sd": float(scale[partner]), "panel_write_norm": float(norms[neuron]),
                         "partner_write_norm": float(norms[partner]), "shift": float(shift), "partner_shift": partner_shifts[-1]})
        control[layer] = (partners, partner_shifts)
    return control, pd.DataFrame(rows)


def sarvam(tag: str = "sarvam_30b") -> dict[str, Any]:
    from backend.config import STEERING_GAIN
    from .e5v2 import MATRIX
    all_panels = panels(tag)
    sd = activation_sd(tag, set(range(19)))
    W = sarvam_write_vectors()
    residual = np.load("results/sarvam_30b_generation_emotion/steering/discovery/residual.npy", mmap_mode="r")
    residual_norm = np.median(np.linalg.norm(np.asarray(residual, dtype=np.float32), axis=2), axis=0)   # per layer
    names = [v.name for v in MATRIX[tag]]
    checks, neuron_rows, layer_rows = [], [], []
    for record in records(tag):
        panel = all_panels[record["panel"]]
        recorded = {row["variant"]: row["alpha"] for row in record["rows"]}
        full_norm, full_layers, full_coherence = update_norm(W, panel)
        spec = {v.name: v for v in MATRIX[tag]}
        for name, chosen in drawn(tag, record, panel, names).items():
            norm, per_layer, coherence = update_norm(W, chosen)
            v = spec[name]
            predicted = record["base_alpha"] * v.strength * (full_norm / norm if v.match_norm and norm > 0 else 1.0)
            checks.append({"key": record["key"], "panel": record["panel"], "variant": name, "base_alpha": record["base_alpha"],
                           "recorded_alpha": recorded[name], "cpu_alpha": predicted, "full_norm": full_norm, "variant_norm": norm,
                           "norm_ratio_full_over_variant": full_norm / max(norm, 1e-12),
                           "mean_coherence": float(np.mean(list(coherence.values()))), "neurons": sum(len(n) for n, _ in chosen.values())})
            if len(layer_rows) < 5000:
                for layer, value in per_layer.items():
                    layer_rows.append({"key": record["key"], "variant": name, "layer": layer,
                                       "update_norm": recorded[name] * STEERING_GAIN * value, "residual_norm": float(residual_norm[layer]),
                                       "update_over_residual": recorded[name] * STEERING_GAIN * value / float(residual_norm[layer])})
    # Panel vs random neurons, pooled over the five panels.
    for name, panel in all_panels.items():
        for layer, (neurons, shifts) in panel.items():
            norms = np.linalg.norm(W[layer], axis=1)
            scale, mean = sd[layer]
            mask = np.ones(len(scale), dtype=bool)
            mask[neurons] = False
            neuron_rows.append({"panel": name, "layer": layer, "group": "panel", "n": len(neurons),
                                "write_norm_median": float(np.median(norms[neurons])), "sd_median": float(np.median(scale[neurons])),
                                "abs_mean_median": float(np.median(np.abs(mean[neurons]))),
                                "shift_over_sd_median": float(np.median(np.abs(shifts) / np.maximum(scale[neurons], 1e-6)))})
            neuron_rows.append({"panel": name, "layer": layer, "group": "non-panel", "n": int(mask.sum()),
                                "write_norm_median": float(np.median(norms[mask])), "sd_median": float(np.median(scale[mask])),
                                "abs_mean_median": float(np.median(np.abs(mean[mask]))),
                                "share_sd_below_panel_p10": float((scale[mask] < np.quantile(scale[neurons], 0.1)).mean())})
    # Activation-matched controls, one per panel, and what norm matching would demand of them.
    rng = np.random.default_rng(SEED)
    controls, layer_matched, diagnostics = {}, {}, []
    for name, panel in all_panels.items():
        control, pairs = matched_control(panel, sd, W, rng)
        controls[name] = {str(layer): {"neurons": neurons, "deltas": shifts} for layer, (neurons, shifts) in control.items()}
        panel_norm, panel_layers, panel_coherence = update_norm(W, panel)
        control_norm, control_layers, control_coherence = update_norm(W, control)
        # Second control: the same partners, each layer rescaled so that its residual update equals the panel's in that
        # layer (magnitude matched layer by layer, so no layer gets more than the panel gives it; direction random).
        scaled = {layer: (neurons, [v * panel_layers[layer] / max(control_layers[layer], 1e-12) for v in shifts])
                  for layer, (neurons, shifts) in control.items()}
        layer_matched[name] = {str(layer): {"neurons": neurons, "deltas": shifts} for layer, (neurons, shifts) in scaled.items()}
        layer_scale = np.array([panel_layers[layer] / max(control_layers[layer], 1e-12) for layer in control])
        diagnostics.append({"panel": name, "neurons": len(pairs), "layers": len(control),
                            "sd_ratio_median": float(np.median(pairs.partner_sd / pairs.panel_sd)),
                            "write_norm_ratio_median": float(np.median(pairs.partner_write_norm / pairs.panel_write_norm)),
                            "panel_update_norm": panel_norm, "control_update_norm": control_norm,
                            "control_over_panel_update": control_norm / panel_norm,
                            "alpha_multiplier_to_match_norm": panel_norm / max(control_norm, 1e-12),
                            "panel_coherence": float(np.mean(list(panel_coherence.values()))),
                            "control_coherence": float(np.mean(list(control_coherence.values()))),
                            "layer_matched_scale_median": float(np.median(layer_scale)), "layer_matched_scale_max": float(layer_scale.max()),
                            "layer_matched_median_z_multiplier": float(np.median(layer_scale))})
    OUT.mkdir(parents=True, exist_ok=True)
    check = pd.DataFrame(checks)
    check.to_csv(OUT / "sarvam_alpha_check.csv", index=False)
    pd.DataFrame(neuron_rows).to_csv(OUT / "sarvam_neurons.csv", index=False)
    layers = pd.DataFrame(layer_rows)
    layers.to_csv(OUT / "sarvam_layers.csv", index=False)
    diag = pd.DataFrame(diagnostics)
    diag.to_csv(OUT / "sarvam_matched_diagnostics.csv", index=False)
    write_json(OUT / "sarvam_matched_controls.json", {
        "model_id": "sarvamai/sarvam-30b", "seed": SEED, "k_nearest": K_NEAREST,
        "construction": "per panel neuron: a non-panel neuron of the same site among the K nearest in (log sd across replies, "
                        "log write-vector norm), drawn without replacement; perturbation equal in sd units (shift x sd_partner / sd_panel)",
        "panels": controls, "panels_layer_norm_matched": layer_matched,
        "layer_norm_matched": "the same partners with each layer's shifts rescaled so that ||W_l shift_l|| equals the panel's in layer l",
        "diagnostics": diag.round(4).to_dict("records")})
    by_variant = check.groupby("variant").agg(recorded_alpha=("recorded_alpha", "median"), cpu_alpha=("cpu_alpha", "median"),
                                              norm_ratio=("norm_ratio_full_over_variant", "median"),
                                              coherence=("mean_coherence", "median"), neurons=("neurons", "median")).reset_index()
    by_variant["cpu_matches_recorded"] = np.isclose(by_variant.cpu_alpha, by_variant.recorded_alpha, rtol=0.05)
    reach = layers.groupby("variant").update_over_residual.median().to_dict() if len(layers) else {}
    return {"by_variant": by_variant.round(4).to_dict("records"), "update_over_residual_median": reach,
            "matched_control_diagnostics": diag.round(4).to_dict("records"),
            "alpha_reconstruction_max_relative_error": float((check.cpu_alpha / check.recorded_alpha - 1).abs().max())}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    focus = {"llama31_8b": ["full_x1.0", "top10_n1.0", "random10_n1.0", "late_n1.0", "late_random_n1.0"],
             "emollama_chat_7b": ["full_x1.5", "top10_n1.5", "random10_n1.5", "late_n1.5", "late_random_n1.5"],
             "llama2_13b_chat": ["full_x0.5", "top10_n0.5", "random10_n0.5"],
             "sarvam_30b": ["full_x1.0", "full_x1.0_first24", "top10_n1.5", "random10_n1.5", "late_n1.5", "late_random_n1.5"]}
    frames = []
    for tag in TAGS:
        frames.append(z_summary(tag, focus[tag]))
        print(frames[-1].round(3).to_string(index=False), flush=True)
    z = pd.concat(frames, ignore_index=True)
    z.to_csv(OUT / "z_summary.csv", index=False)
    found = sarvam()
    write_json(OUT / "controls.json", {"z_summary": z.round(4).to_dict("records"), "sarvam": found,
                                       "note": "z = alpha x gain x shift / sd(neuron across replies); per-reply means understate "
                                               "per-token variability, so z overstates per-token extremity by a common factor"})
    print(json.dumps(found, indent=1)[:4000])


if __name__ == "__main__":
    main()
