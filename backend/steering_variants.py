"""Steering-intervention variants for E5-v2 ablations: panel subsets, layer bands, strengths, decoding-step windows.

One prompt, many interventions, one batched greedy decode: row 0 is unsteered and every other row carries its own
neuron set, strength and step window.  It hooks ``runtime.steering_module(layer)`` (the input of ``mlp.down_proj``
for Llama-family models, the shared expert's / layer-0 ``down_proj`` for Sarvam), exactly where E4 steers, adds
``alpha x STEERING_GAIN x shift`` to the chosen neurons on decode steps only (the prompt pass is untouched, as in
E4) and records how many decode steps each row was actually steered.

Variant fields (``Variant``):
  band       None (all panel layers) or "early" / "mid" / "late": thirds of the panel's sorted layers, computed per model
             exactly as the causal battery did (generation_analysis/neuron_validation.py), so no Llama-specific indices
  fraction   top share of each layer's neurons in the panel's stored (attribution) order; 1.0 = whole layer
  random     matched control: the same layers, counts and shift values on random neurons outside the panel
  strength   multiplier of the base alpha (E4's state-scaled strength for the message)
  match_norm rescale alpha so that the summed residual-update norm (sum over layers of ||W_l shift_l||, read from the
             site's own weights via ``write_contribution``) equals the full panel's at the same ``strength``: compares
             subsets and bands at equal intervention magnitude, not equal per-neuron shift
  steps      decode-step window [start, end); ``every`` steers every k-th step inside it.  Step 0 is the first forward
             after the prompt pass: it reads the first generated token (which the prompt pass produced, unsteered, as in
             E4) and produces the second, so ``steps=(0, 24)`` steers generated tokens 2-25.  Generation runs with the KV
             cache, so every decode step sees exactly one new position per row (checked; a violation raises).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

Panel = dict[int, tuple[list[int], list[float]]]

# Precomputed neuron sets for named variants, per steering panel: {variant name: {panel name: Panel}}.  A variant listed
# here steers exactly that set (e.g. E5-v2 Stage 4's activation-matched random controls) at base_alpha x strength,
# without norm matching.  Empty by default, so every existing matrix behaves exactly as before.
OVERRIDES: dict[str, dict[str, Panel]] = {}


@dataclass(frozen=True)
class Variant:
    name: str
    family: str = "full"
    band: str | None = None
    fraction: float = 1.0
    random: bool = False
    strength: float = 1.0
    match_norm: bool = False
    steps: tuple[int, int | None] = (0, None)
    every: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def thirds(layers: Sequence[int]) -> dict[str, list[int]]:
    layers = sorted(layers)
    return {"early": layers[:len(layers) // 3], "mid": layers[len(layers) // 3:2 * len(layers) // 3],
            "late": layers[2 * len(layers) // 3:]}


def subset(panel: Panel, variant: Variant, width: int | dict[int, int], seed: int) -> Panel:
    """The neurons a variant steers (before strength).  ``width``: the site width, per layer where it differs
    (Sarvam: 8,192 at the dense layer 0, 1,024 at the shared experts of layers 1-18)."""
    keep = set(thirds(list(panel))[variant.band]) if variant.band else set(panel)
    out: Panel = {}
    for layer, (neurons, shifts) in sorted(panel.items()):
        if layer not in keep:
            continue
        count = max(1, round(variant.fraction * len(neurons)))
        out[layer] = (list(neurons[:count]), list(shifts[:count]))
    if variant.random:
        rng = np.random.default_rng(seed)
        randomised: Panel = {}
        for layer, (neurons, shifts) in out.items():
            banned = set(panel.get(layer, ([], []))[0])
            size = width[layer] if isinstance(width, dict) else width
            candidates = np.setdiff1d(np.arange(size), np.fromiter(banned, dtype=np.int64))
            randomised[layer] = (rng.choice(candidates, len(neurons), replace=False).tolist(),
                                 [float(v) for v in rng.permutation(shifts)])
        out = randomised
    return out


def residual_norm(runtime: Any, panel: Panel) -> float:
    """Summed norm of the residual-stream update the panel's unit-strength shift writes (0 if unavailable)."""
    total = 0.0
    for layer, (neurons, shifts) in panel.items():
        found = runtime.write_contribution(layer, list(neurons), list(shifts))
        total += float(found[1]) if found else 0.0
    return total


def resolve(runtime: Any, panel_name: str, base_alpha: float, variants: Sequence[Variant], seed: int = 0) -> list[dict[str, Any]]:
    """Concrete rows: neurons, effective alpha (with norm matching), summed residual norm, layers."""
    panel = runtime._emotion_panels[panel_name]
    width = {layer: int(runtime.steering_module(layer).in_features) for layer in panel}
    full_norm = residual_norm(runtime, panel)
    rows = []
    for index, variant in enumerate(variants):
        override = OVERRIDES.get(variant.name, {}).get(panel_name)
        chosen = {int(layer): (list(ids), list(shifts)) for layer, (ids, shifts) in override.items()} if override else \
            subset(panel, variant, width, seed + index)
        norm = residual_norm(runtime, chosen)
        alpha = base_alpha * variant.strength
        if variant.match_norm and norm > 0 and not override:
            alpha *= full_norm / norm
        rows.append({"variant": variant, "panel": chosen, "alpha": float(alpha), "residual_norm": norm,
                     "residual_update": abs(alpha) * norm, "neurons": sum(len(ids) for ids, _ in chosen.values()),
                     "layers": sorted(chosen)})
    return rows


def generate_variants(runtime: Any, messages: list[dict[str, str]], system_prompt: str | None, panel_name: str,
                      base_alpha: float, variants: Sequence[Variant], max_new_tokens: int, seed: int = 0) -> list[dict[str, Any]]:
    """Greedy replies: row 0 unsteered, then one row per variant, decoded together.  Returns one dict per row."""
    from .config import STEERING_GAIN
    from .generation_control import control_settings
    torch = runtime.torch
    rows = resolve(runtime, panel_name, base_alpha, variants, seed)
    encoded = runtime._encode_conversation(messages, system_prompt, max_new_tokens)
    count = len(rows) + 1
    input_ids = encoded["input_ids"].repeat(count, 1)
    attention = encoded["attention_mask"].repeat(count, 1)
    layers = sorted({layer for row in rows for layer in row["panel"]})
    union = {layer: sorted({n for row in rows for n in row["panel"].get(layer, ([], []))[0]}) for layer in layers}
    position = {layer: {n: i for i, n in enumerate(union[layer])} for layer in layers}
    deltas = {}
    for layer in layers:
        matrix = np.zeros((count, len(union[layer])), dtype=np.float32)
        for r, row in enumerate(rows, start=1):
            ids, shifts = row["panel"].get(layer, ([], []))
            for neuron, shift in zip(ids, shifts):
                matrix[r, position[layer][neuron]] = row["alpha"] * STEERING_GAIN * shift
        deltas[layer] = matrix
    windows = [(0, 0, 1)] + [(row["variant"].steps[0], row["variant"].steps[1], max(1, row["variant"].every)) for row in rows]
    step_masks: list[np.ndarray] = []           # which rows were steered on each decode step (window coverage)
    calls: dict[int, int] = {}
    handles = []

    def active(step: int) -> np.ndarray:
        return np.array([r > 0 and start <= step and (end is None or step < end) and (step - start) % every == 0
                         for r, (start, end, every) in enumerate(windows)], dtype=bool)

    def hook_for(layer: int):
        cache: dict[str, Any] = {}

        def hook(_module, inputs):
            if not inputs:
                return inputs
            step = calls.get(layer, -1)
            calls[layer] = step + 1
            if step < 0:                                   # the prompt pass is never steered
                return inputs
            hidden = inputs[0]
            if hidden.dim() != 3 or hidden.shape[0] != count or hidden.shape[1] != 1:
                raise RuntimeError(f"expected a KV-cached decode step of shape [{count}, 1, width] at layer {layer}, got "
                                   f"{tuple(hidden.shape)}: steering would touch prompt positions")
            if not cache:
                cache["index"] = torch.tensor(union[layer], device=hidden.device, dtype=torch.long)
                cache["delta"] = torch.tensor(deltas[layer], device=hidden.device, dtype=torch.float32)
            mask = active(step)
            if layer == layers[0]:
                step_masks.append(mask)
            if not mask.any():
                return inputs
            delta = cache["delta"] * torch.tensor(mask, device=hidden.device, dtype=torch.float32)[:, None]
            modified = hidden.clone()
            modified[..., cache["index"]] += delta[:, None, :].to(hidden.dtype)
            return (modified, *inputs[1:])
        return hook

    settings: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": False, "use_cache": True,
                                "pad_token_id": runtime.tokenizer.pad_token_id}
    settings.update(runtime.generation_settings())
    settings.update(control_settings())
    started = time.perf_counter()
    with runtime.lock:
        try:
            for layer in layers:
                handles.append(runtime.steering_module(layer).register_forward_pre_hook(hook_for(layer)))
            with torch.inference_mode():
                output = runtime.model.generate(input_ids=input_ids, attention_mask=attention, **settings)
        finally:
            for handle in handles:
                handle.remove()
    elapsed = time.perf_counter() - started
    stop = set(settings.get("eos_token_id") or [])
    configured = runtime.model.generation_config.eos_token_id
    stop |= set(configured if isinstance(configured, (list, tuple)) else [configured]) | {runtime.tokenizer.eos_token_id}
    out = []
    for r in range(count):
        tokens = output[r, input_ids.shape[1]:].tolist()
        length = next((i + 1 for i, token in enumerate(tokens) if token in stop), len(tokens))
        own_steps = max(length - 1, 0)          # the batch decodes on after a short row has finished; count its own steps
        steered = int(sum(bool(mask[r]) for mask in step_masks[:own_steps]))
        body = tokens[:length - 1] if length and tokens[length - 1] in stop else tokens[:length]
        row = rows[r - 1] if r else None
        out.append({"variant": row["variant"].name if row else "unsteered", "family": row["variant"].family if row else "none",
                    "response": runtime.decode_response(torch.tensor(body)), "generated_tokens": length,
                    "alpha": row["alpha"] if row else 0.0, "neurons": row["neurons"] if row else 0,
                    "layers": row["layers"] if row else [], "residual_update": row["residual_update"] if row else 0.0,
                    "steered_steps": steered, "decode_steps": own_steps,
                    "latency_seconds": round(elapsed, 3), "spec": row["variant"].to_dict() if row else None})
    return out


__all__ = ["Variant", "OVERRIDES", "thirds", "subset", "residual_norm", "resolve", "generate_variants"]
