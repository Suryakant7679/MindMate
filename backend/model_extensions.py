"""Chat models added after the E5-v1 and confirmatory registrations.

``backend/config.py`` is part of the code that those registrations fingerprint
(results/e5_selective/preregistration.json, results/confirmatory/preregistration.json), so it must stay byte-identical.
Models added later are registered here, in the same ``MODEL_REGISTRY``, when the ``backend`` package is imported.  The
four registered models and their settings are untouched.
"""
from __future__ import annotations

import os
from pathlib import Path

from . import config
from .config import MODEL_REGISTRY, ModelConfig, ModelSpec

# Sarvam-M (24B, dense MistralForCausalLM, Apache-2.0): the replication model for the full E1 -> E5-v2 pipeline
# (docs/SARVAM_M.md).  47 GB in bf16, so it is loaded in 4-bit NF4 (as Sarvam-30B and the judges).  Its chat template
# turns reasoning ON unless enable_thinking is False, so reasoning is off here (chat) and in every experiment prompt
# (experiment_model._thinking_default).
SARVAM_M = ModelSpec("sarvam_m", "Sarvam-M 24B", "Dense Indic-language replication model (Mistral architecture)",
                     ModelConfig(model_id="sarvamai/sarvam-m", load_in_4bit=True, enable_thinking=False,
                                 results_tag="sarvam_m_24b"), gpu_gib=16)
MODEL_REGISTRY.setdefault(SARVAM_M.key, SARVAM_M)


def _cached(model_id: str) -> bool:
    root = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    return any((root / ("models--" + model_id.replace("/", "--")) / "snapshots").glob("*/config.json"))


# Sarvam-30B, the chat's start-up model since 2026-11-21, was removed from the cache on 2026-11-30 (revision in
# results/sarvam30b_removed_revision.json).  While it is absent the chat starts with Llama 3.1-8B; once it is downloaded
# again, the registered default applies unchanged.
if not _cached(MODEL_REGISTRY[config.DEFAULT_MODEL].config.model_id):
    config.DEFAULT_MODEL = "llama"
    config.DEFAULT_MODEL_ID = config.LLAMA_CONFIG.model_id
