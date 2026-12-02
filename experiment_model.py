"""Which model the experiment scripts analyse.

Every analysis script (recognition scripts in this folder and the
``generation_analysis`` package) reads its model id, result-folder prefix and
layer/width expectations from here.  The model is chosen with the environment
variable ``MINDMATE_MODEL`` (a key of ``backend.config.MODEL_REGISTRY``):

    MINDMATE_MODEL=llama2 python3 generate_full_selectivity.py

Unset, it is ``llama`` (Llama 3.1-8B), so existing commands and result folders
are unchanged.  ``run_model_pipeline.sh`` runs the whole sequence for one model.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from backend.config import MODEL_REGISTRY
from backend.models import cache_dir, is_downloaded


def _key_from_argv() -> str | None:
    """``--model <registry key>`` on the command line, if any.  Modules registered before a model was added (their code
    is fingerprinted, so it cannot change) map only the four original keys to MINDMATE_MODEL before importing this
    file; for a later key (sarvam_m) the mapping happens here instead of silently analysing Llama."""
    if "--model" in sys.argv:
        index = sys.argv.index("--model")
        if index + 1 < len(sys.argv) and sys.argv[index + 1] in MODEL_REGISTRY:
            return sys.argv[index + 1]
    return None


_ARG_KEY, _ENV_KEY = _key_from_argv(), os.environ.get("MINDMATE_MODEL")
if _ARG_KEY and _ENV_KEY and _ARG_KEY != _ENV_KEY:
    raise SystemExit(f"--model {_ARG_KEY} contradicts MINDMATE_MODEL={_ENV_KEY}; set one of them.")
if _ARG_KEY and not _ENV_KEY:
    os.environ["MINDMATE_MODEL"] = _ARG_KEY
EXPERIMENT_KEY = os.environ.get("MINDMATE_MODEL", "llama")
if EXPERIMENT_KEY not in MODEL_REGISTRY:
    raise SystemExit(f"MINDMATE_MODEL={EXPERIMENT_KEY!r} is not one of: {', '.join(MODEL_REGISTRY)}.")
EXPERIMENT_SPEC = MODEL_REGISTRY[EXPERIMENT_KEY]
EXPERIMENT_MODEL_ID = EXPERIMENT_SPEC.config.model_id
EXPERIMENT_TAG = EXPERIMENT_SPEC.config.results_tag

# (transformer layers, MLP intermediate width).  Used when the checkpoint's config.json is not on
# disk yet; when it is, the values are read from it instead.
_KNOWN_SHAPES = {"llama": (32, 14336), "llama2": (40, 13824), "emollama": (32, 11008), "sarvam_m": (40, 32768)}


def _shape() -> tuple[int, int]:
    root = cache_dir() / ("models--" + EXPERIMENT_MODEL_ID.replace("/", "--")) / "snapshots"
    for path in [Path(EXPERIMENT_MODEL_ID) / "config.json", *root.glob("*/config.json")]:
        if path.exists():
            config = json.loads(path.read_text(encoding="utf-8"))
            config = config.get("text_config", config)
            if "num_hidden_layers" in config and "intermediate_size" in config:
                return int(config["num_hidden_layers"]), int(config["intermediate_size"])
    if EXPERIMENT_KEY in _KNOWN_SHAPES:
        return _KNOWN_SHAPES[EXPERIMENT_KEY]
    raise SystemExit(f"The layer count and MLP width of {EXPERIMENT_MODEL_ID} are unknown until it is downloaded.")


EXPERIMENT_NUM_LAYERS, EXPERIMENT_MLP_WIDTH = _shape()


def top_k(percent: float) -> int:
    """Neurons per layer for a top-percentage panel (same integer rule as the extraction scripts)."""
    return int(EXPERIMENT_MLP_WIDTH * percent / 100.0)


def _thinking_default() -> None:
    """Build every experiment prompt with the model's configured ``enable_thinking``, as the chat backend does.

    Some chat templates (Sarvam-M) switch reasoning ON unless ``enable_thinking=False`` is passed, and the experiment
    scripts call ``tokenizer.apply_chat_template`` in several places.  For a generic-runtime model with a configured
    flag, the flag becomes the default of that call for this model's tokenizer only (judges and other tokenizers
    are untouched; an explicit argument still wins).  Llama, Llama-2 and EmoLLaMA set no flag, so nothing changes for
    them; Sarvam-30B has its own runtime and is excluded.
    """
    flag = EXPERIMENT_SPEC.config.enable_thinking
    if flag is None or EXPERIMENT_SPEC.runtime != "generic":
        return
    from transformers import PreTrainedTokenizerBase
    original = PreTrainedTokenizerBase.apply_chat_template
    if getattr(original, "_mindmate_thinking", False):
        return
    name = EXPERIMENT_MODEL_ID.rstrip("/").split("/")[-1].lower()

    def apply_chat_template(self, *args, **kwargs):
        if name and name in str(getattr(self, "name_or_path", "")).lower():
            kwargs.setdefault("enable_thinking", flag)
        return original(self, *args, **kwargs)

    apply_chat_template._mindmate_thinking = True  # type: ignore[attr-defined]
    PreTrainedTokenizerBase.apply_chat_template = apply_chat_template  # type: ignore[method-assign]


_thinking_default()


def _quantized_loading() -> None:
    """Load the experiment model in 4-bit NF4 wherever a script calls ``from_pretrained`` itself.

    The recognition and masking scripts (inspect_llama_architecture.py, generate_full_selectivity.py, 05_-20_*) load the
    checkpoint directly in bf16, which is right for Llama 3.1, Llama-2 and EmoLLaMA.  Sarvam-M is 47 GB in bf16 and does
    not fit the 48 GB GPU, so for a generic-runtime model configured with ``load_in_4bit`` the same NF4 settings as
    ``generation_analysis.common.load_model`` (and the chat backend) are added -- for this model's checkpoint only, and
    only when the caller passed no quantization of its own.  Scripts that read weight matrices use ``dense_weight`` /
    ``linear_shape``, which undo the 4-bit packing.
    """
    if not EXPERIMENT_SPEC.config.load_in_4bit or EXPERIMENT_SPEC.runtime != "generic":
        return
    from transformers import PreTrainedModel
    original = PreTrainedModel.from_pretrained.__func__
    if getattr(original, "_mindmate_4bit", False):
        return
    name = EXPERIMENT_MODEL_ID.rstrip("/").split("/")[-1].lower()

    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        if (name in str(pretrained_model_name_or_path).lower() and kwargs.get("quantization_config") is None
                and not kwargs.get("load_in_4bit") and not kwargs.get("load_in_8bit")):
            import torch
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)
            if kwargs.get("device_map") in (None, "auto"):
                kwargs["device_map"] = {"": torch.cuda.current_device()}       # the whole model on the GPU, no offload
        return original(cls, pretrained_model_name_or_path, *args, **kwargs)

    from_pretrained._mindmate_4bit = True  # type: ignore[attr-defined]
    PreTrainedModel.from_pretrained = classmethod(from_pretrained)  # type: ignore[method-assign]


_quantized_loading()


def dense_weight(linear):
    """A linear layer's weight as a dense ``[out_features, in_features]`` tensor.

    A bitsandbytes 4-bit weight is stored packed (shape ``[n/2, 1]``, uint8); reading it as a matrix gives wrong numbers
    without any error.  It is dequantized here.  Any other weight is returned unchanged, so results for the bf16 models
    are identical to before.
    """
    weight = linear.weight
    state = getattr(weight, "quant_state", None)
    if state is None:
        return weight
    # Scripts read one column per neuron inside loops (17_rank_all_joy_actuator_neurons.py), so the last dequantized
    # matrix is kept: weights are never modified in place, and one [hidden, width] bf16 matrix is ~0.3 GB.
    key = (id(weight), weight.data.data_ptr())
    if _DENSE_CACHE.get("key") != key:
        import bitsandbytes.functional as bnb_functional
        _DENSE_CACHE.update(key=key, value=bnb_functional.dequantize_4bit(weight.data, state))
    return _DENSE_CACHE["value"]


_DENSE_CACHE: dict = {}


def linear_shape(linear) -> list[int]:
    """``[out_features, in_features]`` of a linear layer (correct for 4-bit packed weights too)."""
    if getattr(getattr(linear, "weight", None), "quant_state", None) is not None:
        return [int(linear.out_features), int(linear.in_features)]
    return list(linear.weight.shape)


# Models that end a raw (non-chat) prompt at once.  The single-neuron scripts (14_, 15_, 16_, 19_) continue a raw text
# prompt; for Sarvam-M the first generated token is EOS, so every reply was empty at every alpha (the raw-prompt run
# is kept in results/sarvam_m_24b_steering/14_single_joy_neuron_steering_raw_prompt).  For these models the same text
# is given as one chat user turn instead.  The four original models keep the raw prompt, so their results are unchanged.
CHAT_WRAPPED_PROMPT_MODELS = {"sarvam_m"}
PROMPT_FORMAT = "chat_user_turn" if EXPERIMENT_KEY in CHAT_WRAPPED_PROMPT_MODELS else "raw_text"


def encode_steering_prompt(tokenizer, text: str):
    """``tokenizer(text, return_tensors="pt")`` -- or, for a model in ``CHAT_WRAPPED_PROMPT_MODELS``, the same text as a
    single user turn of the model's chat template (reasoning off as configured; no extra BOS)."""
    if PROMPT_FORMAT == "raw_text":
        return tokenizer(text, return_tensors="pt")
    flag = EXPERIMENT_SPEC.config.enable_thinking
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                           tokenize=False, **({} if flag is None else {"enable_thinking": flag}))
    return tokenizer(prompt, return_tensors="pt", add_special_tokens=False)


def require_downloaded() -> None:
    """Experiments never download weights implicitly."""
    if not is_downloaded(EXPERIMENT_MODEL_ID) and os.environ.get("MINDMATE_ALLOW_DOWNLOAD") != "1":
        raise SystemExit(f"{EXPERIMENT_MODEL_ID} is not downloaded. Run `hf download {EXPERIMENT_MODEL_ID}` first "
                         "(or set MINDMATE_ALLOW_DOWNLOAD=1).")
