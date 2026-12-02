# Sarvam-M 24B: replication through the full pipeline

**Status (2026-12-02):** smoke and recognition done. Masking scripts 06_–13_ done; the run stopped in 15_ (see "First
full run" below) and resumes with `bash run_sarvam_m_full.sh masking_rest …`. Sarvam-M is the fifth model. It is a dense model of the Mistral
architecture with Hindi and Hinglish support.

## Why Sarvam-M

E5-v2 ended at α = 0 for Sarvam-30B. Sarvam-30B is our only model that is both non-Llama and mixture-of-experts.
Sarvam-M comes from the same company and has the same Indian-language focus, but it is **dense**. Running it through
the identical pipeline separates two explanations:

- **Steering works on Sarvam-M:** the Sarvam-30B failure points to its mixture-of-experts design (or the different
  steering site it needs).
- **Steering fails on both:** the failure points to the Sarvam models themselves.

Sarvam-30B weights were removed from the cache on 2026-11-30 to free disk space. All its results are kept. Its exact
revision is recorded in `results/sarvam30b_removed_revision.json`.

## Setup changes

**Registration-locked files are untouched.** The E5-v1 and confirmatory registrations fingerprint their code, including
`backend/config.py`, `e5_selective.py`, `steering_modes.py` and `confirmatory.py`. These files stay byte-identical, and
both `check_registration()` calls pass.

- **`backend/model_extensions.py`** (loaded from `backend/__init__.py`):
  - Registers `sarvam_m`: `sarvamai/sarvam-m`, 4-bit NF4, `enable_thinking=False`, results tag `sarvam_m_24b`.
  - While Sarvam-30B is not on disk, the chat starts with Llama 3.1. The registered default returns once Sarvam-30B is
    downloaded again.
- **`experiment_model.py`:**
  - `--model sarvam_m` selects Sarvam-M even in locked modules, whose pre-load check maps only the four original keys.
    Without this, an unknown key silently analysed Llama.
  - A `--model` that contradicts `MINDMATE_MODEL` is refused.
  - Every experiment prompt for Sarvam-M is built with reasoning off. Its chat template turns reasoning ON unless told
    otherwise, and the scripts call `apply_chat_template` in about eight places. Other models and the judges are
    unaffected.
- **Unlocked modules:** their pre-load check includes `sarvam_m`. These are `turn_evaluation`, `neuron_validation`,
  `single_neuron`, `steering_kg`, `e5v2` and `e5v2_stage4_gpu`.
- **`neuron_validation.MODELS` and `freeze_v2.MODELS`:** include `sarvam_m` and use the generic (Llama-style) path.
- **Phases 4–6:** E5-v1 and confirmatory runs for Sarvam-M must also leave the locked files unchanged. Their
  per-model settings will go in new, separately registered files.
- **4-bit loading (found in the smoke test, 2026-11-30):**
  - The 19 recognition and masking scripts call `from_pretrained` themselves, in bf16. Sarvam-M (47 GB) does not fit
    the 48 GB GPU that way; it spilled to the CPU.
  - `experiment_model` now adds the same NF4 settings as `common.load_model`. This applies to Sarvam-M's checkpoint
    only, and only when a script passes no quantization of its own.
  - 4-bit weights are stored packed, so code that reads weight matrices now uses `dense_weight()` (dequantized) or
    `linear_shape()`. These are `build_steering_panels.py` (panel construction), `13_`, `16_`, `18_` and
    `inspect_llama_architecture.py`. Without this, panels would have been built from packed bytes, with no error.
  - For the bf16 models both helpers return the original tensor and shape, so their results are unchanged.
  - Tested on a small random Mistral model:
    - dequantized weights correlate 0.996 with the originals;
    - forward passes and `down_proj` hooks work;
    - other checkpoints stay bf16.
  - Sarvam-M, like Sarvam-30B, is analysed in 4-bit; the Llama-family models are analysed in bf16. Report this as a
    difference.
- **First full run (stopped 2026-12-02 14:06, after ~44 h of masking):**
  - **Weight reads missed in 15_, 17_ and 19_.** The audit of scripts that read weight matrices had been cut short, so
    these three still read packed 4-bit weights. 15_ failed at once (hidden size read as 83,886,080). They now use
    `dense_weight` / `linear_shape`. `dense_weight` keeps the last dequantized matrix, because 17_ reads one column
    per neuron. Scripts 06_–13_ read no weights directly (13_ was already fixed), so their results stand.
  - **Raw prompts give Sarvam-M empty replies.** The single-neuron scripts 14_, 15_, 16_ and 19_ continue a raw text
    prompt with no chat template. Sarvam-M's first token for it is end-of-sequence, so 14_ recorded a one-token,
    empty reply at every α. The other four models all continued the text for 80 tokens.
    - For Sarvam-M only (`experiment_model.CHAT_WRAPPED_PROMPT_MODELS`), these scripts now give the same text as one
      chat user turn (reasoning off).
    - Llama 3.1, Llama-2 and EmoLLaMA still get byte-identical raw prompts (checked).
    - The empty raw-prompt result is kept in `results/sarvam_m_24b_steering/14_single_joy_neuron_steering_raw_prompt`.
    - Report this as a protocol difference: Sarvam-M's single-neuron results come from a chat-formatted prompt.
  - The `masking_rest` stage reruns 14_–20_ only.
- **Tokenizer:** transformers warns about a "Mistral regex" bug. Checked: the pre-tokenizer is identical with and
  without `fix_mistral_regex`, and 12,213 project messages tokenize identically, so no change is needed.

## Phase 1–3: ready now (`run_sarvam_m_full.sh`)

These are the same stages as Llama-2 (`run_llama2_full.sh`), plus the steering-modes and KG studies:

- **Core pipeline:** recognition → masking → generation → panels → causal → calibrate → install → heldout → judge2 →
  export.
- **Then:** freeze, twojudge, v3, battery (English + Hinglish), single, modes, kg.

## Phase 4–6: after Phase 3, settings chosen from Sarvam-M's own results

These need per-model settings that, by each study's design, come from the model's earlier results. They must not be
filled in before those results exist.

| Study | What must be added | Then run |
|---|---|---|
| Confirmatory | The locked condition (`confirmatory.LOCKED`), chosen from Sarvam-M's modes / kg / v3 results by the same rule as the other models. A **separate registration**: the 2f4ce57 pre-registration covers four models. | `python3 -m generation_analysis.confirmatory --model sarvam_m --stages generate score report` |
| E5-v1 | The tag in the E5 tables (`e5_common`), without changing the frozen four-model E5-v1 artifacts (7ec54ce). Then calibrate, then a **separate freeze** for Sarvam-M. | `python3 -m generation_analysis.e5_selective --model sarvam_m --stages calibrate`, then `dev-generate`, `dev-score`, freeze, `generate`, `score`, `report` |
| E5-v2 | The Stage 3 variant matrix (the dense-model matrix, as for Llama). The **frozen** A1 rule and Stage 4 procedure are applied unchanged: a replication, not a new search. | `python3 -m generation_analysis.e5v2 --model sarvam_m --stages ablate-generate ablate-score`, then Stage 4 and held-out v2 |

## Integrity

- Sarvam-M uses the frozen E5-v2 rule. Nothing about the four original models' E5-v2 freeze or results changes.
- Sarvam-M's own E5-v1 and confirmatory runs need their own registrations before their held-out runs.
- The judges are unchanged: Qwen2.5-7B and Gemma-3-27B. Neither is from Sarvam-M's family.
