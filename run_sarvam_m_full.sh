#!/usr/bin/env bash
# Every experiment for Sarvam-M 24B (dense Mistral, 4-bit), from recognition neurons to the KG steering study --
# the same sequence Llama-2-13B-chat went through (run_llama2_full.sh), plus the steering-modes and KG studies.
#
#   bash run_sarvam_m_full.sh                    # all stages in order
#   bash run_sarvam_m_full.sh smoke              # quick checks only (architecture + 3-message generation)
#   bash run_sarvam_m_full.sh battery single     # only the named stages (rerun a failed stage this way)
#
# Stages (each writes below results/sarvam_m_24b_* or results/<study>/sarvam_m_24b; logs in results/sarvam_m_24b_logs/):
#   smoke        architecture check with weights + 3 steering-modes replies (minutes; run this first)
#   recognition masking generation panels causal calibrate install heldout judge2 export
#                the per-model pipeline (run_model_pipeline.sh), one stage at a time
#   masking_rest scripts 14_-20_ of the masking stage only (resume after 06_-13_ have finished)
#   freeze       snapshot the installed panels, policy and evidence (needed by the two-judge studies)
#   twojudge     why contexts were rejected, two-judge consensus policy, second held-out comparison
#   v3           prompt ablation and steering-method comparison (calibration messages)
#   battery      unified causal validation battery (English + Hinglish), cross-model summary
#   single       single-neuron interventions
#   modes        steering-modes study (generate, score, report)
#   kg           KG-guided steering study (needs modes)
# The confirmatory study, E5-v1 and E5-v2 follow; their per-model settings are chosen from this model's own results
# (see docs/SARVAM_M.md).  One model on the GPU at a time; the GPU is shared, so check nvidia-smi first.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MINDMATE_MODEL=sarvam_m
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
MODEL=sarvam_m
TAG=sarvam_m_24b
LOGS=results/${TAG}_logs
mkdir -p "$LOGS"
CORE=(recognition masking generation panels causal calibrate install heldout judge2 export)
STAGES=("$@")
[[ ${#STAGES[@]} -eq 0 ]] && STAGES=("${CORE[@]}" freeze twojudge v3 battery single modes kg)
run() {      # run <stage> <command...>: log to file and terminal, stop the script if the command fails
    local stage="$1"; shift
    echo "===== $(date '+%F %T')  ${stage}: $* =====" | tee -a "$LOGS/${stage}.log"
    "$@" 2>&1 | tee -a "$LOGS/${stage}.log"
}
python3 -c "import experiment_model as m; m.require_downloaded()"
for STAGE in "${STAGES[@]}"; do
    case "$STAGE" in
    smoke)
        run smoke python3 inspect_llama_architecture.py --load-weights
        run smoke python3 -c '
import experiment_model as m, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from backend.config import SYSTEM_PROMPT
tok = AutoTokenizer.from_pretrained(m.EXPERIMENT_MODEL_ID)
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(m.EXPERIMENT_MODEL_ID, device_map="auto", dtype=torch.bfloat16, quantization_config=q)
print("GPU GiB after load:", round(torch.cuda.max_memory_allocated() / 2**30, 1))
for text in ("I have been feeling really low and cannot sleep.", "Aaj bahut akela feel ho raha hai, kya karun?"):
    ids = tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
                                  add_generation_prompt=True, return_tensors="pt").to(model.device)
    out = model.generate(ids, max_new_tokens=120, do_sample=False, pad_token_id=tok.eos_token_id)
    reply = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    print("USER:", text); print("REPLY:", reply.strip()); assert "<think>" not in reply, "reasoning was not switched off"
print("smoke OK")' ;;
    recognition|masking|generation|panels|causal|calibrate|install|heldout|judge2|export)
        run "$STAGE" bash run_model_pipeline.sh "$MODEL" "$STAGE" ;;
    masking_rest)
        # The rest of the masking stage, from 14_ on: the first run (2026-12-02) finished 06_-13_ (~44 h) and stopped
        # in 15_ on packed 4-bit weights.  14_ reruns because its raw prompt gave Sarvam-M empty replies (see
        # experiment_model.CHAT_WRAPPED_PROMPT_MODELS).  Same scripts and arguments as run_model_pipeline.sh masking.
        for SCRIPT in 14_single_joy_neuron_steering.py 15_direction_and_logit_analysis.py \
                      16_visualize_steering_direction.py 17_rank_all_joy_actuator_neurons.py \
                      18_rank_all_top1pct_joy_actuators.py 19_test_top_joy_actuators.py \
                      20_llama_recognition_generation_overlap.py; do
            run masking python3 "$SCRIPT"
        done ;;
    freeze)
        if [[ -f results/frozen_v2/${TAG}/manifest.json ]]; then
            run freeze python3 -m generation_analysis.freeze_v2 --verify --models "$MODEL"
        else
            run freeze python3 -m generation_analysis.freeze_v2 --models "$MODEL"
        fi ;;
    twojudge)
        run twojudge python3 -m generation_analysis.diagnose_calibration
        run twojudge python3 -m generation_analysis.consensus_policy
        run twojudge python3 -m generation_analysis.holdout2 --stages generate score report ;;
    v3)
        run v3 python3 -m generation_analysis.v3_prompts --stages generate score report
        run v3 python3 -m generation_analysis.v3_methods --stages screen screen_score screen_report --prompt kg_v2
        run v3 python3 -m generation_analysis.v3_methods --stages calibrate calibrate_score select --prompt kg_v2 ;;
    battery)
        MINDMATE_VALIDATION_HINGLISH=1 run battery python3 -m generation_analysis.neuron_validation --model "$MODEL" all
        run battery python3 -m generation_analysis.neuron_validation summary ;;
    single)
        run single python3 -m generation_analysis.single_neuron --model "$MODEL" all ;;
    modes)
        run modes python3 -m generation_analysis.steering_modes --model "$MODEL" --stages generate score report ;;
    kg)
        run kg python3 -m generation_analysis.steering_kg --model "$MODEL" --stages generate score report ;;
    *)
        echo "Unknown stage: $STAGE" >&2; exit 2 ;;
    esac
    echo "===== $(date '+%F %T')  finished stage: ${STAGE} =====" | tee -a "$LOGS/progress.log"
done
echo "ALL REQUESTED SARVAM-M STAGES FINISHED: ${STAGES[*]}" | tee -a "$LOGS/progress.log"
