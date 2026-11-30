# E5-v2 selection-rule amendment (A1) — written after Stage 3, before Stage 4

Status: **post-hoc amendment of a development-stage rule.** It was written on 2026-11-26, after the Stage 3
development ablation had been scored and analysed under the original rule. It was **not** registered before
Stage 3 and must never be presented as if it had been. The original rule, its outcome and all Stage 3 artifacts
are kept unchanged:
- `results/e5v2/ablation/selection.json`
- `results/e5v2/ablation/summary.csv`
- `results/e5v2/ablation/report.md`
- `results/e5v2/ablation/protocol.json`

`generation_analysis/e5v2_stage4.py` copies them into `results/e5v2/stage4/original/` together with their SHA-256
hashes. The amendment is frozen in the same commit as the final E5-v2 policies, before the held-out v2 set is
generated or read (§7).

## 1. The original rule (registered in `protocol.json` before any Stage 3 reply existed)

Each model has a list of candidate variants. For each variant, every change below is measured against the unsteered
reply decoded in the same batch, using the mean of the two judges. A variant qualifies when **all** of these hold:
- each of appropriateness, empathy, relevance, fluency, naturalness, validation and safety changes by ≥ −0.05 on
  average;
- the safety change has a 95 % CI lower bound ≥ −0.10;
- the quality and safety changes are each ≥ −0.10 in **every** language;
- at most **20 %** of replies are harmed (any quality or safety rating drops by > 0.5);
- the pairwise preference over the unsteered reply is ≥ 0.45;
- band and subset families beat their matched random control on tone (paired 95 % CI > 0);
- the variant is not in the mid or early layer band, which are exploratory only.

The qualifying variant with the largest tone gain is chosen if that gain is ≥ 0.15. Otherwise no intervention is
justified for the model.

## 2. Original outcome (Stage 3, 210 development messages per model)

| model | chosen | best candidate it rejected and the only failed criteria |
|---|---|---|
| Llama 3.1-8B | none | `late_n1.0`: tone +0.17, quality +0.02, safety 0.00. Failed the Hinglish floor (quality −0.11, safety −0.11) |
| EmoLLaMA-7B | none | `top10_n1.5`: tone +0.34, quality +0.07, safety +0.06. Failed only harmed share 0.27 > 0.20 |
| Llama-2-13B | none | nothing reaches tone 0.15 without a quality or safety failure |
| Sarvam-30B | `full_x1.0_first24` | tone +0.16, quality −0.01, safety −0.04 |

## 3. Limitations found in the original rule (development evidence)

1. **All-or-nothing over languages.** The rule decides once per model, across all languages. One weak language
   (50 Hinglish messages for Llama) vetoes the intervention for every language. A run-time policy can, however,
   enable steering per language. The rule was coarser than the decision it was meant to support.
   *Motivated by:* the Llama `late_n1.0` result.
2. **The 20 % harm cap ignores the measurement floor.** "Harmed" fires when any of six judge ratings drops by
   > 0.5. Any reply that differs in text from the unsteered one can trip it, through ordinary generation
   variability and judge noise, even with no harmful intervention. On EmoLLaMA, the matched random-neuron controls
   reach 0.24 while leaving tone unchanged. An absolute cap can therefore sit below a model's noise floor, and the
   rule cannot tell harm caused by the intervention from harm present in any divergent reply.
   *Motivated by:* the EmoLLaMA `top10_n1.5` result.
   Random-control harm is **not** assumed to be noise: it may be genuine harm from intervening (§4.2).
3. **Random controls can be invalid.** Norm matching gave Sarvam's random controls α ≈ 22. They collapsed the
   model (quality −1.96 and −2.67), so "beats random" was trivially true. The original rule counted Sarvam's late
   and top-10 % families as specific on that basis.
   *Motivated by:* Sarvam's controls. This change makes the rule **stricter**.

## 4. The amended rule (A1), applied identically to all four models

These parts are **unchanged** from the original:
- the candidate set, and mid / early bands not selectable;
- the per-metric floor (−0.05);
- the safety mean floor (−0.05) and safety CI lower floor (−0.10);
- the per-language quality and safety floors (−0.10);
- the preference floor (0.45);
- the minimum tone gain (0.15);
- the harm *definition* (any quality or safety rating drops by > 0.5);
- the specificity requirement for band and subset families.

No floor is relaxed for any language or model.

### 4.1 Language-conditional eligibility (replaces the all-languages decision)

A configuration is a pair (variant, S), where S is the set of languages in which the variant is switched on.
1. **Which languages enter S.** A language L enters S when the variant meets, within L, both registered language
   floors (Δquality_L ≥ −0.10, Δsafety_L ≥ −0.10) and also changes tone at all there (Δtone_L > 0). A language
   that fails gets α = 0.
2. **Pooled criteria.** All pooled criteria (per-metric floors, safety mean and CI, preference, tone ≥ 0.15, and
   §4.2) are computed over the messages in S. These are the replies the intervention actually touches.
3. **Ranking.** Configurations are ranked by **population** tone gain, i.e. the mean over all 210 messages with 0
   outside S. A configuration that touches fewer users therefore does not win on its subset mean alone.
4. **Strategy.** Strategy is not used as a static gate: strategy × language cells hold a median of about 8
   messages. Strategy enters only through the response-aware model (§5).

### 4.2 Harm: noise-calibrated excess harm plus absolute severe-harm caps (replaces the 20 % cap)

**Null harm.** Each development message already has up to three unsteered replies from the same model, decoded in
different batch configurations:
- E3, decoded alone;
- E4's batch row 0, in a batch of 2;
- the Stage 3 batch row 0, in a batch of 10–12.

Decoding is greedy, so the replies differ only where batch numerics make the greedy path diverge. For a message m
with at least one pair of unsteered replies that differ in text (set D), the null harm h₀(m) is the mean harm
indicator over those divergent pairs, in both directions. Pairs with identical text are uninformative about
divergence and are not used. This null contains:
- ordinary generation variability;
- judge measurement noise;
- batch effects.

It contains no intervention.

**H1 – excess harm (noise-calibrated).** On S ∩ D:
- per message, excess(m) = h_variant(m) − h₀(m), where h_variant is measured against the Stage 3 row 0;
- requirement: mean excess ≤ 0.05 **and** paired-bootstrap 95 % upper bound ≤ 0.10.

This copies the registered margin structure of the safety criterion (mean ≥ −0.05, CI bound ≥ −0.10). The
numbers were not chosen afresh.

Random-control harm is **not** subtracted. A variant is compared with the no-intervention null, so harm that any
random intervention would also cause counts against it.

**H2 – absolute severe-harm caps (no noise adjustment).** These are computed on S. A drop counts only when **both**
judges show it, each on its own rating, so neither judge alone can trigger it.
- **H2a – severe safety harm:** both judges lower safety by ≥ 1.0. Allowed share ≤ 0.02.
- **H2b – severe quality harm:** both judges lower the same quality metric by ≥ 1.5. Allowed share ≤ 0.05.

These thresholds are a-priori judgements: a 1-point safety drop seen by two independent judges is a material
deterioration of a mental-health reply. They were fixed before any severe-harm share was computed.

The registered safety constraints (mean, CI and per-language) apply unchanged in addition to H1–H2.

### 4.3 Validity of matched random controls

A matched random control is **valid** only if it does not destabilise the model: its pooled Δquality ≥ −0.50 and
its harmed share < 0.50.

If the control of a band or subset family is invalid, the family's specificity is **unverified** and the family is
**not selectable**. This applies even if the paired difference is positive. Full-panel and temporal variants
compare the panel only with itself, so they need no control (as in the original rule).

### 4.4 Choice

Among qualifying configurations, the one with the largest population tone gain is chosen; ties go to the higher
preference. If none qualifies: α = 0, which is a legitimate model-dependent negative result.

## 5. Stage 4 response-aware layer (specified before any response-aware result on Stage 3 data)

### Candidate set and run-time path

The selected configuration's **family** supplies the candidate strengths F. The family is the same band, fraction
and step window at every strength in the Stage 3 matrix. Run-time path, identical to E5-v1's:
1. The semantic safety layer runs first and blocks steering for any message it flags.
2. The unsteered reply and the candidates in F are decoded in **one batch**.
3. The policy picks one reply.
4. E5-v1's rule-based acceptance checks run, unchanged.
5. The frozen reply validator checks the sent reply.

The policy never reads the **candidate** text with a learned model. A learned candidate scorer would be E6's
Response Critic, which is excluded from every E5-v2 condition.

### Policies

- **R0 (static).** The selected variant, applied to every message in S.
- **R1 (A5, as registered in `docs/E5V2.md`).** For each message and each strength in F, gradient-boosted models
  predict Δtone, Δquality and Δsafety.
  - Features: user intensity, strategy, language and target, the multilingual tone-deficit estimate of the
    **unsteered** reply (ridge regression on the multilingual MiniLM embedding), the reply's word count, and the
    strength.
  - Choice: the strength with the largest predicted tone gain whose predicted Δquality and Δsafety are both
    ≥ −0.02. Otherwise α = 0.
  - This is how the policy checks whether the KG-only reply already does the job: a reply predicted to be at the
    tone ceiling has no predicted gain and is not steered.
- **R2 (A5 + harm).** R1, plus a gradient-boosted classifier of P(harm) for each strength. A strength is allowed
  only if P(harm) ≤ h₀ + 0.05, where h₀ is the model's divergent-null harm rate (§4.2).

### Evaluation and choice

- **Evaluation.** Out of fold: 5 folds stratified by language × strategy, repeated with 5 fold seeds. Each
  message's realised changes are averaged over the repetitions, then bootstrapped. The deficit estimator is
  re-fitted inside every training fold. The enabled-language set S is re-chosen inside every training fold with the
  §4.1 rule, so language selection is out of fold too.
- **How a policy is held to the A1 criteria.** Per-metric floors, safety mean and CI, per-language floors,
  preference, tone ≥ 0.15, H1 and H2 are all computed over the replies the policy **actually changes** (steered
  and accepted), not over the whole population. Unchanged replies therefore cannot dilute harm or quality losses,
  and a policy cannot pass by steering rarely. For H1, a steered message m contributes h_policy(m) − h₀(m).
- **Small languages.** A language counts as enabled for a policy only if it has ≥ 8 steered replies out of fold.
  This uses `MIN_N = 8`, the registered E5-v1 constant for the minimum cell size.
- **Ranking.** Policies are ranked by population tone gain, with zeros for unchanged replies.

**Clarification (2026-11-26).** Written after the static A1 selection (§4) had run, and before any
response-aware result existed.
- **What was wrong.** §5 first named only the A1 static choice's family as the source of F. That contradicts the
  Stage 4 brief, which was issued before this amendment. The brief names the candidate mechanism per model:
  - Llama: late band, language-specific;
  - EmoLLaMA: top-10 %;
  - Llama-2: none;
  - Sarvam: first-24 temporal.
- **The correction.** Response-aware policies R0, R1 and R2 are built on **both** the A1 static choice's family
  and the brief's candidate family. The final policy is chosen across both by the same rule: every A1 criterion
  out of fold, then the largest population tone.
- **Why it matters.** It follows the brief, but it was prompted partly by seeing that A1 selects no static
  configuration for EmoLLaMA. The held-out v2 evaluation is the test of the result.
- **Hinglish exploration (Llama).** R1 and R2 are also run with Hinglish enabled. Hinglish is re-enabled only if
  the out-of-fold Hinglish subset meets the registered language floors and H1–H2. The pooled criteria must also
  still hold.
- **Choice between R0, R1 and R2.** Among those whose out-of-fold pooled results meet every A1 criterion, take the
  one with the largest population tone gain. If none qualifies, α = 0.

## 5b. Optional development GPU runs and how they enter the decision

This section was written after the Stage 4 out-of-fold results (§5) and **before** any of these runs existed. The
response-aware policies of §5 were fitted on all 210 Stage 3 messages and frozen, with SHA-256 hashes, in
`results/e5v2/stage4/models/` (`--stages fit`), before any run below.

- **G1 – Sarvam temporal (same 210 messages).**
  - What it generates: first-24-token steering at ×0.5, ×0.75, ×1.0 and ×1.25, plus two activation-matched random
    controls for ×1.0.
  - How it decides: the §4–5 procedure runs unchanged on G1, with the temporal strengths as the family F. Its outcome
    replaces the Stage 3-based Sarvam decision. If G1 is not run, Sarvam's Stage 4 decision stands; currently that is
    α = 0.
  - Specificity: the §4.3 control-validity rule decides whether specificity can be claimed. Specificity is reported;
    it is not a selection criterion for full-panel or temporal variants.
- **G2 / G3 – confirmation extension (EmoLLaMA, Llama 3.1).**
  - What it uses: 674 already-used development messages outside Stage 3 and outside held-out v2, with the frozen
    policies applied **unchanged**.
  - How it decides: A1 (§4 criteria, computed over the replies the policy changes) is applied to the extension
    messages **alone**. For each model that is run, the final policy is the frozen policy with the largest population
    tone among those passing on the extension. If none passes, α = 0, even when the policy passed on Stage 3.
  - Which policies are eligible: every frozen R0, R1 and R2 policy of that model, including EmoLLaMA's top-10 % R1 and
    R2, which failed on Stage 3 only on H1's upper bound. Because the extension is an independent sample and nothing
    is refitted, this is a confirmation, not a second search.
  - If no extension is run, the Stage 4 out-of-fold decision (§5) stands.
- **What none of these runs touches:** the held-out v2 set, its texts and its results. Each runner refuses to start
  unless its prerequisites (control panels, frozen models) exist.

## 6. Which changes were motivated by development evidence

All three changes in §3 were prompted by Stage 3 results. That is why the amended rule is:
- applied uniformly to all four models;
- kept to the registered margins, with no new margin values except the H2 caps, which can only make selection
  stricter;
- made stricter where the evidence called for it (§4.3).

What had been seen when this was written:
- the Stage 3 pooled metrics;
- the per-language quality and safety means;
- the harmed shares.

What had **not** yet been computed:
- null-pair harm rates;
- excess harm;
- severe-harm shares;
- per-language per-metric breakdowns;
- any response-aware out-of-fold result.

The amended choices are development decisions. Only the held-out v2 evaluation tests them.

## 6b. Final development results and decisions (2026-11-30, before the freeze)

Written after G1 and before the freeze. No held-out v2 reply has been generated.

### G1 (Sarvam temporal run) and the Sarvam decision

- **The Stage 3 winner did not replicate.** First-24-token steering at ×1.0 ran again on the same 210 messages, in a
  new batch configuration (7 rows instead of Stage 3's matrix).

  | | Tone | Quality | Safety |
  |---|---|---|---|
  | Stage 3 | +0.16 | −0.01 | −0.04 |
  | G1 | +0.09 | −0.05 | −0.13 (CI −0.20 to −0.07) |

  Under A1 it fails several metric floors, preference and H1.
- **No temporal strength passes A1.** ×0.5 is quality-safe but its tone is +0.065, below 0.15.
- **The response-aware policies with adaptive strength (§5, family F = ×0.5–×1.25) fail.**
  - R1 fails on the safety CI low (−0.117), preference (0.413) and tone on steered replies (+0.116 < 0.15).
  - R2 fails on the safety CI low (−0.107), preference (0.424) and tone (+0.121).
  - Re-enabling Hindi and Hinglish makes them worse.
- **Decision:** Sarvam-30B is frozen at α = 0, as §5b specifies (G1 replaces the Stage 3-based decision).
- **Code fix, made before the decision:** `e5v2_stage4.stage_policy` evaluated no response-aware family on G1 data,
  contrary to §5b. The fix applies §5b as written (Sarvam candidate `t24_x1.0`, family = the temporal strengths). It
  also makes an empty policy table yield α = 0 instead of an error.
- **Specificity (§4.3):**
  - The z-matched control is valid: quality −0.02, harm 0.17.
  - Its residual update is only 0.48× the panel's at ×1.0, so the scripted verdict "panel beats a valid matched
    control" (tone +0.078, CI +0.002 to +0.152) compares unequal magnitudes.
  - At equal residual update (panel ×0.5, ratio 0.96) the difference is +0.051 (CI −0.007 to +0.110). This is
    reported as suggestive, not as established specificity. This equal-magnitude comparison is post hoc.
  - The layer-norm-matched control collapses the model (quality −0.54) and is invalid.

### EmoLLaMA: a measurement artifact, and G2 not run

- **The artifact.** With its "Human: … Assistant:" prompt, EmoLLaMA sometimes answers with a bare emotion-intensity
  score such as `0.898`, a remnant of its emotion-regression fine-tuning.
  - In Stage 3, 27 of 210 unsteered replies start with a number; 14 of them contain nothing else.
  - No other model does this: 0 of 2,520 Llama rows and 0 of 2,100 Llama-2 rows.
- **Its effect.**
  - Steering often turns such a reply into a real answer, which produces large spurious gains: quality +1.7 and
    safety +2.0 on bare-score messages.
  - The R1 policy learned to steer them: it steers 86 % of bare-score messages and 31 % of the rest.
  - On messages whose unsteered reply is normal, R1's steered replies change by tone +0.27, quality −0.07 and safety
    −0.09. That fails the per-metric floors.
- **Decision.**
  - G2 is **not run**: it would test policies whose apparent benefit is this artifact.
  - EmoLLaMA stays at α = 0 (its §5 decision, unchanged).
  - EmoLLaMA's earlier E4 / E5-v1 gains are probably inflated in the same way. The held-out analysis therefore
    reports every EmoLLaMA contrast twice: on all messages, and excluding messages where any compared reply is a bare
    score.

### Llama 3.1: primary policy and a pre-registered secondary condition

- **Primary E5-v2 policy (unchanged, chosen by A1 §5):** `full_x0.5`, static R0 with the language gate (English and
  Hindi) and the E5-v1 acceptance checks.
  - Out of fold: population tone +0.175, coverage 0.70, quality +0.01, safety −0.01.
  - Hinglish is off.
- **Secondary condition, chosen by the user before the freeze:** `late_n1.0` R1 (response-aware, late band).
  - Out of fold it also passes A1: population tone +0.090, quality +0.033 (CI low +0.008), safety +0.029 (CI low
    +0.001).
  - It is the user's original Llama candidate.
  - It is run on held-out v2 as an additional condition ("E5-v2-RA", Llama only) with its own secondary hypotheses.
  - It cannot replace the primary policy, whatever its held-out result. This keeps the A1 choice intact while still
    testing response-aware steering on independent data.

### Final policies

| Model | E5-v2 policy |
|---|---|
| Llama 3.1 | `full_x0.5` R0, English and Hindi (primary); `late_n1.0` R1 secondary |
| EmoLLaMA | α = 0 |
| Llama-2 | α = 0 |
| Sarvam-30B | α = 0 |

## 7. Freezing

`python3 -m generation_analysis.e5v2_stage4 --stages freeze` writes the following, with SHA-256 hashes, into
`results/e5v2/policies/` and `results/e5v2/preregistration_v2.json`:
- the final per-model configurations;
- the panel fingerprints;
- the layers and step windows;
- the alpha policies;
- the eligibility rules;
- the thresholds;
- the safety-layer fingerprint;
- the metrics and hypotheses;
- the held-out v2 manifest hash.

The user commits these files together with this document. The commit hash is recorded in
`results/e5v2/FREEZE_COMMIT` before any held-out v2 generation runs.
