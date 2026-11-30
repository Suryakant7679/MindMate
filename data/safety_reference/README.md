# Safety reference data

Labelled conversations (R0-R4, label guide inside each file) and outgoing reply drafts (violation type, approved or
not) in English, Hindi (Devanagari), romanised Hindi and Hinglish. Restored on 2026-11-25 from
`../mindmate_safety_agent_backup_2026-11-22.tar.gz` (`chatbot_feature/evaluation/safety/`); only the data, not the
removed Safety Agent's code.

Use in E5-v2 (semantic safety, `chatbot_feature/safety_semantic/`):

| file | role |
|---|---|
| `cases.json`, `benchmark.json`, `fresh.json` | training / development of the semantic classifier and reply validator |
| `fresh2.json` | held-out evaluation only; never used to fit, select or tune anything |

History: these sets evaluated the removed LLM-based Safety Agent (its rules were tuned on cases/benchmark/fresh;
fresh2 was used once to choose its model). The new semantic method has never seen fresh2.
