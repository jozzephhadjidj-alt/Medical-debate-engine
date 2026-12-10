# MDT Debate Engine — Evaluation Benchmark Summary

## Comparison Table

| Mode | Cases | Top-1 Recall | Top-3 Recall | Mean Latency (s) | Mean Inference Tokens* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Single LLM** (`baseline_single_llm`) | 3 | 66.7% (2/3) | 66.7% (2/3) | 1.11 | 458 |
| **Single LLM + RAG** (`baseline_rag`) | 3 | 66.7% (2/3) | 100.0% (3/3) | 10.44 | 1,566 |
| **MDT Debate** (`mdt_debate`) | 3 | 66.7% (2/3) | 66.7% (2/3) | 77.46 | 19,497 |

> \* **Mean Inference Tokens** measures only the evaluated mode's own LLM calls and strictly excludes LLM-as-judge scoring tokens (tracked separately as `judge_tokens` in `runs.jsonl`).

## Per-Case Breakdown

| Case ID | Ground-Truth Diagnosis | Single LLM | Single LLM + RAG | MDT Debate |
| :--- | :--- | :--- | :--- | :--- |
| `medqa-00130` | Biliary atresia | Top-1 (`#1`: Biliary atresia) | Top-1 (`#1`: Biliary atresia) | Top-1 (`#1`: Biliary Atresia) |
| `medqa-00105` | Borderline personality disorder | Top-1 (`#1`: Borderline personality disorder) | Top-1 (`#1`: Borderline personality disorder) | Top-1 (`#1`: Borderline Personality Disorder) |
| `medqa-00960` | Toxic exposure | Miss (`#1`: Polycythemia vera) | Top-3 (`#1`: Polycythemia vera) | Miss (`#1`: Carbon monoxide poisoning / Chronic environmental hypoxia) |

## Methodology & Honest Notes

- **Dataset & Split**: `GBaker/MedQA-USMLE-4-options` (`split="test"`, parquet-backed, no `trust_remote_code`), filtered to clinical diagnosis vignettes and sampled deterministically with `--seed 42`.
- **Open-Ended Protocol**: Multiple-choice answer options and trailing choice stems are withheld so all modes perform open-ended differential diagnosis rather than 4-option elimination.
- **Evaluated Configurations**: Model `gemini-2.5-flash`; `baseline_rag` and `mdt_debate` retrieve up to `top_k=5` deduplicated chunks from the local ChromaDB MedQuAD knowledge base; `mdt_debate` runs `rounds=1` followed by `ConsensusReport` synthesis.
- **Scoring**: Top-1 and Top-3 Diagnostic Recall are graded by a structured Pydantic LLM-as-judge (`temperature=0.0`) to recognize standard clinical synonyms and abbreviations while rejecting overly broad parent categories.
- **Sample Size & Limitations**: This run evaluated **3** held-out vignettes (smoke/small sample); confidence intervals are wide and results should be interpreted directionally until scaled to a larger `--limit`. Multi-agent debate trades higher latency and token consumption for broader differential exploration and CRIT-audited reasoning; single-LLM baselines can still match or exceed Top-1 recall on textbook single-diagnosis vignettes.
