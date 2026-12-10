# MDT Debate Engine — Evaluation Benchmark Summary

## Comparison Table

| Mode | Cases | Top-1 Recall | Top-3 Recall | Mean Latency (s) | Mean Inference Tokens* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Single LLM** (`baseline_single_llm`) | 15 | 93.3% (14/15) | 93.3% (14/15) | 4.15 | 407 |
| **Single LLM + RAG** (`baseline_rag`) | 15 | 86.7% (13/15) | 100.0% (15/15) | 7.60 | 1,485 |
| **MDT Debate** (`mdt_debate`) | 15 | 100.0% (15/15) | 100.0% (15/15) | 71.23 | 17,957 |

> \* **Mean Inference Tokens** measures only the evaluated mode's own LLM calls and strictly excludes LLM-as-judge scoring tokens (tracked separately as `judge_tokens` in `runs.jsonl`).

## Per-Case Breakdown

| Case ID | Ground-Truth Diagnosis | Single LLM | Single LLM + RAG | MDT Debate |
| :--- | :--- | :--- | :--- | :--- |
| `medqa-00130` | Biliary atresia | Top-1 (`#1`: Biliary atresia) | Top-1 (`#1`: Biliary atresia) | Top-1 (`#1`: Biliary Atresia) |
| `medqa-00105` | Borderline personality disorder | Top-1 (`#1`: Borderline personality disorder) | Top-1 (`#1`: Borderline personality disorder) | Top-1 (`#1`: Borderline Personality Disorder) |
| `medqa-00960` | Toxic exposure | Miss (`#1`: Polycythemia vera) | Top-3 (`#1`: Polycythemia vera) | Top-1 (`#1`: Carbon monoxide poisoning / Chronic environmental hypoxia) |
| `medqa-00529` | Central retinal artery occlusion | Top-1 (`#1`: Central retinal artery occlusion) | Top-1 (`#1`: Central retinal artery occlusion) | Top-1 (`#1`: Central retinal artery occlusion) |
| `medqa-00654` | Muellerian agenesis | Top-1 (`#1`: Mullerian agenesis) | Top-1 (`#1`: Mullerian agenesis (Mayer-Rokitansky-Küster-Hauser syndrome)) | Top-1 (`#1`: Mayer-Rokitansky-Küster-Hauser (MRKH) Syndrome (Mullerian Agenesis)) |
| `medqa-00698` | Major depressive disorder | Top-1 (`#1`: Major Depressive Disorder) | Top-1 (`#1`: Major Depressive Disorder) | Top-1 (`#1`: Major Depressive Disorder) |
| `medqa-00335` | Hypertrophic cardiomyopathy | Top-1 (`#1`: Hypertrophic cardiomyopathy) | Top-1 (`#1`: Hypertrophic cardiomyopathy) | Top-1 (`#1`: Hypertrophic Cardiomyopathy) |
| `medqa-00213` | Acalculous cholecystitis | Top-1 (`#1`: Acute acalculous cholecystitis) | Top-1 (`#1`: Acute acalculous cholecystitis) | Top-1 (`#1`: Acute Acalculous Cholecystitis) |
| `medqa-00794` | Aortic valve stenosis | Top-1 (`#1`: Aortic stenosis) | Top-1 (`#1`: Aortic stenosis) | Top-1 (`#1`: Aortic Stenosis) |
| `medqa-00177` | Osteoarthritis | Top-1 (`#1`: Osteoarthritis) | Top-1 (`#1`: Osteoarthritis) | Top-1 (`#1`: Osteoarthritis (Primary and Secondary)) |
| `medqa-00545` | Temporomandibular joint dysfunction | Top-1 (`#1`: Temporomandibular joint disorder) | Top-1 (`#1`: Temporomandibular joint (TMJ) disorder) | Top-1 (`#1`: Temporomandibular Joint (TMJ) Disorder) |
| `medqa-00925` | Chediak-Higashi syndrome | Top-1 (`#1`: Chediak-Higashi syndrome) | Top-1 (`#1`: Chediak-Higashi syndrome) | Top-1 (`#1`: Chediak-Higashi syndrome) |
| `medqa-00843` | Histoplasmosis | Top-1 (`#1`: Histoplasmosis) | Top-1 (`#1`: Histoplasmosis) | Top-1 (`#1`: Histoplasmosis) |
| `medqa-00318` | Somatization disorder | Top-1 (`#1`: Somatization disorder) | Top-3 (`#1`: Pelvic Inflammatory Disease) | Top-1 (`#1`: Somatic Symptom Disorder) |
| `medqa-00632` | Atrial myxoma | Top-1 (`#1`: Atrial Myxoma) | Top-1 (`#1`: Atrial Myxoma) | Top-1 (`#1`: Atrial Myxoma) |

## Methodology & Honest Notes

- **Dataset & Split**: `GBaker/MedQA-USMLE-4-options` (`split="test"`, parquet-backed, no `trust_remote_code`), filtered to clinical diagnosis vignettes and sampled deterministically with `--seed 42`.
- **Open-Ended Protocol**: Multiple-choice answer options and trailing choice stems are withheld so all modes perform open-ended differential diagnosis rather than 4-option elimination.
- **Evaluated Configurations**: Model `gemini-2.5-flash`; `baseline_rag` and `mdt_debate` retrieve up to `top_k=5` deduplicated chunks from the local ChromaDB MedQuAD knowledge base; `mdt_debate` runs `rounds=1` followed by `ConsensusReport` synthesis.
- **Scoring**: Top-1 and Top-3 Diagnostic Recall are graded by a structured Pydantic LLM-as-judge (`temperature=0.0`) using an asymmetric specificity rule: standard clinical synonyms, abbreviations, and clinically valid specific subtypes/etiologies of a broad ground-truth label count as matches, whereas overly broad predictions against a specific ground truth are rejected.
- **Sample Size & Limitations**: This run evaluated **15** held-out diagnostic vignettes. Multi-agent debate trades higher latency and token consumption for broader differential exploration and CRIT-audited reasoning; single-LLM baselines can still match or exceed Top-1 recall on textbook single-diagnosis vignettes.
