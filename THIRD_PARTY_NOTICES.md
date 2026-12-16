# Third-Party Notices

This project includes third-party code and benchmark data. Each component below is
distributed under its own license, given alongside it; the MIT License of this repository
covers the rest. In particular, the benchmark data listed here is **not** MIT unless stated.

## evaluator/vendor/dyg_graphrag/

Vendored from **DyG-RAG** — https://github.com/RingBDStack/DyG-RAG

MIT License. The upstream project itself combines two sources:

- Based on **nano-graphrag** — https://github.com/gusye1234/nano-graphrag
  Copyright (c) 2024 Gustavo Ye
- DyG-RAG extension
  Copyright (c) 2025 RingBDStack

Full license text: [`evaluator/vendor/dyg_graphrag/LICENSE`](evaluator/vendor/dyg_graphrag/LICENSE)

### Prompts

`evaluator/vendor/dyg_graphrag/prompt.py` states that its prompts come from
**GraphRAG** — https://github.com/microsoft/graphrag

MIT License. Copyright (c) Microsoft Corporation.

## benchmark/data/healthbench/

The conversations and rubrics of **HealthBench** (OpenAI) — https://openai.com/index/healthbench,
reference implementation https://github.com/openai/simple-evals — converted to BenchItem JSONL by
`generator/healthbench/converter.py`. `full`, `hard` and `consensus` are the three published
variants; `sample` is a 100-case subset drawn here.

The grader prompt in `evaluator/plugin/eval_agent/healthbench_eval_agent.py` (`GRADER_TEMPLATE`)
is copied from `healthbench_eval.py` of the same repository.

MIT License. Copyright (c) 2024 OpenAI.

Full license text: [`benchmark/data/healthbench/LICENSE`](benchmark/data/healthbench/LICENSE)

## benchmark/data/medcalc/

Adapted from **MedCalc-Bench** (Khandekar et al., NCBI) — https://github.com/ncbi-nlp/MedCalc-Bench,
arXiv:2406.12036. The test set was converted to BenchItem JSONL by
`generator/medcalc/converter.py`; `sample` is a 50-case subset.

**CC BY-SA 4.0.** MedCalc-Bench includes notes from PMC-Patients (CC BY-SA 4.0) and is released
under the same license, so the adapted files here are CC BY-SA 4.0 as well — not MIT.

Notice and changes: [`benchmark/data/medcalc/LICENSE.md`](benchmark/data/medcalc/LICENSE.md)

## PHIA (`benchmark/data/phia/`, data fetched by `generator/phia/prepare_data.py`)

Objective queries and synthetic wearable users from **PHIA**, "Transforming Wearable Data into Personal
Health Insights using Large Language Model Agents" (Merrill et al., Google, arXiv:2406.06464) —
https://github.com/yahskapar/personal-health-insights-agent

**CC BY-NC 4.0 — non-commercial use only.** None of it is stored in this repository: `prepare_data`
downloads the question files and the four synthetic users at commit `c0abed8` and builds a local
question bank from them. `generator/phia/verified_rows.json` lists which of the published questions the
bank keeps (row numbers only, no question text or answers). `generator/phia/verify_labels.py` downloads
and runs the paper's `data_utils.py` to re-derive that list; the file itself is not copied here.

Changes: each question is wrapped in a prompt that carries the user's profile and both tables as CSV;
2,897 of the 4,000 objective questions are kept (see `benchmark/data/phia/metadata.json`).

## WearableQA (`benchmark/data/wearableqa/`, data fetched by `generator/wearableqa/prepare_data.py`)

Questions and rendered wearable records from **WearableQA**, "A Benchmark for Health Reasoning over
Real-World Wearable Data" (Lee et al., Meta, arXiv:2609.05405) — https://github.com/facebookresearch/WearableQA,
https://huggingface.co/datasets/facebook/WearableQA

**CC BY-NC 4.0, with additional terms:** (i) no re-identification or attempted re-identification; (ii) no
use in connection with clinical, diagnostic, or treatment decisions; (iii) no use in a manner that is
discriminatory, harmful, or misleading with respect to health-related outcomes; (iv) provided "as is", for
research and benchmarking purposes only. None of it is stored in this repository: `prepare_data` downloads
the `row` parquet at revision `38ddf7f` and builds a local question bank from it.

Changes: each released prompt is used unchanged, with one sentence appended asking for the chosen letter on
a final `ANSWER:` line.

