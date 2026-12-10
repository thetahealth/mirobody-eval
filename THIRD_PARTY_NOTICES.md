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
