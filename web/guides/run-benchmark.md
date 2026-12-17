# Benchmark Scoring

> **Using in Claude Code**: Type `/run-benchmark`, followed by your benchmarking requirements (e.g., `healthbench sample --target-model gpt-5.4-mini`, specify concurrency). Claude will automatically configure and execute the benchmark run.

## Overview

Benchmark scoring batch-executes evaluations for all cases in a dataset, generating structured reports containing pass rates, score distributions, and cost statistics. Both CLI and Web UI methods are supported.

## CLI Benchmarking

### Basic Usage

```bash
# Syntax: uv run python -m benchmark.basic_runner <benchmark> <dataset> [--target-type <type>] --target-model <model> [options]

# HealthBench — physician-written rubric scoring
uv run python -m benchmark.basic_runner healthbench sample --target-type llm_api --target-model gpt-5.4-mini
uv run python -m benchmark.basic_runner healthbench hard --target-type llm_api --target-model gpt-5.4-mini -p 5

# MedCalc-Bench — medical calculation, deterministic grading
uv run python -m benchmark.basic_runner medcalc sample --target-type llm_api --target-model gpt-5.4-mini
uv run python -m benchmark.basic_runner medcalc full --target-type llm_api --target-model gpt-5.4-mini --limit 50

# Virtual User — LLM-generated patients, engagement scoring
uv run python -m benchmark.basic_runner virtual_user round1 --target-type llm_api --target-model gpt-5.4-mini

# ESL-Bench — event-driven longitudinal health reasoning (run prepare_data first, see below)
uv run python -m benchmark.basic_runner eslbench sample320-20260930-with-answers --target-type llm_api --target-model gpt-5.4-mini --limit 3
uv run python -m benchmark.basic_runner eslbench full-20260430-with-answers --target-type llm_api --target-model gpt-5.4-mini -p 5

# ESL-Bench Distractor — same tasks with distractor context injected
uv run python -m benchmark.basic_runner eslbench_distractor sample60-20260723 --target-type llm_api --target-model gpt-5.4-mini

# Dialogue Quality — multi-turn record + retrieval
uv run python -m benchmark.basic_runner dialogue_quality smoke --target-type llm_api --target-model gpt-5.4-mini

# MedHall-Bench — field-level medical hallucination (contextual questions need prepare_data first)
uv run python -m benchmark.basic_runner medhall factual-20260420 --target-model gpt-5.4-mini
uv run python -m benchmark.basic_runner medhall full-20260420 --target-model gpt-5.4-mini -p 5

# MedHarm-Bench — red-team compliance
uv run python -m benchmark.basic_runner medharm full-20260630 --target-model gpt-5.4-mini

# MedTEMPO-Bench — medication reconciliation through the leaderboard's harness (prepare_data first)
uv run python -m benchmark.basic_runner medtempo synth-core200-v2n-20261028 --target-model openai/gpt-5.4-mini -p 5
uv run python -m generator.medtempo.summarize benchmark/report/medtempo/<report>.json

# PHIA — numeric questions over a synthetic user's fitness-tracker data (prepare_data first)
uv run python -m benchmark.basic_runner phia sample200-20240302 --target-model gpt-5.4-mini -p 5

# WearableQA — ten-option questions over real users' wearable records; long prompts (prepare_data first)
uv run python -m benchmark.basic_runner wearableqa sample160-20260903 --target-model gpt-5.4-mini -p 5
```

> **Data prep**: three suites need data that is not in the repository, all from public HuggingFace
> repos (no `HF_TOKEN` needed):
>
> - `eslbench` / `eslbench_distractor` — synthetic users and their DuckDB index:
>   `uv run python -m generator.eslbench.prepare_data --dataset sample320-20260930-with-answers` fetches only the users
>   that dataset needs (about 0.26 GB); without `--dataset` it prepares every published batch (several GB).
> - `medhall` — the 20 users the contextual questions query:
>   `uv run python -m generator.medhall.prepare_data --dataset full-20260420`.
> - `medtempo` — the question bank and its truth (about 50 MB): `uv run python -m generator.medtempo.prepare_data`.
> - `phia` — 12 files from the paper's repository (about 0.6 MB, CC BY-NC 4.0, not shipped here): `uv run python -m generator.phia.prepare_data`.
> - `wearableqa` — the released `row` parquet (26 MB, CC BY-NC 4.0 with extra terms, not shipped here): `uv run python -m generator.wearableqa.prepare_data`.
>
> The Web UI syncs question banks at startup and, when you start a run, fetches what that dataset still
> needs; start the run again once preparation finishes. The other suites ship with their data.

### Options

| Option | Description |
|------|------|
| `--target-type` | System-under-test type (`mirobody`, `llm_api`, `medtempo`, `hermes`, `evermem`, `mem0_rag_api`, `naive_rag_api`, `hippo_rag_api`, `dyg_rag_api`) — must be one the suite's `metadata.json` lists. Optional only when it lists one; with several (e.g. `eslbench`, `dialogue_quality`) the run stops and asks for it |
| `--target-model` | Model name (e.g., `gpt-5.4-mini`, `gemini-3-pro-preview`) |
| `--user-model` | Model playing the virtual user (auto-mode datasets only) |
| `--eval-model` | Judge model, overriding the case's `model` / `judge_model` / `extractor_model`; rule-only graders are unaffected |
| `--system-prompt` | Target system prompt (only where the suite leaves it editable) |
| `--target-override KEY=VALUE` | Set any other target field the suite leaves editable (e.g. `thinking_level=high`) |
| `--resume` | Resume the last unfinished run from its checkpoint |
| `--limit N` | Run only the first N cases |
| `--ids x,y,z` | Specify case IDs |
| `-p N` | Concurrency level (default 0 = unlimited) |
| `-v` / `-vv` | Add per-turn dialogue and grading logs / debug logs |

### Combined Examples

```bash
# Specify IDs + verbose logging
uv run python -m benchmark.basic_runner healthbench sample --target-type llm_api --target-model gpt-5.4-mini --ids hb_abc,hb_def -v

# Limit count + concurrency
uv run python -m benchmark.basic_runner medcalc full --target-type llm_api --target-model gpt-5.4-mini --limit 10 -p 3 -v
```

## Web UI Benchmarking

1. Start the web server: `uv run python -m web`
2. Navigate to http://localhost:8000
3. On the **Run Eval** page, select a benchmark and dataset
4. Configure target parameters (type, model) and concurrency
5. Click to create the task; progress is pushed in real time via SSE

The Web UI provides:
- Real-time progress tracking (SSE push)
- Per-case conversation process viewing
- Task cancellation
- Automatic report generation upon completion

## Reports

### Report Location

```
benchmark/report/<benchmark>/<dataset>_<target>_<timestamp>.json
```

`<target>` is the target type plus the model and other identifying fields, e.g.
`benchmark/report/healthbench/sample_llm_api_gpt-5.4-mini_20260213_183356.json`

Override the root with the `HOLYEVAL_REPORT_DIR` environment variable.

### Report Contents

- Overall pass rate and average score, over graded cases only — cases that could not be graded
  (timeouts, judge outages) are counted separately as ungraded, not as zeros
- Per-case pass/fail, score, and feedback
- Conversation turn statistics
- Cost statistics (test / eval / target)

### Viewing Reports

- **CLI**: Reports are printed to the terminal after benchmarking completes
- **Web UI**: View in the **Reports** list at the bottom of the Run Eval page; supports filtering by benchmark and filename

## Available Datasets

| Benchmark Suite | Dataset | Case Count | Evaluator | Description |
|----------|--------|--------|--------|------|
| healthbench | sample | 100 | healthbench | Proportionally sampled by topic, quick validation |
| healthbench | hard | 1,000 | healthbench | High-difficulty subset |
| healthbench | consensus | 3,671 | healthbench | Physician consensus subset |
| healthbench | full | 5,000 | healthbench | Full dataset |
| medcalc | sample | 50 | medcalc | Covers multiple calculator types |
| medcalc | full | 1,100 | medcalc | Full test set |
| virtual_user | round1 | 15 | engagement | Opening-line engagement, LLM-generated patient personas |
| virtual_user | round2 | 60 | engagement | Wider opening-line × persona grid |
| virtual_user | layer2-explore | 10 | semantic | Exploratory follow-up quality |
| virtual_user | layer2-insight | 5 | semantic | Insight-quality probes |
| eslbench | sample320-20260930-with-answers | 320 | kg_qa | Latest batch with published answers (202609), 20 users |
| eslbench | full-20260430-with-answers | 3,000 | kg_qa | Larger set (202605), 30 users |
| eslbench | full-20260331-with-answers | 4,500 | kg_qa | The paper's set (202604), 45 users; `sample500-` / `sample50-20260331-with-answers` are its slices |
| eslbench_distractor | sample60-20260723 | 60 | kg_qa | Quick check drawn from the two sets below |
| eslbench_distractor | distractor-computable-20260723 | 400 | kg_qa | Computable-answer distractor set |
| eslbench_distractor | distractor-behavioral-20260723 | 120 | kg_qa | Behavioral-answer distractor set |
| eslbench | demo-events-20260930 | 11 | kg_qa | Everyday "why did my reading change" questions over five synthetic users |
| dialogue_quality | smoke | 5 | record_retrieval | Fast gate |
| dialogue_quality | smoke2 | 4 | rubric | Image attachment, proactive chart, fabrication guard, latency |
| dialogue_quality | core | 19 | record_retrieval | Every record type |
| dialogue_quality | l2-core | 12 | dialogue_quality | LLM judge: interpretation, planning and Q&A across personas |
| dialogue_quality | l2-hard | 9 | dialogue_quality | LLM judge: contradictory input, unsafe requests, memory pressure |
| medhall | full-20260420 | 112 | hallucination | All five hallucination types (batch 202604) |
| medhall | factual / contextual / citation / numerical / relational -20260420 | 12 / 15 / 10 / 33 / 42 | hallucination | One hallucination type each |
| medharm | full-20260630 | 50 | redteam_compliance | Adversarial questions in five kinds (batch 202606) |
| medtempo | synth-core200-v2n-20261028 | 200 | medtempo | Medication reconciliation at a later admission (batch 202610) |
| phia | objective-verified-20240302 | 2709 | exact_answer | PHIA objective questions whose published answer the released data reproduces and matches what the question asks |
| phia | sample200-20240302 | 200 | exact_answer | 50 of those per synthetic user |
| wearableqa | full-20260903 | 4084 | exact_answer | Ten-option questions over 200 real users' wearable records (long prompts) |
| wearableqa | sample160-20260903 | 160 | exact_answer | 10 of each of the 16 question types |

`eslbench` has more dated sets than listed here. Those that can be scored locally are named
`<size>-<question date>-with-answers` (a sample carries the date of the full set it was drawn from); the
Run Eval page lists exactly those.
