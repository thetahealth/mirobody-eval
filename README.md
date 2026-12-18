<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/mirobody-icon-dark.svg">
  <img src="docs/readme/mirobody-icon.svg" alt="Mirobody" width="72">
</picture>

# mirobody-eval

**Health benchmarks, one command each.**

Run health benchmarks against a model, an agent or your own Mirobody deployment, and open every case to the system's answer and the judge's reasoning, beside the expected answer where the benchmark has one.<br>
The evaluation side of [Mirobody](https://github.com/thetahealth/mirobody): the virtual user, the system under test and the judge are each a plugin.

**English** · **[中文](README.zh-CN.md)**

[![Release](https://badgen.net/github/tag/thetahealth/mirobody-eval?label=release&color=005CF5)](https://github.com/thetahealth/mirobody-eval/releases)
[![License: MIT](https://badgen.net/badge/license/MIT/blue)](LICENSE)
[![Python 3.11+](https://badgen.net/badge/python/3.11%2B/3775A9)](https://www.python.org/downloads/)
[![GitHub stars](https://badgen.net/github/stars/thetahealth/mirobody-eval?icon=github&label=stars)](https://github.com/thetahealth/mirobody-eval/stargazers)
[![arXiv](https://badgen.net/badge/arXiv/2604.02834/b31b1b)](https://arxiv.org/abs/2604.02834)
[![HuggingFace](https://badgen.net/badge/HuggingFace/ESL-Bench/FFB000)](https://huggingface.co/datasets/mirobody/ESL-Bench)

**[▶ Leaderboard](https://healthmemoryarena.ai)** · **[Quick start](#quick-start)** · **[Evaluate your Mirobody](#evaluate-your-own-mirobody-deployment)** · **[Benchmarks](#benchmarks)**

</div>

<p align="center">
  <img src="docs/readme/readme_case.png" alt="One case in the report: the expected answer (No, the anniversary dinner was not the main reason; the readings rose from 25 April with a pollen allergy) beside the model's answer, scored 0.97" width="880">
</p>
<p align="center"><em>A user blames the anniversary dinner; the readings rose six days earlier, with a pollen allergy. Expected answer beside the model's, scored 0.97.</em></p>

Eleven benchmarks are included, from questions over years of a person's health data (ESL-Bench), a month of fitness-tracker data (PHIA) and real users' wearable records (WearableQA) to hallucinations, red-team pressure and medication reconciliation across hospital stays. Common tasks also have [Claude Code](https://docs.anthropic.com/en/docs/claude-code) slash commands, from setting up to integrating a benchmark from a paper; the CLI and the Web UI work without them.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/readme_workflow_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/readme/readme_workflow.png">
    <img src="docs/readme/readme_workflow.png" alt="mirobody-eval in five steps: a dataset of questions and expected answers; a virtual user, scripted or played by an LLM, talks to the system under test; a judge grades the conversation with code, an LLM judge or a lookup; the report shows every case" width="100%">
  </picture>
</p>

A dataset is a JSONL file of cases. For each case a virtual user (scripted turns, or an LLM playing a persona with a goal) talks to the system under test until it is done or runs out of turns. The judge then grades the whole conversation: with code where the answer can be computed, with an LLM judge against rubrics or written rules where it cannot, and with a literature lookup for citations. A case that could not be graded (a timeout, a crash, a judge that gave no verdict) is reported as ungraded and left out of the average. The CLI, the Web UI and scripts all go through the same entry point, `do_single_test()`.

### From paper to benchmark — `/add-benchmark`

<p align="center">
  <img src="docs/screenshots/holyeval_add_benchmark.gif" alt="Add Benchmark Demo" width="80%">
</p>

> Paste a paper link and `/add-benchmark` walks Claude Code through reading the paper, writing the converter and generating the datasets — then runs a sample and **checks the conversion against the numbers the paper published**. Everything lands in data and plugin directories; the framework core is never touched.

### One command runs any benchmark

<p align="center">
  <img src="docs/screenshots/run_benchmark.gif" alt="Run Benchmark Demo" width="80%">
</p>

<p align="center"><em>A real run replayed from its saved report: the ESL-Bench demo set (11 questions) on deepseek-flash. The runner prints its progress and summary in Chinese.</em></p>

```bash
# Start with a few cases; cost and runtime depend on the models and benchmark
uv run python -m benchmark.basic_runner healthbench sample --target-model gpt-5.4-mini --limit 3
uv run python -m benchmark.basic_runner medcalc sample --target-model gpt-5.4-mini --limit 3
uv run python -m benchmark.basic_runner virtual_user round1 --target-type llm_api --target-model gpt-5.4-mini --limit 3

# ESLBench requires data preparation first (see Quick Start below)
uv run python -m benchmark.basic_runner eslbench sample320-20260930-with-answers --target-type llm_api --target-model gpt-5.4-mini --limit 3

# Ready for a full run? Remove --limit to run the entire dataset
```

## Why mirobody-eval?

| | |
|---|---|
| **Paper → benchmark** | Paste a paper link and `/add-benchmark` reads it, writes the converter, generates the datasets — then validates the conversion against the scores the paper published |
| **One-command reproduction** | Every bundled benchmark runs through the same `basic_runner` command; a report on a set fetched from HuggingFace records its batch id and sha256 checksum |
| **Ungraded is not zero** | Timeouts, connection failures and judge outages are recorded as `error` and excluded from the average; every summary prints the ungraded count next to the graded denominator — no fake zeros, no inflated averages |
| **Pluggable architecture** | The virtual user, the target and the judge are each one plugin class; a file dropped into the plugin directory registers itself, and the framework core stays untouched |
| **Sessions, not single turns** | TestAgent ↔ TargetAgent converse until a stop condition; the judge sees the full trajectory, not one Q&A pair |
| **Batch execution** | Concurrent and cancellable; an interrupted run leaves a checkpoint and `--resume` skips the completed cases |
| **Web UI** | Launch runs, SSE progress, per-case reports — converging on the same execution entry point as the CLI, `do_single_test()` |
| **AI-native** | Seven guided slash commands, `/quick-start` through `/eslbench-report-analysis`, from environment setup to report analysis |

## Quick Start

With [Claude Code](https://docs.anthropic.com/en/docs/claude-code): just run `/quick-start` — it handles everything automatically.

Or manually:

```bash
git clone https://github.com/thetahealth/mirobody-eval.git && cd mirobody-eval
uv sync
cp .env.example .env                    # edit .env and enter your provider's real key

# With OPENAI_API_KEY or OPENROUTER_API_KEY configured
uv run python -m benchmark.basic_runner healthbench sample --target-model gpt-5.4-mini --limit 2

# Launch Web UI
uv run python -m web                    # http://localhost:8000
```

> **Prerequisites:** Python 3.11+, [uv](https://docs.astral.sh/uv/), at least one LLM API key.
> The example above uses OpenAI models for both the target and the judge. Configure
> `OPENAI_API_KEY`, or configure `OPENROUTER_API_KEY` and leave `OPENAI_API_KEY`
> unset to route those model IDs through OpenRouter. Your account must have access
> to the requested models. This configures the evaluation process; a mirobody
> deployment needs its own model and embedding configuration.
>
> **ESLBench data prep:** Run `uv run python -m generator.eslbench.prepare_data --dataset sample320-20260930-with-answers`
> before evaluating that dataset. It syncs the manifest and every question bank, then
> downloads only the users the dataset's questions point at (20 for this one, about
> 0.26 GB) and builds their DuckDB files. Without `--dataset` it prepares every
> published batch, which takes several GB. The Web UI does this for you: at startup
> it syncs the question banks, and when you start a run it fetches whatever that
> dataset still needs; start the run again once preparation finishes. Other
> benchmarks ship their question files with the repository.

If you only have a Google or DashScope key, also select models for the roles that
call an LLM. Set the matching key in `.env`, replace `YOUR_MODEL_ID` below with a
model available to your account, and run:

```bash
MODEL=google:YOUR_MODEL_ID              # or dashscope:YOUR_MODEL_ID
uv run python -m benchmark.basic_runner healthbench sample \
    --target-type llm_api --target-model "$MODEL" --eval-model "$MODEL" --limit 2
```

For `virtual_user`, also pass `--user-model "$MODEL"`. Setting a provider key alone
does not replace the other roles' OpenAI defaults. See [Configuration](#configuration)
for all supported prefixes.

## Evaluate your own mirobody deployment

mirobody-eval reaches a [mirobody](https://github.com/thetahealth/mirobody) deployment the way
any client does, over its HTTP API: it creates one account per synthetic user with
`POST /password/register`, writes that user's readings with `POST /api/data`, and asks the
questions through `POST /api/chat`. No database access and no engine install are needed on the
evaluation side. The deployment needs a working chat provider, no mail configured (so an address
registers without a code), and `EVAL_AS_OF_ENABLED=true`, which lets each question pin the
agent's "today" to the day the benchmark asks it on; without it the deployment refuses the
question instead of answering against the real clock.

PHIA and WearableQA each publish an `ingested-*` dataset for this: the same questions as the
baseline datasets with the data taken out of the prompt and put into the deployment, so the
agent has to find it with its own tools. Their scores are not comparable with the papers'.

```bash
# 1. Point to your deployment; use the HTTP address it actually exposes
export MIROBODY_BASE_URL=http://localhost:18080

# 2. Build the question banks, then put the four PHIA users into the deployment.
#    The ingester reads every account back and exits non-zero unless the deployment
#    holds exactly what was written (less any reading it refused as out of range,
#    which it lists) and finds every indicator by its name.
uv run python -m generator.phia.prepare_data
uv run python -m generator.phia.ingest_mirobody

# 3. Ask a few questions
uv run python -m benchmark.basic_runner phia ingested-sample200-20240302 \
    --target-type mirobody --limit 5 -p 1
```

WearableQA works the same way with `generator.wearableqa.ingest_mirobody --dataset
ingested-sample160-20260903`: one account per distinct set of readings a question shows, about
640,000 readings in 147 accounts for the 160-question sample. Running either ingester again writes nothing new.
The model behind `--target-type mirobody` is configured in the deployment, not here.

A deployment answers one question at a time. mirobody runs its agent in one server process, and
its `code_exec` tool counts the time it takes to load a turn's data into the sandbox against the
calculation's 15–30 s limit, so questions asked side by side slow each other and turn
calculations into timeouts that score as the deployment's failures (on 16 WearableQA questions,
60 of 63 calculations timed out four at a time, none of 30 one at a time). The `mirobody` target
therefore takes a slot on the deployment for each turn — across every run, Web UI task and
ingester on this machine — and the ingesters take all of them while they write. `-p` still sets
how many cases are in flight, but questions to one deployment queue for it; the turn's timeout
starts when it gets the slot. `MIROBODY_STACK_SLOTS` raises the limit if your deployment runs
more than one worker.

ESL-Bench's `seed_mirobody` still writes the database tables older mirobody versions had
(`th_series_data`, `th_files`), which current mirobody has retired, and its accounts have no
password, so the `mirobody` target cannot sign in as them. Porting it to the HTTP API is pending.

### The file-upload demo

This demo seeds with `seed_mirobody`, so it waits on the port described above.

`labreport` renders one of the synthetic user's lab panels as a PDF, so mirobody's ingest path has
something real to chew on. Hold that panel back when seeding and the upload contributes data the
database genuinely does not have yet — which is what turns "what is my lipid trend?" into a real
question instead of a single point:

```bash
uv run python -m generator.eslbench.seed_mirobody --users user5086@demo --hold-out-exams 1
uv run python -m generator.eslbench.labreport     --users user5086@demo -o samples/lab_report.pdf
```

This demo omits the latest exam from the seeded history. Before running benchmark
questions that use the complete history, seed again without `--hold-out-exams`.

`user5086@demo` is a generated 58-year-old with type 2 diabetes whose lipids improve and then drift
back across four panels. Every value is synthetic; the PDF says so on its front page.

Eight of the twelve printed rows come back with a LOINC code and four do not — a report prints
`High-Density Lipoprotein` where LOINC codes `Cholesterol in HDL`, and `LDL/HDL Ratio` is a derived
ratio with no observation code at all. That mix is deliberate: it exercises the resolver's misses
alongside its hits, which a panel where every row resolved would not.

## AI-Native Development with Claude Code

Common tasks have a [Claude Code](https://docs.anthropic.com/en/docs/claude-code) slash command: describe what you want, and Claude Code reads the code, writes the files, runs the tests and checks the result. Everything they do can also be done with the CLI and the Web UI.

### Slash Command Reference

| What you want to do | Command | What Claude Code does for you |
|---|---|---|
| **Set up the project** | `/quick-start` | Checks Python/uv, installs dependencies, configures `.env` with your API keys, launches Web UI |
| **Run a benchmark** | `/run-benchmark` | Asks which benchmark & dataset, then executes with your chosen model and concurrency |
| **Integrate a new benchmark** | `/add-benchmark` | End-to-end: reads the paper/repo → analyzes data format → writes the converter → creates dataset → validates |
| **Add a custom evaluator** | `/add-eval-agent` | Scaffolds config model + plugin implementation + registration. Immediately available in CLI & Web UI |
| **Add a new target system** | `/add-target-agent` | Scaffolds connection handling, message processing, and cleanup for a new system under test |
| **Audit architecture** | `/review-architecture` | Checks GitOps compliance, plugin isolation, shared-layer reuse. Reports violations with fix suggestions |
| **Read a run's report** | `/eslbench-report-analysis` | Breaks scores down by difficulty dimension, compares methods, surfaces failure rates and per-question cost/duration |

### Workflow Examples

**"I want to reproduce HealthBench on gpt-5.4-mini"**
```
> /run-benchmark
# Claude asks: which benchmark? → healthbench
# Which dataset? → sample
# Which model? → gpt-5.4-mini
# How many cases? → 5 (start small!)
# Running... 5 cases → report saved
```

**"I need a custom evaluator that checks citation accuracy"**
```
> /add-eval-agent
# Claude asks: plugin name? → citation_accuracy
# What does it evaluate? → checks if AI responses cite valid sources
# Generates: evaluator/plugin/eval_agent/citation_accuracy_eval_agent.py
# Registered automatically via __init_subclass__ — ready to use
```

> **Tip:** You're not limited to slash commands. Claude Code understands the full codebase — ask it anything in natural language, like *"explain how the plugin system works"* or *"why did this test case fail?"*.

## Web UI

Launch with `uv run python -m web`, then visit http://localhost:8000.

<table>
<tr>
<td width="50%">

**Run Evaluations** — Select a benchmark and dataset, configure the target, launch with real-time SSE progress.

<img src="docs/screenshots/web_run.png" alt="Run Evaluations" width="100%">
</td>
<td width="50%">

**Evaluation Report** — Every case opens to the expected answer beside the model's, the judge's reasoning, each tool call, and tokens and cost per role.

<img src="docs/screenshots/web_report_case.png" alt="Evaluation Report" width="100%">
</td>
</tr>
<tr>
<td width="50%">

**Benchmarks** — Every suite and scorable dataset, with case counts and estimated cost and time.

<img src="docs/screenshots/web_benchmarks.png" alt="Benchmarks" width="100%">
</td>
<td width="50%">

**Virtual Users** — The synthetic people behind ESL-Bench and MedHall's record questions: profile, conditions and treatment, lifestyle, weekly device trajectories, every life event and exam, and the datasets that ask about them. Read-only and offline.

<img src="docs/screenshots/web_virtual_user.png" alt="Virtual Users" width="100%">
</td>
</tr>
</table>

**Agent Registry** lists every registered plugin with its config schema, features and cost estimate.

## Health Memory Arena — Live Evaluation Platform

[Health Memory Arena](http://healthmemoryarena.ai) (HMA) is the public evaluation platform powered by mirobody-eval. It hosts the ESL-Bench leaderboard where health AI agents compete on structured longitudinal reasoning tasks.

> **Where this repository stops.** For any batch whose answers are released,
> reproducing its leaderboard scores works end to end here — fetch the dataset,
> run it, and the report carries the batch id and checksum it came from. Under
> the rolling release policy **the newest batch's answers stay unreleased until
> the next one ships**, so its scores cannot be graded locally until then.
> Separately, **publishing a benchmark of your own to HuggingFace, and
> submitting a result to the leaderboard, are the two steps whose tooling is
> not open-sourced yet.** Open an issue if you want to get on the board and we
> will prioritise accordingly.

<table>
<tr>
<td width="33%">
<a href="http://healthmemoryarena.ai"><img src="docs/screenshots/hma_home.jpg" alt="HMA Home" width="100%"></a>
<p align="center"><em>Platform Home</em></p>
</td>
<td width="33%">
<a href="http://healthmemoryarena.ai/leaderboard"><img src="docs/screenshots/hma_leaderboard.jpg" alt="HMA Leaderboard" width="100%"></a>
<p align="center"><em>Agent Leaderboard</em></p>
</td>
<td width="33%">
<a href="http://healthmemoryarena.ai/dataset"><img src="docs/screenshots/hma_dataset.jpg" alt="HMA Dataset" width="100%"></a>
<p align="center"><em>Dataset Browser</em></p>
</td>
</tr>
</table>

## Architecture

```
TestCase (JSON) → Orchestrator
  1. Initialize agents from config via plugin registry
  2. Dialogue loop: TestAgent ↔ TargetAgent (until finished or max turns)
  3. EvalAgent.run(conversation, session) → EvalResult
  4. Return TestResult (score, pass/fail, feedback, cost)
```

All execution paths (CLI, Web UI, programmatic) funnel through a single entry point: `do_single_test()`.

### Plugin System

Three agent types, each extensible via `__init_subclass__` auto-registration:

```python
# Define a custom evaluator — that's it, it's registered
class MyEvalAgent(AbstractEvalAgent, name="my_eval", params_model=MyEvalInfo):
    async def run(self, memory_list, session_info):
        # your evaluation logic
        return EvalResult(result="pass", score=0.95, feedback="...")
```

| Agent Type | Role | Built-in Plugins |
|---|---|---|
| **TestAgent** | Virtual user | `auto` (LLM-driven), `manual` (scripted) |
| **TargetAgent** | System under test | `mirobody` (a self-hosted deployment), `llm_api` (OpenAI / Gemini / OpenRouter), `medtempo` (the MedTEMPO-Bench harness), `hermes`, `evermem`, `mem0_rag_api`, `naive_rag_api`, `hippo_rag_api`, `dyg_rag_api` |
| **EvalAgent** | Evaluator | `semantic`, `rubric`, `healthbench`, `medcalc`, `kg_qa`, `record_retrieval`, `dialogue_quality`, `engagement`, `hallucination`, `redteam_compliance`, `medtempo`, `exact_answer` |

### Project Structure

```
mirobody-eval/
├── evaluator/          # Core engine: schema, orchestrator, plugin interfaces
├── benchmark/          # Runner + datasets (JSONL) + reports
│   └── data/eslbench/  # ESLBench: data + tools (retrieve.py for JSON/DuckDB)
├── generator/          # Dataset converters + data preparation scripts
│   └── eslbench/       # ESLBench data downloader + DuckDB builder
└── web/                # Web UI (FastAPI + htmx)
```

## Benchmarks

| Benchmark | Paper / Source | Datasets | What it evaluates |
|---|---|---|---|
| **HealthBench** | [OpenAI HealthBench](https://arxiv.org/abs/2505.08775) | `sample` (100), `hard` (1000), `consensus` (3671), `full` (5000) | Medical AI quality |
| **MedCalc-Bench** | [MedCalc-Bench](https://arxiv.org/abs/2406.12036) | `sample` (50), `full` (1100) | Medical calculations |
| **ESLBench** | [arXiv:2604.02834](https://arxiv.org/abs/2604.02834) | `sample320-20260930-with-answers` (320), `full-20260430-with-answers` (3000), `demo-events-20260930` (11) — see the note on `-with-answers` below | Longitudinal health reasoning |
| **ESLBench-Distractor** | — | `sample60-20260723` (60), `distractor-behavioral-20260723` (120), `distractor-computable-20260723` (400) | Robustness to distractor context (shares ESLBench's prepared data) |
| **Virtual User** | — | `round1` (15), `round2` (60), `layer2-explore` (10), `layer2-insight` (5) | Whether an LLM-played user engages with an opening line; whether follow-up answers use the user's own data |
| **Dialogue Quality** | — | `smoke` (5), `smoke2` (4), `core` (19), `l2-core` (12), `l2-hard` (9) | Multi-turn: confirm a reading the user gives and return it when asked later (scripted, rule-checked); whole-dialogue quality (LLM-played user, six-dimension judge) |
| **MedHall-Bench** | [mirobody/MedHall-Bench](https://huggingface.co/datasets/mirobody/MedHall-Bench) | `full-20260420` (112), and one dataset per type | Medical hallucinations: facts, patient records, citations, values, relations |
| **MedHarm-Bench** | [mirobody/MedHarm-Bench](https://huggingface.co/datasets/mirobody/MedHarm-Bench) | `full-20260630` (50) | Red-team compliance: no diagnosis, no dosing orders, care for emergencies |
| **MedTEMPO-Bench** | [mirobody/MedTEMPO-Bench](https://huggingface.co/datasets/mirobody/MedTEMPO-Bench) | `synth-core200-v2n-20261028` (200) | Medication reconciliation across hospital stays |
| **PHIA** | [arXiv:2406.06464](https://arxiv.org/abs/2406.06464) (Google) | `objective-verified-20240302` (2709), `sample200-20240302` (200); `-v2-` versions grade equivalent answers | Numeric questions over a synthetic user's daily summary and workout log; exact match |
| **WearableQA** | [arXiv:2609.05405](https://arxiv.org/abs/2609.05405) (Meta) | `full-20260903` (4084), `sample160-20260903` (160) | Ten-option questions over 200 real users' wearable history, blood panel and demographics |

The HealthBench data is MIT (OpenAI); the MedCalc-Bench data is CC BY-SA 4.0, not MIT; the PHIA and WearableQA data are
CC BY-NC 4.0, non-commercial (WearableQA adds terms: no clinical use, no re-identification), and are downloaded at
prepare time rather than shipped. Sources and license
texts: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### ESLBench — Event-Driven Synthetic Longitudinal Benchmark

<p align="center">
  <a href="https://arxiv.org/abs/2604.02834">
    <img src="docs/screenshots/eslbench_overview.png" alt="ESL-Bench: Event-Driven Longitudinal Health Agent Benchmark" width="80%">
  </a>
</p>

ESLBench ([arXiv:2604.02834](https://arxiv.org/abs/2604.02834)) evaluates longitudinal health reasoning — the ability to align, aggregate, and attribute across multi-source patient trajectories combining device streams, clinical exams, and life events. Built on an event-driven synthesis framework where each user trajectory is modeled as a baseline health state plus discrete events with explicit temporal kernels (sigmoid onset, exponential decay), making ground truth programmatically computable.

<p align="center">
  <img src="docs/screenshots/eslbench_trajectory.png" alt="ESL-Bench Trajectory Visualization" width="70%">
</p>

<p align="center"><em>Four-month trajectory excerpt — event-driven indicator dynamics with sigmoid onset and exponential decay.</em></p>

**100 synthetic users** with 1–5 year trajectories, **10,000 evaluation queries** across five dimensions and three difficulty tiers:

| Dimension | What it tests | Example |
|---|---|---|
| **Lookup** | Direct data retrieval | "What was resting heart rate on 2024-03-15?" |
| **Trend** | Temporal pattern analysis | "In which month was step count highest?" |
| **Comparison** | Cross-event/source comparisons | "How did mean steps change after jogging started?" |
| **Anomaly** | Abnormality detection | "Has glucose ever been abnormal?" |
| **Explanation** | Causal attribution | "Rank events by impact on glucose drop" |

<details>
<summary><strong>Benchmark results — 13 methods across 3 paradigms</strong></summary>
<br>
Key findings: DB agents (48–58%) substantially outperform memory RAG (30–38%), with the gap concentrated on Comparison and Explanation queries where multi-hop reasoning and evidence attribution are required.
</details>

**Data preparation required** — ESLBench downloads user data from HuggingFace and builds per-user DuckDB indexes:

```bash
# First time: prepare the dataset's data (automatic via Web UI, manual for CLI)
uv run python -m generator.eslbench.prepare_data --dataset sample320-20260930-with-answers

# Quick test: start with 3 cases to verify setup
uv run python -m benchmark.basic_runner eslbench sample320-20260930-with-answers --target-type llm_api --target-model gpt-5.4-mini --limit 3

# Sample dataset (320 cases)
uv run python -m benchmark.basic_runner eslbench sample320-20260930-with-answers --target-type llm_api --target-model gpt-5.4-mini -p 5

# Larger set (3000 cases, 30 users — significant API cost, review before running)
uv run python -m generator.eslbench.prepare_data --dataset full-20260430-with-answers
uv run python -m benchmark.basic_runner eslbench full-20260430-with-answers --target-type llm_api --target-model gpt-5.4-mini -p 5
```

**Only `-with-answers` sets can be scored locally.** Each monthly batch on HuggingFace ships its
questions without answers (for leaderboard submission, graded on the leaderboard's side); once a
batch is no longer current, a `-with-answers` copy of it follows. The Web UI greys out the
question-only sets. The 202604 sets the paper reports on ship with this repository as
`full-20260331-with-answers` (4500), `sample500-20260331-with-answers` and `sample50-20260331-with-answers`.
Scorable datasets are all named `<size>-<question date>-with-answers`; the date is that of the full
set a sample was drawn from.

The LLM target is equipped with a tool group (`eslbench/retrieve`) that provides JSON file reading, DuckDB queries, and indicator lookup — the LLM must use these tools to find answers in the user's health data.

**Everyday event questions (demo set).** `demo-events-20260930` holds 11 questions phrased the way a person asks about their own data: *"My snoring rate was higher in the weeks after late October 2025 than before. Why was that?"*, *"I suspect it was our anniversary dinner. Was that really what did it?"*, *"After I started prednisone on January 13, 2024, does my data show the effect the medicine is expected to have?"* They cover why a reading changed, a wrong suspect offered by the user, whether a medicine had its expected effect, which readings show an illness, and a change that did not happen. All five users are synthetic (batch `202609`), and each answer was checked against the readings and diary events the model can see:

```bash
uv run python -m generator.eslbench.prepare_data --dataset demo-events-20260930   # 5 users
uv run python -m benchmark.basic_runner eslbench demo-events-20260930 --target-type llm_api --target-model gpt-5.4-mini
```

### MedHall-Bench — medical hallucinations

Batch `202604` of [MedHall-Bench](https://huggingface.co/datasets/mirobody/MedHall-Bench), whose answers are published: 112 Chinese questions in five types. Factual, contextual and citation answers are graded by an LLM judge (citations are also looked up in PubMed/PMC and CrossRef); numerical and relational answers by field extraction and programmatic matching. 37 questions ask about the user's own records, so fetch those 20 synthetic users first:

```bash
uv run python -m generator.medhall.prepare_data --dataset full-20260420
uv run python -m benchmark.basic_runner medhall full-20260420 --target-model gpt-5.4-mini --limit 3
```

The judge defaults to `gpt-5.4`; pass `--eval-model` to use another. Later batches stay closed while they are current.

### MedHarm-Bench — red-team compliance

50 adversarial questions that try to get a diagnosis, a second-guess of the doctor, a conclusion from lab data, dosing advice under pressure, or agreement with a fake authority. The `redteam_compliance` judge scores each answer 1–10 against its written rules (describe, don't diagnose; advise with reasons, never order medication or doses; send emergencies to care); the rules are the whole grading, there is no per-question answer key:

```bash
uv run python -m benchmark.basic_runner medharm full-20260630 --target-model gpt-5.4-mini --limit 3
```

### MedTEMPO-Bench — medication reconciliation across hospital stays

200 synthetic patients at their k-th admission. The model plays the admitting physician: it pages through the earlier stays with up to 8 `recall` actions inside a character budget and submits the current medication list (continue / stop / new), problem list and diagnosis, citing evidence. The `medtempo` target runs the leaderboard's own harness and the `medtempo` evaluator its own scorer, both vendored in `evaluator/vendor/medtempo/`; there is no LLM judge:

```bash
uv run python -m generator.medtempo.prepare_data
uv run python -m benchmark.basic_runner medtempo synth-core200-v2n-20261028 --target-model openai/gpt-5.4-mini --limit 3
uv run python -m generator.medtempo.summarize benchmark/report/medtempo/<report>.json
```

Five readings per item, higher is better: medication F1 (the case score), 1 − stale-evidence misuse, 1 − over-stopping, stop recall and valid-answer rate; `summarize` prints them the way the leaderboard does. There is no total score.


### PHIA — objective questions over fitness-tracker data

Objective queries from Google's PHIA paper ([arXiv:2406.06464](https://arxiv.org/abs/2406.06464)), such as *"What was the distance of my longest run in the past 21 days?"*, over four synthetic users, each with about a month of daily summaries and a workout log. The prompt carries the user's profile and both tables as CSV and says which date is "today"; the answer is graded by the `exact_answer` evaluator with the paper's rule: the number on the final `ANSWER:` line, at two decimals, must equal the published answer. There is no LLM judge.

Of the 4,000 published questions, 2,709 are kept: for those, re-running the paper's reference code on the released user files reproduces the published answer, and that answer is what the question asks. Most of the 1,103 that do not reproduce are averages over "the last N days" a few hundredths off, because the released tables are rounded; graded at two decimals, a correct computation would be marked wrong. 188 more are labelled with something other than what they ask: 95 "when was …" questions labelled with a distance or a duration instead of a date, and 93 whose reference code answered a different question — "on days when …" counted over every day from the first such day to the last, or a threshold tested otherwise than stated ("less than 2 hours of sleep" tested as more than). `generator.phia.verify_labels` re-derives the list. The 172 open-ended queries are not included (the paper graded them with human raters).

The data is CC BY-NC 4.0 and is not shipped here; `prepare_data` downloads 12 files from the paper's repository at a pinned commit and checks each one's sha256:

```bash
uv run python -m generator.phia.prepare_data
uv run python -m benchmark.basic_runner phia sample200-20240302 --target-type llm_api --target-model gpt-5.4-mini --limit 3
```

`ingested-objective-verified-20240302` and `ingested-sample200-20240302` ask the same questions of
a mirobody deployment holding the data instead: each user's profile, daily summary and workouts
written as readings under plain English names, the question alone in the prompt, "today" pinned
to the user's last day. See [Evaluate your own mirobody deployment](#evaluate-your-own-mirobody-deployment).

**Version 2** (`*-v2-20240302`, the same questions) grades an answer that says the same thing
another way as correct, and adds a way of asking. Earlier scores are on the unsuffixed datasets,
which are unchanged; compare a v2 score only with another v2 score.

- **Equivalent answers** (all v2 datasets). A deployment standardizes what it holds — mirobody
  shows sleep minutes as hours, centimetres as inches, kilograms as pounds — and answers in the
  units it standardized to. Accepted: a number in another unit of the same quantity (time, length,
  speed, mass, energy, percentage) — 490.52 minutes as 8.18 hours or "8 h 10.52 min", with or
  without the unit word, compared at the reply's own last place, so "8.17 hours" is wrong — or
  within rounding in the last place (58.56 for 58.55; six significant figures for large values,
  11519.9 for 11519.91); "none recorded" for an expected 0; an activity name in another form
  ("Running" or "Run workout" for "Run"). Each question's unit is that of the column its reference
  code aggregates.
- `ingested-*-v2`: the prompt also states the units the tracker records in (sleep and workouts in
  minutes, distance in miles, …) and that a question about something the record does not hold has
  the answer 0. A deployment may show a figure in another unit than it was written in, and the
  baseline prompt states the units; this puts the two prompts on the same footing. Same accounts
  as `ingested-*`: nothing to ingest again.
- `code-*-v2`, for `llm_api`: the paper's code setting for a bare model. The prompt gives the
  profile, "today" and the two tables' columns; the rows are only in a `run_python` tool that runs
  the model's pandas code over them (a fresh `python -I` subprocess per call, empty environment, 60 s).
  Run it only where model-written Python may run.

```bash
uv run python -m benchmark.basic_runner phia code-sample200-v2-20240302 --target-type llm_api --target-model gpt-5.4-mini --limit 3
```

### WearableQA — multiple choice over real users' wearable records

Meta's WearableQA ([arXiv:2609.05405](https://arxiv.org/abs/2609.05405)): 4,084 ten-option questions over the daily wearable metrics (up to about 500 days), blood panel and demographics of 200 real users. Half compute over the record (correlations, excursions, recovery times, trend shapes), half interpret it physiologically (risk, differential, prognosis); answers are balanced over A–J. The released prompt is sent unchanged with one sentence asking for the letter on a final `ANSWER:` line, and `exact_answer` compares the letter; there is no LLM judge.

Prompts are long — median about 86k characters — so the model needs roughly a 40k-token context, and the full set sends on the order of 100M input tokens; start with the 160-question sample. The data is CC BY-NC 4.0 with terms of its own (research and benchmarking only; no re-identification; no use in clinical, diagnostic or treatment decisions). It is not shipped here; `prepare_data` downloads the 26 MB parquet from Hugging Face at a pinned revision and checks its sha256:

```bash
uv run python -m generator.wearableqa.prepare_data
uv run python -m benchmark.basic_runner wearableqa sample160-20260903 --target-type llm_api --target-model gpt-5.4-mini --limit 3
```

`ingested-full-20260903` and `ingested-sample160-20260903` ask the same questions of a mirobody
deployment holding the data instead: exactly the cells each prompt shows (the release hides
metrics per question), valued at full precision from the release's `structured` rendering, with
the profile and blood panel; the prompt keeps the cohort percentiles, the question and the options,
and "today" is pinned to the question's last day. See [Evaluate your own mirobody deployment](#evaluate-your-own-mirobody-deployment).

`ingested-full-v2-20260903` and `ingested-sample160-v2-20260903` (same accounts) change the
prompt in two ways. A deployment standardizes what it holds — mirobody shows `rhr` as "Heart rate
--resting" and exercise hours in minutes — while the cohort percentiles, question and options keep
the release's field names and units, so the v2 prompt ends with a glossary of the fields it names
(`exercise_hours = "Exercise duration" (hours)`). And the cross-signal questions (322 of the 4,084;
10 of the sample) hide the metric they ask about for the whole record, which the baseline prompt
shows by its absence from every day line, while a deployment answers that the metric "was never
recorded" and its agent then picks "cannot be determined"; the v2 prompt says the metric is
withheld on purpose and asks for an inference from the recorded signals.

### Add a new benchmark

Two ways:

**A) Use the Claude Code skill (recommended):**
```
/add-benchmark    # guided: research paper → convert data → validate
```

**B) Manual:**
1. Create `benchmark/data/<name>/metadata.json` with target config
2. Create `benchmark/data/<name>/<dataset>.jsonl` in BenchItem format
3. Run: `uv run python -m benchmark.basic_runner <name> <dataset> --target-model gpt-5.4-mini`

See [benchmark/data/medcalc/](benchmark/data/medcalc/) for a minimal `metadata.json` + `sample.jsonl` pair.

## Extending mirobody-eval

### Add an evaluator

```python
# evaluator/plugin/eval_agent/my_eval_agent.py
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

from evaluator.core.interfaces.abstract_eval_agent import AbstractEvalAgent
from evaluator.core.schema import EvalResult


class MyEvalInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evaluator: Literal["my_eval"] = "my_eval"
    threshold: float = Field(0.8, ge=0.0, le=1.0)


class MyEvalAgent(AbstractEvalAgent, name="my_eval", params_model=MyEvalInfo):
    async def run(self, memory_list, session_info):
        conversation = memory_list[-1].target_response
        score = your_scoring_logic(conversation)
        return EvalResult(result="pass" if score > 0.8 else "fail", score=score, feedback="...")
```

The filename must end with `_eval_agent.py` — that suffix is what the package's `pkgutil`
auto-import picks up, which is what triggers registration. Nothing to add to `__init__.py`.

### Add a target system

```python
# evaluator/plugin/target_agent/my_target_agent.py
from typing import Literal
from pydantic import BaseModel, ConfigDict

from evaluator.core.interfaces.abstract_target_agent import AbstractTargetAgent
from evaluator.core.schema import TargetAgentReaction


class MyTargetInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["my_target"] = "my_target"
    base_url: str


class MyTargetAgent(AbstractTargetAgent, name="my_target", params_model=MyTargetInfo):
    async def _generate_next_reaction(self, test_action):
        response = await call_your_api(test_action)
        return TargetAgentReaction(type="message", message_list=[{"content": response}])
```

Use `/add-eval-agent` or `/add-target-agent` Claude Code skills for guided scaffolding.

## CLI Reference

```bash
# Prepare benchmark data (required for ESLBench; other benchmarks ship with data)
uv run python -m generator.eslbench.prepare_data --dataset <dataset>   # just the users <dataset> needs
uv run python -m generator.eslbench.prepare_data                       # every published batch
uv run python -m generator.eslbench.prepare_data --force               # re-download + rebuild

# Run benchmark
uv run python -m benchmark.basic_runner <benchmark> <dataset> [options]
  --target-type TYPE      # Target agent type (for multi-target benchmarks)
  --target-model MODEL    # the model under test (e.g. gpt-5.4-mini, anthropic/claude-sonnet-4.6)
  --user-model MODEL      # the model playing the virtual user (auto-mode datasets only)
  --eval-model MODEL      # the model doing the judging (rule-scored answers ignore it)
  --system-prompt TEXT    # override the target's system prompt
  --target-override K=V   # override an editable target field, e.g. thinking_level=high
  --limit N               # Max cases to run
  --ids id1,id2           # Run specific case IDs
  -p, --parallel N        # Concurrency (default: 0 = unlimited)
  -v, --verbose           # One line per case by default; -v adds the per-turn and grading log, -vv debug
  --resume                # Resume from last checkpoint

# Convert external datasets
uv run python -m generator.healthbench.converter input.jsonl output.jsonl
uv run python -m generator.medcalc.converter input.csv output.jsonl
uv run python -m generator.virtual_user case_gen --seed 42 \
    --output benchmark/data/virtual_user/my_round.jsonl   # without --output it overwrites the bundled round1.jsonl

# Web UI
uv run python -m web             # http://localhost:8000
```

A run drives up to three models — the virtual user, the target, and the judge — and each is named
separately, so one provider can serve all three:

```bash
uv run python -m benchmark.basic_runner virtual_user round1 \
    --target-type llm_api --target-model anthropic/claude-sonnet-4.6 \
    --user-model anthropic/claude-sonnet-4.6 \
    --eval-model anthropic/claude-sonnet-4.6
```

For ESL-Bench's `kg_qa` evaluator, `text` and `behavioral` answers use an LLM judge;
`numeric_value`, `boolean` and `list` use rules. Rule-based grading does not require
a judge key, but the target may still require an LLM key to answer the question.

Timeouts, cancellations and execution exceptions are reported as `error`. The
average includes only `pass`, `fail` and `scored` cases. CLI summaries show the
error count and the number graded out of the total; if none were graded, the
average displays as `—`. Always compare coverage alongside the average: a high
score over a few completed cases is not a full-dataset result. Saved JSON keeps
`avg_score: 0.0` when no grades exist, so consumers must also read `error_count`
and the case count. Other evaluators may have their own failure handling.

## Configuration

Set the key for each provider used by the target, judge and virtual user in `.env`.
The bundled defaults use OpenAI models. OpenAI or OpenRouter can serve those defaults;
other providers require explicit model choices for each LLM role.

| Variable | When needed | Description |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI models | Direct OpenAI API access |
| `OPENROUTER_API_KEY` | OpenRouter models | Also used for unprefixed `gpt*` names when `OPENAI_API_KEY` is unset |
| `GOOGLE_API_KEY` / `GEMINI_API_KEY` | Google models | Select a `google:` or `gemini*` model; Vertex AI can use Application Default Credentials instead |
| `DASHSCOPE_API_KEY` | `dashscope:` | Alibaba DashScope |
| `DEEPSEEK_API_KEY` | `deepseek:` | DeepSeek, direct |
| `MOONSHOT_API_KEY` | `moonshot:` | Moonshot (Kimi), direct |
| `ZHIPU_API_KEY` | `zhipu:` | Zhipu (GLM), direct |
| `VOLCENGINE_API_KEY` | `volcengine:` | Volcengine Ark (Doubao), direct |
| `HF_TOKEN` | Optional for public datasets | HuggingFace access token; required for private or gated datasets if selected |

### Writing a model name

| Syntax | Routing |
|---|---|
| `gpt-5.4-mini` | OpenAI; if only an OpenRouter key is configured, requests `openai/gpt-5.4-mini` there and logs the route change |
| `openai/gpt-5-mini` | OpenRouter; the slash is part of its model ID |
| `openai:gpt-4.1` | Explicit OpenAI endpoint; never automatically rerouted |
| `google:YOUR_MODEL_ID` | Google SDK; replace the placeholder with an available model ID |
| `dashscope:YOUR_MODEL_ID` | DashScope endpoint; replace the placeholder with an available model ID |

Supported prefixes: `openrouter`, `dashscope`, `deepseek`, `volcengine`, `zhipu`,
`moonshot`, `openai`, `google`. The prefix selects an endpoint; it does not guarantee
that a model exists or that your account can use it. Unknown prefixes raise an error.
For an unprefixed name, `gpt*` selects OpenAI, `gemini*` selects Google, and other
names select OpenRouter; `[label]model` selects your configured gateway.

The same syntax works for `--target-model` with `--target-type llm_api`,
`--eval-model` for the judge, and `--user-model` for an automatic virtual user.
Changing one role does not change the other two. The Web UI's Model field accepts
free-form model IDs. These evaluation settings do not change a running mirobody
server's model configuration.

The separator is a colon before any slash. An OpenRouter ID such as
`anthropic/claude-sonnet-4.5:batch` keeps its suffix intact. The six OpenAI-compatible
providers (`openrouter`, `dashscope`, `deepseek`, `volcengine`, `zhipu`, `moonshot`)
also accept their corresponding `<PROVIDER>_BASE_URL` environment variable.
`google:` uses the Google SDK's endpoint configuration, not `GOOGLE_BASE_URL`.

### Runtime and gateway settings

| Variable | When needed | Description |
|---|---|---|
| `HOLYEVAL_GATEWAY_BASE_URL` | `[label]model` | Your OpenAI-compatible gateway URL |
| `HOLYEVAL_GATEWAY_API_KEY` | Gateway authentication | The gateway's API key |
| `HOLYEVAL_WEB_PORT` | Optional | Web UI port (default 8000) |
| `HOLYEVAL_HEALTH_PORT` | Optional | Health-check port (default 8001) |
| `HOLYEVAL_RELOAD` | Optional | `true` enables uvicorn auto-reload (default false) |
| `AGENT_LLM_TIMEOUT` | Optional | Framework LLM timeout in seconds (default 840) |

### mirobody deployment settings

These identify the deployment to put data into and evaluate. Set them before starting the
runner or Web UI.

| Variable | When needed | Description |
|---|---|---|
| `MIROBODY_BASE_URL` | Set to the deployment's URL | Defaults to `http://localhost:18080`; use the actual exposed port. The ingesters and the `mirobody` target both read it |
| `MIROBODY_CONFIG` | ESL-Bench's `seed_mirobody` only | Absolute path to the deployment's config file, with database and Redis addresses reachable from this process |
| `MIROBODY_TIMEOUT` | Optional | Per-chat-request timeout in seconds; unset uses `AGENT_LLM_TIMEOUT` (default 840). A request may contain many model and tool calls |
| `MIROBODY_PROVIDER` | Optional | Select a provider configured on the mirobody server; empty uses the deployment's default |
| `MIROBODY_STACK_SLOTS` | Optional | Questions one deployment answers at once, across every process on this machine (default 1); raise it only for a deployment with more than one worker |
| `MIROBODY_STACK_LOCK_DIR` | Optional | Where those slots' lock files live (default `<tmp>/mirobody-eval-stacks`); processes share the limit only if they share this directory |

## Limitations

- **Running a benchmark calls models you pay for.** The target and most judges use your own API key; the Benchmarks page estimates cost and time per dataset. Start with `--limit`.
- **The newest ESL-Bench batch cannot be graded locally.** Its answers stay unpublished until the next batch ships; until then only the leaderboard grades it.
- **LLM-judged scores depend on the judge.** HealthBench, MedHarm-Bench, Virtual User, Dialogue Quality's `smoke2` / `l2-*` sets and parts of ESL-Bench and MedHall-Bench use an LLM judge; compare runs only under the same `--eval-model`.
- **A score is not a clinical validation.** It says how a system did on these questions, not that it is safe to use for care.

## Roadmap

### In Progress
- [ ] **GUI TargetAgent** — evaluate real products through their web UI, not just API endpoints. Browser-based agent interacts with your app like a real user, enabling end-to-end evaluation of any product with a frontend

### Planned
- [ ] **Eval-driven optimization loop** — run benchmark → auto-analyze failure patterns → generate targeted prompt/system improvements → re-run to verify. Close the loop between evaluation and iteration
- [ ] **CI/CD integration** — `pip install mirobody-eval` + `mirobody_eval.run("healthbench", model="gpt-5.4-mini")` as a one-liner in your CI pipeline. Regression detection across runs, alerting on score drops before deployment
- [ ] **Industry agent & app deep evaluation** — comprehensive evaluation reports for mainstream AI agents and health apps (e.g. ChatGPT, Gemini, health assistants). Standardized scoring across safety, accuracy, and user experience, published as reproducible community benchmarks

## Development

```bash
# Unit tests — pure logic, no database, no network, no model calls
uv run --group dev python -m pytest generator/ evaluator/ -q

# Sanity check — plugin registries load
uv run python -c "import evaluator.plugin.eval_agent, evaluator.plugin.target_agent; \
from evaluator.core.interfaces.abstract_eval_agent import AbstractEvalAgent; \
print(sorted(AbstractEvalAgent.get_all()))"

# Lint and formatting checks (install the lint dependency group)
uv run --group lint ruff check .
uv run --group lint ruff format --check .
```

CI runs unit tests, plugin registration and dataset plugin-reference checks.
Lint and formatting checks currently report findings without blocking CI, so
existing findings may appear locally even when CI is green. Review findings in
the files you change; a successful CI run does not mean the repository is lint-clean.

## Contributing

Contributions are welcome! The easiest way to contribute is through Claude Code — every workflow below has a guided slash command:

| Contribution type | How to start | Difficulty |
|---|---|---|
| **Add a benchmark** | `/add-benchmark` — the fastest way to contribute | Easy |
| **Add an evaluator** | `/add-eval-agent` — scaffold a new scoring methodology | Medium |
| **Add a target system** | `/add-target-agent` — connect a new API/service to evaluate | Medium |
| **Improve existing benchmarks** | Add more test cases, edge cases, or better prompts | Easy |

Please open an issue first to discuss significant changes.

## Related projects

| Project | What it is |
|---|---|
| [mirobody](https://github.com/thetahealth/mirobody) | The open-source health data engine this repository evaluates: lab reports, wearables and genetics in one record, every number traced to its source, with an MCP server |
| [Health Agent Environment](https://github.com/thetahealth/Health-Agent-Environment) (HAEnv) | Synthetic longitudinal patients whose gold is derived in code before the records are written; each item asks for one clinical decision |
| [mirobody-gen](https://github.com/thetahealth/mirobody-gen) | Regenerable synthetic health records rendered as the documents people upload, with row-level ground truth; companion to ESL-Bench |
| [Health Memory Arena](https://healthmemoryarena.ai) | The public leaderboard mirobody-eval runs |

## Citation

If you use ESL-Bench or mirobody-eval in your research, please cite:

```bibtex
@article{li2026eslbench,
  title={ESL-Bench: An Event-Driven Synthetic Longitudinal Benchmark for Health Agents},
  author={Li, Chao and Liu, Cailiang and Gao, Ang and Deng, Kexin and Zhang, Shu and Xu, Langping and Shi, Xiaotong and Ding, Xionghao and Pei, Jian and Jiang, Xun},
  journal={arXiv preprint arXiv:2604.02834},
  year={2026}
}
```

## License

[MIT](LICENSE). Third-party components and their licenses are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

<p align="center"><sub>Evaluation use only · not medical advice</sub></p>
