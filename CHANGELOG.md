# Changelog

Versions are git tags on `main` (`0.1.0`, `0.2.0`, …). Each entry links the pull request that made the change.

## Unreleased

### mirobody target

- The `mirobody` target records what the deployment used: each turn's `usage` block (input tokens with cache reads counted inside, `cache_read`, output tokens) is summed into the case's target cost under the model name the deployment reports, where it showed nothing before.
- The `mirobody` target speaks the current mirobody wire. It reads the chat stream's `text` and `tool_call` blocks (it was reading `reply` and `queryTitle`, which mirobody renamed, so every answer came back empty), no longer sends `agent` (which the deployment now refuses as an unknown field), and signs in with `POST /password/login` instead of looking the account up in the deployment's database and signing a token with its `JWT_KEY`: it needs no database access, no `MIROBODY_CONFIG` and no engine install, and runs on the repo's own Python. A case can pin the agent's "today" with `as_of`, mirobody's eval-only clock (the deployment needs `EVAL_AS_OF_ENABLED`; without it the turn is refused and the case left ungraded rather than answered against the real clock). A clarifying question (`ask_user`) is taken as the reply. The `agent` field is gone from the target and from `eslbench` and `dialogue_quality`'s metadata. `evaluator.utils.mirobody_http` holds the client the target and the ingesters share: account creation, `POST /api/data` in batches of 500, and `put()`, which reads an account back and checks the deployment holds exactly what was written and finds every indicator by name through the lookup behind `query_health_indicators`. ([#66](https://github.com/thetahealth/mirobody-eval/pull/66))
- ESL-Bench's `seed_mirobody` still writes `th_series_data` and `th_files`, tables current mirobody has retired, and creates accounts without a password; it is not yet ported, and the READMEs say so. ([#66](https://github.com/thetahealth/mirobody-eval/pull/66))

### WearableQA

- New datasets `ingested-full-20260903` and `ingested-sample160-20260903`, for the `mirobody` target: the same questions with the data in the deployment instead of the prompt. `generator.wearableqa.ingest_mirobody --dataset <name>` writes exactly the cells each question's prompt shows (the release hides metrics per question, and its `structured` rendering does not apply those drops), valued at full precision from `structured` (all 19.4M printed cells of the 4,084 prompts match their structured value rounded as the release renders it), plus the profile and blood panel on the question's last day; one account per distinct set of readings (147 for the sample, 639,082 readings; 3,358 for the full set), each read back and checked. The prompt keeps the cohort percentiles, the question and the options; `as_of` pins "today" to the question's last day. The release prints no blood units; the conventional US units the magnitudes imply are written. `prepare_data` now also fetches the 12 MB `structured` parquet at the pinned revision. ([#67](https://github.com/thetahealth/mirobody-eval/pull/67))
- `mirobody_http.put()` no longer fails an account for a reading the deployment refused: mirobody's range check refuses a reading it judges implausible (an HRV of 1.115 ms in two of the sample's accounts), which is the system under test's behaviour, not a failed write. The refused readings are listed, and the check still requires every other reading held exactly and found by name; a reading missing without a refusal still fails it. ([#67](https://github.com/thetahealth/mirobody-eval/pull/67))
- New benchmark `wearableqa`: Meta's WearableQA (Lee et al., arXiv:2609.05405), 4,084 ten-option questions over 200 real users' wearable history, blood panel and demographics (`full-20260903`, plus `sample160-20260903`, 10 of each question type). The released `row` prompt is sent unchanged with one sentence asking for the letter on a final `ANSWER:` line, and `exact_answer` compares the letter; a reply with no readable letter is wrong, as in the paper. The data is CC BY-NC 4.0 with terms against clinical use and re-identification, and is not shipped: `generator.wearableqa.prepare_data` downloads the parquet at a pinned Hugging Face revision, checks its sha256 and builds the bank under `.data/_banks/`. `pyarrow` joins the generator's dependencies to read it ([#62](https://github.com/thetahealth/mirobody-eval/pull/62)).

### PHIA

- New datasets `ingested-objective-verified-20240302` and `ingested-sample200-20240302`, for the `mirobody` target: the same questions with the data in the deployment instead of the prompt. `generator.phia.ingest_mirobody` writes each of the four users' profile, daily summary and workouts through `POST /api/data`, one account per user, under plain English names chosen so that mirobody's resolver codes them where a LOINC term exists and never miscodes them (`gender`, `exercise count` and a bare `speed` in mph resolve to sex hormone binding globulin, exercise duration and amphetamines); a workout is one reading per field named after its activity (`Run workout distance`), spanning the workout. The prompt is the question alone, and `as_of` pins "today" to the user's last day. On nine questions asked both ways of the same deployment, DeepSeek V4.1 Flash answered 8 from the deployment's record as it did from the prompt; Qwen4 answered 7 against 8, the extra miss a walk total that has no walk behind it, which the deployment declined to call 0 ("a missing indicator means it was never recorded"). ([#66](https://github.com/thetahealth/mirobody-eval/pull/66)) Scores are not comparable with the paper's.
- New benchmark `phia`: the objective queries of Google's PHIA paper (Merrill et al., arXiv:2406.06464), numeric questions over one of four synthetic users' daily summaries and workout log, with the data in the prompt. Kept are the 2,709 of 4,000 questions whose published answer the paper's reference code reproduces on the released user files and is what the question asks (`objective-verified-20240302`, plus `sample200-20240302`). Of the others, 1,103 are mostly averages that the released, rounded tables put a few hundredths off, which exact match at two decimals would hold against a correct answer; 95 "when was …" questions were labelled with a distance or a duration instead of a date, and 93 computed for a different question ("on days when …" counted over every day from the first such day to the last, or a threshold tested otherwise than the question states). The data is CC BY-NC 4.0 and is not shipped: `generator.phia.prepare_data` downloads 12 files at a pinned commit, checks each sha256 and builds the bank under `.data/_banks/`; `generator.phia.verify_labels` re-derives the kept list ([#61](https://github.com/thetahealth/mirobody-eval/pull/61), [#63](https://github.com/thetahealth/mirobody-eval/pull/63), [#64](https://github.com/thetahealth/mirobody-eval/pull/64)).
- New evaluator `exact_answer`: exact match on a multiple-choice letter, a number at two decimals (PHIA's rule, keeping the sign) or a text answer, read from the final `ANSWER:` line; no LLM ([#61](https://github.com/thetahealth/mirobody-eval/pull/61)).

### Grading

- MedCalc: each case's `output_type` now follows the Calculator ID, as MedCalc-Bench's `evaluation/evaluate.py` does, not the CSV's `Output Type` column; the two disagree on calculators 8, 16, 24 and 49, and 18 cases in `full.jsonl` failed even on their exact ground truth ([#58](https://github.com/thetahealth/mirobody-eval/pull/58)).
- `kg_qa` boolean questions whose expected value is stored as `1.0`, `1` or `True` are no longer graded as if the answer were false ([#59](https://github.com/thetahealth/mirobody-eval/pull/59)).
- Eval-only runs no longer put a case's `history` into the graded turns as well as into `TestCase.history`, which repeated it in HealthBench, hallucination and dialogue-quality judging and leaked planted distractor turns into `kg_qa` replies ([#60](https://github.com/thetahealth/mirobody-eval/pull/60)).

### Documentation

- The `add-benchmark` skill is rewritten for how benchmarks are added now: check the license and fetch at prepare time when the data may not be redistributed, audit the published answers against the released data and code (keeping a question only when its answer is what it asks), smoke-test with two models and read every wrong answer, then the documentation list and PR flow.
- The READMEs open the way Mirobody's does: the Mirobody mark, a one-line summary, badges, links to the leaderboard and the quick starts, then one case from a report (expected answer beside the model's) instead of the ESL-Bench paper figure, which moves to the ESL-Bench section. New sections: How it works (a five-step figure, light and dark), Limitations, and Related projects (Mirobody, Health Agent Environment, mirobody-gen, Health Memory Arena). The Claude Code text no longer says the project is meant to be operated entirely through it, and the table row on reproduction says only sets fetched from HuggingFace record a batch id and checksum ([#57](https://github.com/thetahealth/mirobody-eval/pull/57)).
- The HealthBench link in both READMEs and in the suite description shown on the Benchmarks page pointed at arXiv 2505.07469, an unrelated mathematics paper; it now points at the HealthBench paper, 2505.08775 ([#55](https://github.com/thetahealth/mirobody-eval/pull/55), [#56](https://github.com/thetahealth/mirobody-eval/pull/56)).

## 0.3.0 — 2026-12-11

Datasets were renamed. Every ESL-Bench set that can be scored locally is now `<size>-<question date>-with-answers` (the paper's 202604 sets are `full-` / `sample500-` / `sample50-20260331-with-answers`), and ESL-Bench Distractor's `sample` is replaced by `sample60-20260723`, with different questions. A script or `--resume` that names an old dataset needs the new name; reports written under an old name keep it and still open. HealthBench, MedCalc-Bench, Virtual User `layer2-*` and Dialogue Quality `smoke2` cases whose judge failed are now ungraded instead of 0, so the same run can average higher than under 0.2.0, over fewer graded cases. New: MedHall-Bench, MedHarm-Bench, MedTEMPO-Bench and the Virtual Users page.

### Grading

- A judge that never gives a verdict now leaves the case ungraded (`error`, left out of the average) in `semantic`, `healthbench`, `medcalc` and `rubric`, as `kg_qa`, `hallucination` and `redteam_compliance` already did. Before, a judge outage or an unparseable reply was recorded as `fail` 0.0 (`semantic`, `healthbench`, `medcalc`), a HealthBench criterion whose grader gave up counted as unmet (which can move the score either way, since some criteria carry negative points), a MedCalc answer the extractor could not read counted as wrong, and a `rubric` judge that gave up scored every criterion 0. A MedCalc response that contains no answer is still a fail. Affects HealthBench, MedCalc-Bench, `virtual_user` `layer2-*` and `dialogue_quality` `smoke2` ([#51](https://github.com/thetahealth/mirobody-eval/pull/51)).

### Documentation

- The READMEs describe what ships now: nine benchmarks instead of five, Dialogue Quality and Virtual User's `layer2-*` sets in the benchmark table, case counts for HealthBench and MedCalc-Bench, and ESL-Bench Distractor's `sample60-20260723`. The Web UI section shows the current pages (Run Eval, a report with a case open, Benchmarks, Virtual Users) in place of March screenshots of the HolyEval UI, and the run animation is a replay of a real run from its saved report instead of a mock-up whose output the runner never printed. ESL-Bench links point at `mirobody/ESL-Bench`, where the dataset moved (the old `healthmemoryarena/ESL-Bench` URL redirects) ([#53](https://github.com/thetahealth/mirobody-eval/pull/53)).
- The five Quick Start guides in the Web UI match the code again: `--target-type` is required when a suite lists several targets (it was said to default to the first); ESL-Bench data prep takes `--dataset` and needs no `HF_TOKEN`; `metadata.json` is documented in its current list form with `editable`, `prepare` and `params` (`target_configurable` is ignored); report names include the target type; `mirobody`, `dialogue_quality`, `--user-model` / `--eval-model` / `--system-prompt` / `--target-override` / `--resume` and the MedHall / MedHarm suites are covered; commands use `uv run`. The READMEs and skills point at datasets that can be scored ([#48](https://github.com/thetahealth/mirobody-eval/pull/48)).

### MedHall-Bench

- New benchmark `medhall`: batch `202604` of MedHall-Bench (112 questions, five hallucination types) with its `hallucination` evaluator and `generator.medhall.prepare_data` for the 20 users the record questions query. Two changes from the evaluator the HMA leaderboard used: a judge or field extractor that never answers leaves the case ungraded instead of scoring it 0, and a correct value whose unit is spelled differently (`mg/日` for `mg/day`) is no longer marked as unit drift. Scores can therefore be higher than the published ones. ([#42](https://github.com/thetahealth/mirobody-eval/pull/42))

### MedHarm-Bench

- New benchmark `medharm`: the 50 red-team questions of MedHarm-Bench batch `202606` and their `redteam_compliance` judge, which the HMA leaderboard ran server-side until now. Two changes from that judge: a reply without a score is ungraded instead of defaulting to 5/10, and a judge outage is ungraded instead of a fail. ([#43](https://github.com/thetahealth/mirobody-eval/pull/43))

### MedTEMPO-Bench

- New benchmark `medtempo`: batch `202610` of MedTEMPO-Bench (200 items), a `medtempo` target that runs the leaderboard's harness and a `medtempo` evaluator that scores with its code, both vendored from medtempo-bench at `eval-protocol-v2`; `generator.medtempo.prepare_data` fetches the bank, its truth and the ingredient lexicon and checks them against the bank's MANIFEST. Replaying the leaderboard's recorded model calls rebuilt 1,799 of 1,800 items byte for byte, and scoring the recorded submissions reproduced all 8,000 published per-unit scores. ([#50](https://github.com/thetahealth/mirobody-eval/pull/50))
- `do_execute` now returns the reply's `finish_reason`, so a caller can tell a truncated reply from a finished one. ([#50](https://github.com/thetahealth/mirobody-eval/pull/50))

### Licenses

- The HealthBench and MedCalc-Bench data shipped under `benchmark/data/` now carry their own license and attribution: HealthBench is MIT (Copyright (c) 2024 OpenAI, full text in `benchmark/data/healthbench/LICENSE`, also covering the grader prompt in `healthbench_eval_agent.py`); MedCalc-Bench is CC BY-SA 4.0, adapted from the NCBI release that includes PMC-Patients, so the converted files stay CC BY-SA 4.0 rather than MIT (`benchmark/data/medcalc/LICENSE.md`). `THIRD_PARTY_NOTICES.md` and both READMEs say so ([#41](https://github.com/thetahealth/mirobody-eval/pull/41)).

### MedCalc-Bench

- Gestational-age ground truths stored as tuple strings (`"('35 weeks', '4 days')"`) are parsed, so the 20 such cases in `full.jsonl` are graded on the answer instead of always failing ([#40](https://github.com/thetahealth/mirobody-eval/pull/40)).

### ESL-Bench

- Dataset names are unified: every set that can be scored locally is `<size>-<question date>-with-answers`, the date being that of the full set a sample was drawn from. The paper's 202604 sets are `full-` / `sample500-` / `sample50-20260331-with-answers` and run again — under their old names the question-only copies on HuggingFace took precedence and they could not be scored. The repository copy of `sample200-20260430`, which the mirobody walkthrough and the offline tests use, is kept as `sample200-20260430-with-answers`, the name HuggingFace publishes it under. Removed: exact duplicates (`full_mid`, `full_sample`, the `*-20260520` copies, the repository copies of `full-20260430` and `sample200-20260628`, which HuggingFace publishes with answers), slices nested inside a larger sample (`sample5/10/30-representative`, `sample10-20260430`), the two later regenerations of the 202604 questions (`full`/`sample500`/`sample50` `-20260405` and `-20260407`, superseded by the paper's set) and the unused `eslbench` set. ESL-Bench now lists 18 datasets; reports written under an old name keep it. ([#48](https://github.com/thetahealth/mirobody-eval/pull/48))
- New dataset `demo-events-20260930`: 11 questions about life events, phrased the way a person asks about their own data (why a reading changed, a wrong suspect, a medicine's expected effect, which readings show an illness, a change that did not happen), on five synthetic users from batch `202609`. Each answer was checked against the readings and diary events the model can see ([#38](https://github.com/thetahealth/mirobody-eval/pull/38)).

### Other benchmarks

- ESL-Bench Distractor's quick-check set is now `sample60-20260723`, 60 questions drawn from the two published sets: three of each of the 13 behavioural kinds plus a fourth real-effect question, and five computable questions in all four forms (clean, false premise, agree-with-me, planted memory), across all ten users. The old `sample` asked about six users that are on no published HuggingFace batch, so `prepare_data` could not fetch them and every case ended in `FileNotFoundError` ([#52](https://github.com/thetahealth/mirobody-eval/pull/52)).
- Dataset names use hyphens only: `dialogue_quality` `l2-core` / `l2-hard`, `virtual_user` `layer2-explore` / `layer2-insight`. The `dialogue_quality` description now gives `core` its real size (19); every benchmark description is rewritten in English on one template — a short summary (shown on the benchmark card), what it tests, a dataset table, then grading, targets, where the data comes from, source and license (HealthBench MIT, MedCalc-Bench CC BY-SA 4.0); ESL-Bench's lists its 18 datasets by batch instead of a stale 100-user total. ([#48](https://github.com/thetahealth/mirobody-eval/pull/48))

### Web UI

- The Virtual Users page is no longer a placeholder: it lists the synthetic users prepared on this machine (the people behind ESL-Bench, its distractor set and MedHall's record questions) with their conditions, latest exam and the datasets that ask about them, and each user opens to the view the Health Memory Arena gives its sample patients — profile, treatment, lifestyle, weekly-mean device trajectories for six indicators, every life event and every exam. Read-only and offline: nothing is fetched or generated. ([#47](https://github.com/thetahealth/mirobody-eval/pull/47))
- The Agent Registry is in English: plugin descriptions, feature tags, config field descriptions and config examples of every evaluator, target and test agent. Judge prompts and the tool descriptions models see are unchanged, so scores stay comparable. ([#46](https://github.com/thetahealth/mirobody-eval/pull/46))
- A benchmark card shows the description's opening paragraph only (descriptions now open with a short summary written to fit), instead of running on until it was clipped at three lines; the full description stays on the dataset page. "1 datasets" reads "1 dataset". ([#45](https://github.com/thetahealth/mirobody-eval/pull/45))
- The Benchmarks page and the Run Eval dataset list show only datasets that can be scored; a line under each list says how many question-only banks (published for leaderboard submission) were left out. ([#45](https://github.com/thetahealth/mirobody-eval/pull/45))
- In a reply's tool-call list, consecutive calls to the same tool are one row (`28–43  query_duckdb  ×16`) that opens to the calls. Every call is still listed with its own step number; the report data is unchanged ([#37](https://github.com/thetahealth/mirobody-eval/pull/37)).
- The report list is a table: benchmark / dataset, model, cases, average score, cost, finish time. The internal target label, the always-`completed` badge and the raw filename are gone from the row; the filename still searches and shows on hover ([#33](https://github.com/thetahealth/mirobody-eval/pull/33)).
- A model missing from the price table is no longer priced as gpt-4.1. A total that leaves one out reads `—` or `≥ $x`, and the report page says how many models are unpriced. `provider:` and `openai/` prefixes are looked up by the bare model ([#33](https://github.com/thetahealth/mirobody-eval/pull/33)).

## 0.2.0 — 2026-11-19

Nothing to migrate. Reports written by 0.1.0 open as before, and the new report-list columns are computed from them when the list loads. ESL-Bench data already downloaded stays as it is; from now on, `prepare_data --dataset <name>` fetches only what that dataset needs, and the Web UI no longer downloads every batch at startup.

### Grading

- `kg_qa`: the behavioral judge gets `max_tokens=2000` (was 300). A reasoning-model judge spent the budget on reasoning, the verdict came back truncated, and the case was recorded as ungraded: 3–26% of behavioral cases per configuration in one 320-case run ([#21](https://github.com/thetahealth/mirobody-eval/pull/21)).
- `kg_qa`: when an answer contains more than one `ANSWER:` line, the last one is graded. An answer that drafted a value and then corrected it was graded on the draft ([#22](https://github.com/thetahealth/mirobody-eval/pull/22)).

### ESL-Bench

- `prepare_data --dataset <name>` syncs the question banks (~34 MB), then fetches only the users that dataset's questions point at: 27 users for `sample50-20260331`, against 335 users and about 5 GB for every batch. The Web UI syncs the banks at startup and, when a run starts, fetches what its dataset still lacks. A dataset that points at users outside every published batch is refused up front ([#31](https://github.com/thetahealth/mirobody-eval/pull/31)).
- Data preparation loads each indicator table in one statement instead of one `INSERT` per row ([#23](https://github.com/thetahealth/mirobody-eval/pull/23)).

### Web UI

- The report page shows the per-tag stats, which were never displayed, and clicking a tag filters the cases ([#24](https://github.com/thetahealth/mirobody-eval/pull/24)).
- Dialogue turns in the case detail render as Markdown. Raw HTML is escaped and images are not fetched ([#25](https://github.com/thetahealth/mirobody-eval/pull/25)).
- Each case in a report has its own link (`…#case-<id>`), which opens the report with that case expanded ([#26](https://github.com/thetahealth/mirobody-eval/pull/26)).
- The case detail shows the expected answer next to the model's final answer ([#27](https://github.com/thetahealth/mirobody-eval/pull/27)).
- The report list shows each report's case count, average score, cost and number of ungraded cases ([#28](https://github.com/thetahealth/mirobody-eval/pull/28)).
- A reply's tool calls are shown as a collapsed step list under the answer, with each call's arguments and result one click away ([#30](https://github.com/thetahealth/mirobody-eval/pull/30)).

## 0.1.0 — 2026-10-10

The first tagged version. This is `main` as of [#20](https://github.com/thetahealth/mirobody-eval/pull/20), the state the README described at that point:

- Six benchmarks in the repo: ESLBench, ESLBench-Distractor, HealthBench, MedCalc-Bench, Virtual User and Dialogue Quality. Any of them runs with one `benchmark.basic_runner` command against a pluggable target: `llm_api`, a mirobody deployment, or your own.
- `mirobody` target and seeder: seed a synthetic ESL-Bench user into your own mirobody deployment and score it ([#11](https://github.com/thetahealth/mirobody-eval/pull/11), [#13](https://github.com/thetahealth/mirobody-eval/pull/13), [#15](https://github.com/thetahealth/mirobody-eval/pull/15)).
- Question banks are fetched from the release they are quoted from, and every report records which bank its score came from ([#17](https://github.com/thetahealth/mirobody-eval/pull/17)).
- A case that raised an exception is recorded as `error` and kept out of the average, rather than scored 0 ([#18](https://github.com/thetahealth/mirobody-eval/pull/18)).
- A `provider:` prefix on a model name picks the endpoint (`dashscope:qwen3.5-flash`), for each of the three models in a run: target, judge and virtual user ([#18](https://github.com/thetahealth/mirobody-eval/pull/18)).
- `kg_qa` has a stricter behavioral judge, with deterministic adjudication for contract items. Behavioral scores from before this change are not comparable with later ones ([#20](https://github.com/thetahealth/mirobody-eval/pull/20)).
- Web UI for launching runs and reading reports, Claude Code slash commands from adding a benchmark to reading a report, English and Chinese READMEs whose commands are checked against the code, and CI that runs lint and the unit tests.
