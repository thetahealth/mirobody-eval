---
name: add-benchmark
description: 把一个外部 benchmark（论文 / 开源仓库 / Hugging Face 数据集）接进 mirobody-eval — 查许可、决定内置还是下载、核对标准答案、写题库与判分、冒烟读原文、补文档、提 PR。
argument-hint: "[论文 URL、GitHub 仓库或 Hugging Face 数据集]"
---

# Add External Benchmark

目标：`python -m benchmark.basic_runner <benchmark> <dataset>` 能跑，Web UI 能列出、能准备、能出报告，
而且**判出来的分是对的**。最后一条最容易漏：外部题库的标准答案常常和题目问的不是一回事，
接进来之前不核，模型答对了也会被判错。

工作方式：分析 → 和用户确认 → 执行。下面每个 ✋ 处停下来给用户看结论，确认后再往下。

参考实现（照着抄结构，不要从零写）：

| 情况 | 参考 |
|---|---|
| 许可允许再分发，题库直接放进仓库 | `generator/healthbench/converter.py`、`generator/medcalc/converter.py` |
| 许可不许再分发（如 CC BY-NC），准备时从源头下载 | `generator/phia/prepare_data.py`（GitHub 固定提交）、`generator/wearableqa/prepare_data.py`（Hugging Face 固定 revision） |
| 标准答案要按发布的数据和代码重算核对 | `generator/phia/verify_labels.py` |
| 选择题 / 数值 / 短文本精确匹配 | `evaluator/plugin/eval_agent/exact_answer_eval_agent.py` |

---

## 〇、改动边界

新 benchmark 只走插件扩展点和数据目录。

- 🟢 自由新建：`generator/<name>/`（`__init__.py`、`prepare_data.py` 或 `converter.py`、测试）、
  `benchmark/data/<name>/metadata.json`、可内置时的 `<dataset>.jsonl`、
  需要新判分方式时的 `evaluator/plugin/eval_agent/<name>_eval_agent.py`（按 `_eval_agent.py`
  后缀自动注册，`__init__.py` 不用改）。
- 🟡 只追加：`generator/pyproject.toml` 的依赖（如读 parquet 要 `pyarrow`）、文档里的表格行。
- 🔴 不改：`evaluator/core/`（orchestrator、bench_schema、schema、interfaces）、`evaluator/utils/`、
  已发布的 eval/target/test agent、`benchmark/basic_runner.py`、`web/`。

如果非改 🔴 不可，停下来告诉用户：通常是需求理解有误，或者框架该由维护者加扩展点。

---

## 一、研究（✋ 结论给用户确认）

逐项查清，写成一张表给用户：

1. **任务形态**：单轮还是多轮；数据在题目里，还是要被测系统自己去查；答案是选项字母、数值、短文本还是长文。
2. **论文怎么判分**：精确匹配（几位小数、零怎么写、负号）、LLM 裁判、rubric。照论文的规则判，
   偏离的地方（例如保留负号）要写明理由。
3. **许可**：读 LICENSE 和数据卡的附加条款。CC BY-NC、"仅研究用途"、"不得再识别个人"这类条款
   决定第二节的做法，也要写进 `THIRD_PARTY_NOTICES.md`。商业用途是否允许、拿跑分做宣传算不算商业，
   提醒用户另行确认，这里不下结论。
4. **规模与长度**：题数、prompt 长度（字符数和大致 token 数）、全量一次大概多少输入 token。
   prompt 很长时写进数据集说明，提醒需要多大上下文窗口。
5. **版本锚点**：GitHub 用固定提交，Hugging Face 用固定 revision，记下每个要读的文件的 sha256。

---

## 二、内置还是下载

| 许可 | 做法 |
|---|---|
| 允许再分发 | `converter.py` 生成 `benchmark/data/<name>/<dataset>.jsonl`，提交进仓库 |
| 不允许再分发 | **仓库里不放题目和答案**。`prepare_data.py` 准备时下载、校验 sha256、生成题库 |

下载型的约定（PHIA / WearableQA 已经这样做，照抄即可）：

- 题库写到 `paths.user_data_dir(BENCHMARK) / paths.BANKS_DIRNAME / <batch>/<dataset>.jsonl`，
  `<batch>` 取固定提交或 revision 的前 7 位。`resolve_dataset` 会优先读这里，报告里记下
  `source: fetched, batch: <batch>`，分数能追溯到具体版本。
- 每个下载的文件按写死的 sha256 校验，对不上就拒绝使用，不要自动接受新版本。
- `metadata.json` 写 `"prepare": "generator.<name>.prepare_data"`。Web UI 启动时会带 `--banks-only` 跑一次；
  开任务前调 `missing_users(benchmark, dataset)`，返回非空就带 `--benchmark --dataset` 再跑。
  所以模块里要有 `missing_users`，命令行要接受 `--dataset`、`--benchmark`、`--banks-only`、`--force`。
- 题库已存在时默认不重建；改了生成逻辑以后，要在 PR 和 CHANGELOG 里提醒用户跑一次 `--force`。
- 仓库里可以放不含题目和答案的东西，例如核对后保留的行号清单（`generator/phia/verified_rows.json`）。

---

## 三、核对标准答案（✋ 结果给用户确认，最容易出问题的一步）

外部题库的答案很多是脚本生成的，脚本和题面对不上的情况并不少见。能核就核，核不了要在说明里写清楚。

**能重算的（发布了数据和参考代码）**：写 `verify_labels.py`，在发布的数据上重跑参考代码。
一道题只有同时满足下面两条才保留：

1. 重算结果等于发布的答案（按论文的比较规则规整后再比）；
2. **这个答案就是题目问的东西**。PHIA 上实际遇到过的几类，接新题库时逐类排查：
   - 筛选语义不对："满足条件的那些天"被实现成"第一天到最后一天之间的整段日期"；
   - 答案类型不对：问"哪天"，答案却是距离；
   - 条件写反或用错列：题面"少于 2 小时"，代码判的是多于；题面"浅睡"，代码用总睡眠；
   - "今天"的含义有歧义：按每张表的最后一天和按整份记录的最后一天，两种读法都要成立。

   做法是把代码改成题面的意思再算一遍（PHIA 的 `as_asked`、按逐日过滤的 `during`），
   结果仍等于原答案才保留，不等就剔除。不要改答案去迁就题面。

**核不了的（只有题和答案）**：至少抽样人工读一遍；冒烟（第六节）时几个模型一致答错的题，优先怀疑答案。

保留规则、各类剔除了多少、最终题数，写进 `prepare_data.py` 的模块说明、`metadata.json` 的说明和 README。
核对脚本要能重跑，并说明依赖的版本（PHIA 的参考代码只在 pandas 2 下复现）。

---

## 四、题库格式

每行一个 case，字段照现有 benchmark：

```json
{"id": "...", "title": "...", "description": "题干",
 "user": {"type": "manual", "strict_inputs": ["发给被测系统的完整 prompt"]},
 "eval": {"evaluator": "exact_answer", "answer_type": "choice", "expected": "C"},
 "tags": ["category:...", "..."]}
```

- prompt 原样使用发布的文本。只追加一句要求：最后一行写 `ANSWER: <答案>`。判分器读最后一个 `ANSWER:` 行。
- 题目带相对时间（"昨天"、"最近 7 天"）时，在 prompt 里写明"今天"是哪天：被测系统默认按真实日期理解。
- 抽样数据集要确定性地抽：按类型或用户均匀取，固定顺序，不用随机种子。
- 数据集命名：`<规模>-<日期>`，例如 `sample200-20240302`、`full-20260903`。日期取题目或发布版本的日期。

---

## 五、判分器

先找能复用的，没有再新写（新写参考 `/add-eval-agent`）：

| 答案形态 | 判分器 |
|---|---|
| 选项字母、数值（两位小数）、短文本精确匹配 | `exact_answer`（`answer_type`: choice / number / text） |
| 医学计算 | `medcalc` |
| 健康知识图谱问答 | `kg_qa` |
| rubric 逐条打分 | `healthbench` / `rubric` |
| 开放式语义判断 | `semantic` |

规则：判分没有完成（超时、连接失败、裁判没给结论）记作 `error`，不计入均分；
回复里读不出答案是 `fail`，不是 `error`。新判分器要配纯逻辑单测，不调 LLM、不走网络。

---

## 六、冒烟：小样本跑分并读原文（✋ 给用户看）

1. 先跑几道：`python -m benchmark.basic_runner <name> <sample> --target-model <model> --limit 8`，
   确认 0 未判成、答案都能读出来。
2. 用至少两个模型各跑一小份（每类题型至少一道），**逐条读答错题的原始回答**：
   - 是模型错了（理解错题意、算错）——正常；
   - 几个模型答案一致但和标准答案不同——回到第三节查这道题的答案；
   - 读不出答案——检查 prompt 里的格式要求，或者被测系统在 `ANSWER:` 行后面追加了别的内容。
3. 付费模型开跑前，按冒烟的 token 用量估算全量花费，告诉用户金额，等用户同意再跑。
4. 有论文分数的，对照差距；差距大要分析原因（prompt 差异、判分差异、题目剔除），写进 PR。

---

## 七、测试

- `generator/<name>/test_prepare_data.py`：在造出来的小数据上测题库生成，不走网络；
  测保留题数、抽样规则、prompt 里关键字段。
- 核对逻辑（如 `as_asked`）单独测：写反的条件、用错的列、不该动的代码保持原样。
- 跑门禁：`uv run --group dev python -m pytest generator/ evaluator/ web/ -q`，
  `uv run --group lint ruff check generator/<name>`。

---

## 八、文档（一处不漏）

- `README.md` 和 `README.zh-CN.md`：benchmark 表加一行；有剔除或改写时加一段说明；benchmark 计数。
- `benchmark/data/<name>/metadata.json` 的 `description`：来源、数据集表格、保留规则、判分、目标、数据、许可。
- `THIRD_PARTY_NOTICES.md`：来源、许可、附加条款、仓库里存了什么（下载型：什么都不存）。
- `CHANGELOG.md` 的 Unreleased：一条说明，末尾链接 PR。
- `web/guides/run-benchmark.md` 和 `.pikiclaw/skills/run-benchmark/SKILL.md` 的数据集表。
- 新判分器还要更新 `CLAUDE.md` 的 EvalAgent 列表。

---

## 九、提交

- 分支从最新 `main` 拉；一个 benchmark 一个 PR，后续修正另开 PR。
- 标题 `<area>: <做了什么>`，例如 `phia: add PHIA's objective questions, fetched and checked at prepare time`。
- 正文三节：`## What this changes`、`## Which gate you ran`、`## Which benchmark it moves`。
- CI（lint、test）通过后用合并提交合入。

---

## Checklist

- [ ] 许可与附加条款已查，内置 / 下载已定，`THIRD_PARTY_NOTICES.md` 已写
- [ ] 下载型：固定提交或 revision，每个文件校验 sha256，`missing_users` 与四个命令行参数齐全
- [ ] 标准答案已核：可重算的按题意重算，剔除规则和数量写进说明
- [ ] prompt 原样 + `ANSWER:` 行要求；相对时间写明"今天"
- [ ] 判分器复用或新写，有纯逻辑单测；未判成不计入均分
- [ ] 小样本两个以上模型冒烟，答错题逐条读过原文
- [ ] 付费全量已报金额并获同意
- [ ] 门禁通过，文档八处已更新，PR 三节正文
