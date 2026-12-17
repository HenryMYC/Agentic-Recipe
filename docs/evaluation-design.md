# 对话评测设计 · Phase 1.5 至 3.6

[Phase 3.6](phase3.6.md)使用 60 个开发任务比较 11 组配置，并单独审计 250 个待复核任务。检索、对话和候选题单的分母独立。

[Phase 3.5 检索实验](phase3.5.md)单独报告 64 道开发题的 Hit@K、MRR@10 和延迟。评分发生在忌口过滤和菜单规划前，分母不计入对话验收或留出集。

[运行命令](../evals/README.md) · [标注规范](annotation-guideline.md) · [本轮结果与待修问题](phase1.5.md)

## 运行路径

```text
JSONL → Schema 和一致性检查 → Runner → v3 agent_step
                                │           │
                                │        真实路由事件
                                │        检索接口和故障注入
                                │           │
                                └────→ 逐轮观察记录
                                            ↓
                 预期条件 ────────────→ Grader
                                            ↓
                             Reporter → JSON / Markdown / CI
```

| 模块 | 职责 |
| --- | --- |
| [cases.py](../src/agentic_recipe/evals/cases.py) | 读取 v1 题单，检查字段、版本、候选 ID、分组和重复对话。将旧版扁平断言或 `checks` 转为相同评分输入 |
| [runner.py](../src/agentic_recipe/evals/runner.py) | 为每段对话新建会话容器，按轮恢复状态、调用真实 Agent、采集候选与原始证据。记录未处理异常，保留出错后的真实状态，继续回放后续输入 |
| [source.py](../src/agentic_recipe/evals/source.py) | 包装 `search_recipes`，记录查询、视图、返回 ID、故障与调用结果。固定候选、演示库和外部索引分开选择 |
| [graders.py](../src/agentic_recipe/evals/graders.py) | 用观测记录与标注比对，检查路由、会话状态、工具、召回、输出、约束和证据。不会读取评测器以外的模型回答来决定正确答案 |
| [reporter.py](../src/agentic_recipe/evals/reporter.py) | 分别按场景、轮次、优先级和类别汇总。保存失败阶段、断言和快照差异 |
| [cli.py](../src/agentic_recipe/evals/cli.py) | 题单选择、运行模式、输入保护、输出路径和退出码。保留 [v3 脚本入口](../src/agentic_recipe/recipe_agent_v3/eval_agent.py) |

生产代码仅增加可选 `on_intent` 回调。它在实际分支上记录本轮意图，避免用上一轮的 `last_task_intent` 猜测本轮路由。评测标签不会传入 `agent_step`。故障脚本只影响评测时的工具边界。

## 数据边界

- `--suite fixed` 使用[固定候选](../src/agentic_recipe/evals/fixtures/fixed-v1.json)。保留旧版改写和检索接口调用次数，FTS 和向量调用均为零。
- `--suite fts`、`phase2`、`memory` 和 `dev` 均查询 24 道演示菜谱。除明确标注注入故障的调用，执行真实 SQLite FTS5。`retrieval_calls` 统计接口调用尝试，`fts_calls` 只统计实际全文查询，`vector_calls` 独立统计。
- `--mode full --cases ...` 用于自备题单、模型与索引。完整环境配置见 [v3 说明](../src/agentic_recipe/recipe_agent_v3/README.md)。本阶段没有运行模型实验。
- `--validate` 检查目录与 `split`、全局 ID、题单内模式和数据版本、已有 `group_id` 跨集合冲突。对整段输入进行 Unicode 规范化并忽略空格、标点、大小写，再检查跨集合重复。该检查无法自动发现全部语义近重复，也不覆盖训练数据和索引，须按[标注规范](annotation-guideline.md)人工复核。
- 题单里允许多个有效结果。`retrieval` 看本轮所有检索事件的候选并集，`output` 看最终回答。`require_evidence` 要求本轮搜索命中或显式按 ID 回查，并校验原文完全一致，适用于演示库；外部库可能截断长菜谱，使用该断言前需要约定截断与引用规则。

## 个人记忆的标注和评分

[记忆题单](../evals/datasets/regression/memory.jsonl) 复用 v1 格式。每例开启独立的内存 SQLite 档案库。在每轮输入上指定 `actor`，用 `session` 区分同一人的会话。不同人可以复用会话名。可选 `day` 表示从 2026-01-01 起的自然日偏移，缺省沿用上一轮，首轮默认为 0，整例禁止倒退。

- 先写明确的行为目标。例 M11 用会话 a 声明过敏，再让同一人在 b 查询受限菜谱。M56 用同一个会话名切换用户，检查记录归属。
- `expected.memory.status` 检查响应状态。其他可选字段逐项对照真实档案，包含长期事实、当日记录、反馈数和版本。有效约束另外用 `state.taboos_equals` 检查，避免把同行者限制误计为个人事实。
- 选菜轮核对实际 ID、数量、排除项和原库证据。无解轮要求无菜并检查状态。用例通过要求所有标注断言均通过。候选回放仍运行记忆读写，校验每轮决策，FTS 次数须为零。
- [对照脚本](../scripts/compare_memory.py) 在两种档案分配方式下重跑同一组题。选轮只看输入顺序和预先标注的期望。跨会话回答分数要求状态一致并通过除内部记忆与会话状态外的断言。另查禁止菜品、跨人污染与日期失效。[结果与分母](phase2.5.md)均限制在这套合成回归题内。

## Phase 3 技能、算法与模型对照

[30 个技能用例的执行器](../tests/test_skills.py)对每个场景创建独立会话，每轮通过快照恢复，检查最终路由序列、状态、菜谱、变更引用与失败行为。每个技能目录包含十个场景。另有固定种子生成的 120 个规划场景和 28 个模型决策输入，实验题允许与开发题共享词汇和模板。它们不计入原有 190 个对话场景，也不能用于报告留出集效果。

CI 对比三种规划算法的确定性快照，并用 [CPU 重放](../tests/test_skill_experiments.py)复核四套模型协议的 448 条记录。每次复核重建 FTS 候选、校验 ID 与硬约束、重新判定通过与否。Token、延迟与模型输出来自原实验，重放不执行模型推理。完整口径与命令见 [Phase 3](phase3.md)。

## 故障注入

`faults` 按本轮检索调用的先后顺序逐个消费，序列耗尽后恢复真实检索。下一轮从新序列开始。只有 `fts` 模式允许注入。测试代码不会代替 Agent 执行重试。

| 故障 | 行为 | 代表场景 |
| --- | --- | --- |
| `empty` | 直接返回空列表 | T04、T05、T12 |
| `timeout` | 抛出 `TimeoutError`，不执行真实等待 | T06、T08、T13 |
| `unavailable` | 抛出 `ConnectionError` | T07、T09、T15 |
| `malformed` | 返回缺少必要字段的候选对象 | T10、T14 |
| `unknown_id` | 取真实候选后替换为不存在的 ID，保持底层库不变 | T11 |

T06 计划第一次超时，第二次正常返回，断言共调用两次并核对菜谱原文。T08 计划两次超时，要求停止、说明失败、保留忌口且不提交菜单。两次调用是这些用例约定的起始预算。若第一次异常直接逃逸，记录 `tools/exception`；未触发的第二次故障另记 `tools/faults`。同一轮仍只计一次失败。

## 评分与门槛

1. **断言**按 `stage/check` 定位。例如 `constraints/must_exclude` 代表输出包含明确禁用项。未处理异常总会令该轮失败。
2. **通过轮次**为无失败断言的轮数。分母包含所有执行轮次，失败和异常也保留在内。
3. **通过场景**要求全部轮次通过。每个场景按主类别和优先级各计一次。不合并不同题单的成功率。
4. **严格验收**默认使用 `--gate strict`。全部通过返回 `0`，评测失败返回 `1`。参数、数据、配置或输入错误返回 `2`。
5. **新增退化检查**使用 `--gate no-regressions` 与已复核的快照。逐项比较场景 ID、轮次、阶段、断言及出现次数。异常还会区分类型。一个旧问题修复不能抵消另一个新失败。快照只追踪断言粒度，同一断言内部失败内容的变化仍需阅读报告。留出集禁止使用此门槛。

[CI 工作流](../.github/workflows/ci.yml)对 fixed、fts、phase2 和 memory 严格验收，检查后两套离线回放的一致性，并核对记忆对照快照。开发集只参与格式和划分检查。GitHub 的任务摘要包含每组通过数和失败位置，附件保留 JSON 及 Markdown。报告含用户原文和状态，CI 只使用可公开的题单。

## 快照维护

`--baseline` 在严格模式下读取完整报告，对齐用例 ID 和每轮输入后比较整段通过情况。对旧版 `47ff1e9` 用 [verify_baseline.py](../scripts/verify_baseline.py) 复核历史行为。新版完整报告之间还需运行配置相同。

`--snapshot` 生成紧凑快照。它记录规范化题单、演示库或固定候选的 SHA-256 和运行参数。修改题单、候选、语料、随机种子或截断参数后，原快照不再可比。下例只生成待复核文件。

```bash
recipe-eval --suite phase2 --report outputs/phase2.json --snapshot outputs/proposed.json
git diff --no-index evals/baselines/phase2.json outputs/proposed.json
```

仍有待修复场景时第一条命令会返回 `1` 并写出结果。第二条命令发现差异时也会返回 `1`。修复验证通过后，复核差异并收紧已知失败清单，防止已修复问题在下一次修改中复发。更新快照应独立审阅。CI 不会自行批准新失败。

当前只做代码评分。[Phase 2](phase2.md) 已单独验证 HTTP 会话与重复请求。主观质量裁判、并发性能、模型 Token 成本和留出集实验待测。这些能力的开发顺序见[交付清单](roadmap.md)。
