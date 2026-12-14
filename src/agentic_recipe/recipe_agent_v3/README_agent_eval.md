# 多轮对话评测

当前入口为 [recipe-eval](../evals/cli.py)。[评测目录](../../../evals/README.md)列出全部命令和数据，新增题单遵循 [v1 标注规范](../../../docs/annotation-guideline.md)。本文保留历史格式的用法。

在[仓库根目录](../../../README.md)安装 `.[test]` 后执行。每个用例独立创建 `DialogueState`，支持给定 `init_state`。单轮任意断言失败则该轮失败，整段必须每轮都通过。

```bash
recipe-eval --mode fixed --baseline docs/examples/dialogue-baseline.json --report outputs/fixed.json
recipe-eval --mode fts --report outputs/fts.json
```

| 模式 | 题单和运行环境 |
| --- | --- |
| `fixed` | 默认读[隔离题单](../../../evals/datasets/regression/dialogue.jsonl)。v1 使用包内固定候选，旧 JSON 支持顶层 `candidates`。`pool` 指定允许的 ID 子集。保留原查询改写次数，全程不连接检索库 |
| `fts` | 默认读[端到端题单](../../../evals/datasets/regression/retrieval.jsonl)。查询内置 SQLite FTS5，禁止顶层固定候选 |
| `full` | 必须提供 `--cases`，配合 [v3 模型和索引参数](README.md)。按自己的库设计预期，示例库的 ID 不适用于外部库 |

### 兼容旧题单

`--cases` 接受带 `cases` 数组的 JSON、JSON 数组或一行一段对话的 JSONL。下例可以单独保存成 JSON，用 `--mode fts --cases 文件路径` 运行。

```json
[
  {
    "id": "clarify",
    "goal": "补充食材后继续原任务",
    "turns": [
      {"user": "推荐一道菜", "pending": ["pantry"], "retrieve": false},
      {"user": "黄瓜，我不吃花生", "pending": [], "retrieve": true, "recipe_ids": [102], "forbid": ["花生"]}
    ]
  }
]
```

- `pantry`、`taboos` 检查状态包含指定项，`pending` 检查集合完全相等。`last_task_intent_equals` 和 `used_recipe_ids_min_size` 检查上次意图与已使用 ID 数量。
- `count`、`names`、`recipe_ids` 检查数量和有序结果，`unique` 检查非空且菜名不重复，`fresh` 检查返回菜谱未在本会话用过。若期望一定有解，应同时检查数量或预期 ID。
- `forbid` 检查菜名、配料、步骤，`must_use` 要求每个指定食材都在至少一道菜的配料中出现，`no_false_anchor` 检查理由是否有配料依据。`reply_contains` 用于追问和无解说明。
- `retrieve`、`no_retrieval`、`min_retrieval_calls` 检查检索接口调用。报告中的 `fts_calls` 和 `vector_calls` 分别计数。旧格式的 `case_id`、嵌套 `checks` 和原有断言别名仍可用。
- `--k` 在排除和过滤前限制每次返回的候选数。`--max-cases` 可做子集调试。`--baseline` 要求用例 ID 和每轮输入全部匹配，比较完整题单时不要截取子集。`--report` 不能覆盖输入或基线。

严格模式下所有断言通过返回 `0`，断言失败仍写报告并返回 `1`。参数、题单或运行环境有误返回 `2`。自定义题单和报告会包含用户原文及会话状态，请使用脱敏样本。
