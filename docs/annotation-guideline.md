# Golden Case 标注规范 v1.0

[数据目录与命令](../evals/README.md) · [机器可读 Schema](../src/agentic_recipe/evals/schemas/case_schema.json) · [评分规则](evaluation-design.md)

一条记录描述一个完整任务，可以有多轮对话。标注者先根据用户目标、可用菜谱和产品约定写出成功条件，再运行系统。**不要从当前回答反推正确答案。** 通过 Schema 校验只表示结构有效，业务正确性还需复核。

## 1. 先确定每条记录的用途

| 字段 | 选择依据 |
| --- | --- |
| `schema_version`、`case_id` | 当前版本为 `1.0`。ID 在整个目录中唯一且稳定。修改意图或成功标准时记录变更，不把旧 ID 分配给不同问题 |
| `goal`、`category` | 用一句话说明需要证明的行为。主类别选 `intent`、`state`、`retrieval`、`tools`、`skills`、`e2e` 之一。一例可以同时验证多个方面，汇总只算一次 |
| `split` | `regression` 防止退化，`dev` 用于调参，`holdout` 独立评估，`bad_cases` 等待排查。目录和字段必须一致 |
| `priority` | P0 为硬约束、错误证据、跨会话污染或核心任务中断。P1 为常用功能与恢复能力。P2 为低频表达、轻微呈现差异。优先级不改变评分分母 |
| `difficulty` | easy 通常为单意图，medium 为组合限制或两轮任务，hard 为长对话、局部编辑、异常或跨会话任务 |
| `source` | `phase1` 历史迁移、`human_written` 人工编写、`synthetic` 构造或模型辅助、`sanitized_feedback` 脱敏反馈。来源不表示已经人工复核 |
| `mode`、`dataset_version` | `fixed` 对应 `fixed-v1`，`fts` 对应 `demo-v1`。`full` 使用实际索引的版本名。切换语料后重新确认所有证据 ID |
| `group_id` | 标出同一菜谱簇、同一模板或同一真实任务的派生样例。留出集必填。相同组不得跨集合。还应手工排查未分组的近似问法 |

`init_state` 可选。未提供时从空状态开始。`pool` 只用于固定候选，规定该任务可见的菜谱 ID 子集。`session` 切换任务内的会话，默认使用同一会话。`restore: true` 在该轮开始前做状态序列化与恢复。不同任务始终隔离。

### 下厨房索引题单

`mode=corpus` 时 `dataset_version` 必须等于本地语料内容指纹。目标 ID 从原库查出，允许多个同名版本。`expected.status` 指定终态，`output.covers` 检查整份菜单是否覆盖每种指定配料，需同时启用 `require_evidence`。`output.suggests` 要求澄清列表至少含一个预标标准名，`output.step_source` 用从 1 开始的菜序号和步骤序号检查引用及原文。判分允许与产品相同的前 16 项配料、前 6 或 8 步展示范围，忌口仍检查完整来源。详见[开发题与待复核题边界](phase3.6.md)。

## 2. 一个问题可能有多个正确答案

下面是一条可执行的示例。保存为 `outputs/example.json`，从仓库根目录运行 `recipe-eval --cases outputs/example.json --report outputs/example-report.json`。仓库中的 JSONL 每行只放一条完整对象，不加外层数组。

```json
[
  {
    "schema_version": "1.0",
    "case_id": "EXAMPLE_001",
    "goal": "黄瓜菜单有多种解，排除花生并核对原文",
    "category": "e2e",
    "split": "dev",
    "priority": "P0",
    "difficulty": "medium",
    "source": "synthetic",
    "mode": "fts",
    "dataset_version": "demo-v1",
    "turns": [
      {
        "user": "我有黄瓜，花生过敏，给我推荐一道菜",
        "expected": {
          "intent": "menu",
          "state": {"pantry_equals": ["黄瓜"], "taboos_equals": ["花生"]},
          "tools": {"required": ["search_recipes"], "views": ["ingredient"]},
          "retrieval": {"any_of": [102, 103, 104]},
          "output": {
            "dish_count": 1,
            "acceptable_recipe_ids": [102, 103, 104],
            "must_include": ["黄瓜"],
            "must_exclude": ["花生"],
            "require_evidence": true
          }
        }
      }
    ]
  }
]
```

按[演示库原文](../src/agentic_recipe/recipe_agent_v3/recipe_agent/demo_recipes.json)核实，`#101` 使用熟花生，必须排除。`#102`、`#103` 和 `#104` 均符合已说明的限制。题目允许额外配料。若用户又说“不要蒜”，候选集合要去掉 `#102`，同时保留花生限制。

## 3. 按轮制定可执行的成功条件

每轮都必须有 `user` 和非空的 `expected`。只约束任务确实要求的行为。

| 要验证什么 | 如何标注 |
| --- | --- |
| 实际意图 | `intent` 对照本轮执行分支。补充后恢复菜单时为 `menu`，继续等待信息时为 `clarify`。`replace`、`undo` 和 `follow_up` 是 Phase 2 的目标意图 |
| 槽位和记忆 | `state.pantry`、`taboos` 表示包含。用 `pantry_equals`、`taboos_equals` 检查集合完全一致。撤销和会话隔离必须检查不应出现的旧值 |
| 状态提交 | `pending_slots` 和 `used_recipe_ids` 按集合相等，`last_recipe_ids` 按顺序相等。`pending_intent` 可为 null。无解时核查新限制是否保留、旧 ID 是否被改写 |
| 工具和参数 | `tools.required` 或 `forbidden` 标记 `search_recipes`。`min_calls`、`max_calls` 限制次数。`views` 检查每次调用的视图集合。`query_equals` 约束所有检索式，`query_contains` 要求每个关键词至少出现在一条检索式中 |
| 原始召回 | `retrieval.any_of` 至少命中一个标注 ID，`all_of` 要求全部出现，`empty` 要求发生有效检索且没有命中。允许召回阶段出现之后被过滤的候选 |
| 最终答案 | `output.dish_count` 检查数量。`recipe_ids` 固定顺序，适用于指定来源、换菜位置和固定排序回归。开放推荐使用 `acceptable_recipe_ids`，每个返回 ID 都必须属于集合。`unique` 按菜名去重，`fresh` 排除本会话用过的 ID |
| 食材和证据 | `must_include` 要求每种食材至少出现在一道菜的配料里，`must_exclude` 扫描菜名、配料和步骤。两者按字面匹配，需列出关心的别名。`require_evidence` 核对本轮召回 ID 与原始名称、配料、步骤 |
| 追问与无解 | 组合 `dish_count: 0`、`reply_contains` 或 `reply_contains_any`，同时核对状态与工具。区分没有食材信息、库中无结果、全部冲突和工具异常。只写禁用项可能让空回答通过 |

对于已知步骤的追问，先由标注者查原文。比如 `#107` 的盐在第 2 步，需核对当前菜单第二道仍指向 `#107`，并允许“第二步”和“第 2 步”等表达。当前文本检查不能判定复杂否定句或判断解释是否完全忠实，正式评估前应复核语义。

## 4. 标注与复核流程

1. 先确认任务能否解出。对小型演示库逐项检查相关候选，记录可接受集合和排除理由。对大库仅标注部分候选时，避免把未审查的候选都判为错误。
2. 正向问题配一个反例。对换菜任务，同时准备“有合法替换”和“没有合法替换”。对超时，分别验证下一次调用恢复以及预算耗尽。
3. 运行 `recipe-eval --validate`，再按 ID 单独回放。检查是否出现无意义的空答案通过、过度限定调用顺序、误把同义表达判错等情况。
4. 把候选标签交给另一位复核者。记录用例 ID、证据位置、争议点、裁决、复核人、日期和题单摘要。单人开发时可先做盲复标，仍注明未做独立复核。
5. 先划分后调参。冻结后如需修订标签，保留旧版本，说明修订原因并重新运行各组基线。失败样本按[处置流程](../evals/datasets/bad_cases/README.md)处理。

## 菜谱相关性补充

[Phase 3.7](phase3.7.md) 的分级标注按问题和原菜谱 ID 单独判定，不能从系统的别名映射自动生成标准答案。阅读步骤核实主料、动作和显式要求。完整符合给 3 分，次要变体给 2 分，主料或必要做法不符合给 1 分，无关给 0 分。缺少证据时记录争议，暂不填分。复核员独立填写理由，裁决前保留原始记录。无论相关性多高，都不能抵消忌口、状态恢复、来源或引用错误。

## 复核包与版本冻结

[Phase 3.8 操作步骤](phase3.8.md#操作步骤)说明如何准备两份复核表、核查分歧、裁决和重验。相关性对照只看问题与原菜谱，任务复核需查看完整断言。同模板标记要对照 `similar_tasks` 中的相邻案例判断。若题目缺少有效证据，记录原因并退回修订。审核期间不修改原始证据，不将开发相关性题混入留出分母。
