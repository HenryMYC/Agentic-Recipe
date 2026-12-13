# Phase 1 · 可复现的多轮菜谱助手

[安装与运行](../README.md) · [72 秒演示](demo/phase1.mp4) · [原始终端记录](demo/phase1.cast) · [交付清单](roadmap.md)

**验收问题**是用户先问“推荐一道菜”，再补充黄瓜和花生忌口，最后要求“换一个，也不要蒜”时，系统能否记住两次限制，排除旧菜，并给出可追溯的做法。Phase 1 沿用 v3 的对话入口，在 CPU 上跑通了这条路径。

## 1. 设计与边界

```text
agentic-recipe  ─┐
                 ├─ agent_step ── 更新食材与忌口 ── 缺信息时追问并保存请求
recipe-eval     ─┘                      │
                                         └─ 恢复或执行任务
                                              │
                                      RecipeSource.search
                                       ├─ fixed   隔离评测
                                       ├─ fts     SQLite FTS5
                                       └─ full    FTS5 + FAISS，按需调用模型
                                              │
                         排除已用 ID → 按 ID 合并 → 忌口过滤 → 同名去重
                                              │
                                核对配料 → 生成菜单或解释无解
```

| 设计选择 | 原因及对应实现 |
| --- | --- |
| 共享一条对话路径 | [CLI](../src/agentic_recipe/recipe_agent_v3/main.py) 和 [评测器](../src/agentic_recipe/recipe_agent_v3/eval_agent.py) 都调用 [agent_step](../src/agentic_recipe/recipe_agent_v3/recipe_agent/agent.py)。固定候选只在评测器中注入，用户入口不接受该模式 |
| 先更新限制，再决定意图 | [DialogueState](../src/agentic_recipe/recipe_agent_v3/recipe_agent/state.py) 分开保存库存、忌口、待补字段、待恢复请求、最近成功的菜单和已用 ID。换菜或查询做法也会读取本轮新限制 |
| 缺少食材时保存原请求 | “推荐一道菜”只更新待办。只回复忌口时继续等食材。收到“黄瓜”后恢复最初的菜数和任务。单独提供信息且没有待办时不检索 |
| 让检索可核查 | [建库代码](../src/agentic_recipe/recipe_agent_v3/recipe_agent/demo.py)与离线构建器共用 [SQLite 表结构](../src/agentic_recipe/RAG/sqlite_schema.py)。每次加载 24 条菜谱，建立 24 个配料视图与 24 个做法视图，实际执行 FTS5 `MATCH` |
| 先过滤，后按菜名去重 | 同一道菜可能有多种做法。先按 `recipe_id` 合并，再对菜名、配料和步骤执行[忌口检查](../src/agentic_recipe/recipe_agent_v3/recipe_agent/food_filter.py)，避免丢掉第二种合规做法 |
| 推荐理由必须有配料依据 | 菜名用于排序，菜单候选至少命中一种现有食材。相交为空时不声称用到了库存。返回 ID、名称、理由、配料和原步骤。无解时保留新增限制，不新增已用 ID |

[检索层](../src/agentic_recipe/recipe_agent_v3/recipe_agent/rag_store.py)用空格区分中文食材和已知菜名别名。库存查询允许任一食材匹配，做法查询要求各词项同时命中。先按视图过滤，再按 BM25 和行号排序。演示库每个任务只做一次词法查询。模型和向量依赖在完整模式下加载。

## 2. 一段可以现场复现的对话

```bash
agentic-recipe -q "推荐一道菜" -q "家里有黄瓜，我不吃花生" -q "换一个，也不要蒜" --json
```

| 轮次 | 状态变化 | 检索与结果 |
| --- | --- | --- |
| 1 | `pending_slots = {"pantry"}`，保留“推荐一道菜” | 0 次检索，追问食材 |
| 2 | 库存为黄瓜，忌口为花生，清空待补字段 | 1 次 FTS，排除含花生的 `#101`，返回蒜香拍黄瓜 `#102` |
| 3 | 忌口为花生、蒜，已用 ID 变为 `[102, 103]` | 1 次 FTS，排除旧 ID 和冲突项，返回姜醋黄瓜 `#103` |

可在 [F01 的完整记录](reports/phase1-fts.json)检查状态，并到[原始菜谱](../src/agentic_recipe/recipe_agent_v3/recipe_agent/demo_recipes.json)按 ID 核对配料和步骤。[集成测试](../tests/test_evaluation.py)还用 SQLite 跟踪回调检查实际 SQL 调用，逐条回查返回菜谱。

## 3. 改动前后

先锁定[原始 12 题](examples/dialogue-cases.json)和[旧提交回放](examples/dialogue-baseline.json)。[核对脚本](../scripts/verify_baseline.py)读取本地 `47ff1e9` 的原始对话、解析、状态和过滤模块，在临时目录中隔离模型与检索。逐轮对比原文、状态、原始答案和检索次数。旧格式仅在状态中保存 ID，完成原始对比后，脚本将该 ID 映射到评分输入并复核逐轮判定。

| 范围 | 完整对话 | 通过轮次 | 结论 |
| --- | ---: | ---: | --- |
| `47ff1e9` 固定候选 | 6 / 12 | 11 / 17 | 原始 6 个失败用例均已复现 |
| [Phase 1 固定候选](reports/phase1-fixed.json) | 12 / 12 | 17 / 17 | 修复 6 个，退化 0 个。36 次固定候选查询，未执行 SQL 或向量召回 |
| [Phase 1 真实 FTS](reports/phase1-fts.json) | 10 / 10 | 17 / 17 | [单独题单](examples/fts-cases.json)，13 次实际 FTS，未调用嵌入或生成模型 |

| 用例 | 修复前 | 修复后的可观察结果 |
| --- | --- | --- |
| D05 | 一句话中同时给出忌口和食材时返回花生 | 与分轮表达 D04 一致，返回 `#12` 拍黄瓜 |
| D06 | 换菜时忽略新增的蒜限制 | 原菜已用，另一道黄瓜菜含蒜，剩余土豆丝与库存无交集。说明无解，不返回旧菜 |
| D07 | “我对花生过敏”漏记 | 只提取花生，返回 `#12` |
| D08 | 只有土豆丝时声称用了鸡蛋 | 说明候选未用到现有食材，不虚构匹配理由 |
| D09 | 把“两个人吃”当成两道菜 | 按“推荐一道菜”返回一道 |
| D12 | 把“明天”解释为换菜 | 首轮正常检索，推荐包含黄瓜的菜 |

D01–D04、D10、D11 均保持通过。D06 故意保留旧题中的无解候选池。F01 另外要求返回一个具体的新 ID，覆盖有解换菜。F02–F10 检查空召回、同名做法耗尽、菜名和食材别名、所有做法冲突、菜数与主料、后置限制、多个忌口及补充信息。

## 4. 如何复核

在仓库根目录激活安装了 `.[test]` 的 Python 环境。

```bash
python -W error::SyntaxWarning -m compileall -q -f src tests scripts
python -m pytest --collect-only -q src tests
python -m pytest -q
python scripts/verify_baseline.py
recipe-eval --mode fixed --baseline docs/examples/dialogue-baseline.json --report outputs/fixed.json
recipe-eval --mode fts --report outputs/fts.json
```

只有 `verify_baseline.py` 需要本地 Git 保留旧提交。报告含题单 SHA-256、逐轮输入和输出、会话状态、各通道调用次数、失败原因及汇总，FTS 另记菜谱文件 SHA-256。单轮多条断言失败只扣一轮，整段有一轮失败就记失败。[评测格式](../src/agentic_recipe/recipe_agent_v3/README_agent_eval.md)说明如何添加用例。

**本地验收**使用 macOS、Python 3.13.9、SQLite 3.51.0。在独立源码副本和全新虚拟环境中，以本地依赖包构建普通安装包，通过 `pip check`。在源码目录之外运行 `agentic-recipe --demo`，五轮结果与第 2 节和 README 一致。编译通过，收集并通过 75 项测试。两份重新生成的 JSON 与存档逐字节一致。[GitHub Actions](../.github/workflows/ci.yml) 已配置 Ubuntu 上的 Python 3.10 和 3.13，远端结果待工作流运行。

## 5. 解释结果时的限制

- 这两套题只验证指定行为。固定候选不评检索，真实 FTS 题单使用自写小库，未做留出集评估。两组结果分开报告。
- 规则只支持部分中文表达。库存默认累加，当前换菜对整轮生效。菜数上限为 4，候选不足可能少于请求数量。允许额外配料，关键词匹配不能保证过敏安全。
- 可选向量检索已区分 FAISS 返回的真实标签和旧平面索引位置。用固定二维向量在 FAISS 1.16.1 验证了 `IndexIDMap2` 和 `IndexFlatIP` 对稀疏 ID 120、917 的回查。该检查不涉及模型质量。Qwen、BGE、大规模索引、FastAPI 服务、并发和训练未纳入本次验收。
- [下一阶段](roadmap.md)再做撤销与快照、工具异常恢复、指定位置换菜、按 ID 回查步骤和调用轨迹。前端安排在后端验证之后。
